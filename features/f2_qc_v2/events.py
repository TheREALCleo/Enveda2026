"""Depth-1 cleavage events of a candidate structure, with the chemistry of each cut.

An event is one acyclic single bond (a bridge of the heavy-atom graph), or a ring opening: two bonds of one
cycle-equivalence class, whose joint removal disconnects the molecule. That is F3-cf's definition of a depth-1
event; the cycle classes come from its `cut_classes` (imported, not modified). Each event splits the molecule into
two sides. Every side is a possible ion core ("piece") and gets one row of descriptors:

    event   etype (0 acyclic bond, 1 ring opening), size of the smallest ring through the cut bond, cut bond aromatic,
            cut bond conjugated
    a       the cut atom on this side (the atom that keeps the bond stub), ATOM_COLS
    b       the cut atom on the other side, ATOM_COLS
    a2, b2  ring openings only: the atoms of the second cut bond (Z, aromatic, H count, C=O), -1 for acyclic events
    piece   this side: heavy atoms, mass fraction, N, O, other heteroatoms, aromatic atoms, O-H groups, sugar-ring
            atoms, basic nitrogens, hydrogens
    other   the other side: heavy atoms, N, O, aromatic atoms, sugar-ring atoms, basic nitrogens

Everything is computed on the stereo-free heavy-atom graph of the largest connected part, and no descriptor depends on
atom order (tested). Own implementation; the event definition follows F3-cf (features/f3_cf/fragmenter.py), whose
method notes cite MAGMa (Apache-2.0) and ms-pred (MIT).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rdkit import Chem, RDLogger

from features.common import chem
from features.f3_cf.fragmenter import cut_classes, largest_part

RDLogger.DisableLog("rdApp.*")

MAX_ATOMS = 120            # heavy atoms; larger candidates get no events (features NaN)
MAX_CLASS_EVENTS = 60      # ring openings kept per cycle class (the most balanced splits first)
MAX_EVENTS = 400           # events kept per molecule (acyclic first, then ring openings by balance)

ATOM_COLS = ("Z", "arom", "ring", "deg", "nH", "nO", "nN", "dblO", "n_arom_nbr", "n_co_nbr", "sugar", "basicN")
EVENT_COLS = ("etype", "bring", "barom", "bconj")
A2_COLS = ("Z", "arom", "nH", "dblO")
PIECE_COLS = ("heavy", "mfrac", "nN", "nO", "nX", "narom", "nOH", "nsugar", "nbasic", "nHyd")
OTHER_COLS = ("heavy", "nN", "nO", "narom", "nsugar", "nbasic")
SIDE_COLS = (tuple(f"ev_{c}" for c in EVENT_COLS) + tuple(f"a_{c}" for c in ATOM_COLS)
             + tuple(f"b_{c}" for c in ATOM_COLS) + tuple(f"a2_{c}" for c in A2_COLS)
             + tuple(f"b2_{c}" for c in A2_COLS) + tuple(f"p_{c}" for c in PIECE_COLS)
             + tuple(f"q_{c}" for c in OTHER_COLS))

_H = chem.MONO["H"]
_PT = Chem.GetPeriodicTable()
_ATOM_IDX = {c: i for i, c in enumerate(ATOM_COLS)}
_A2_IDX = [ATOM_COLS.index(c) for c in A2_COLS]


@dataclass
class Events:
    """Sides of every depth-1 event of one structure. Rows 2e and 2e+1 are the two sides of event e."""
    mass: float                # neutral monoisotopic mass of the fragmented part
    n_heavy: int
    n_events: int
    side_mass: np.ndarray      # float64 [2E], neutral mass of the piece (heavy atoms + their H)
    nb: np.ndarray             # int8 [2E], bonds cut (1 or 2)
    n_oh: np.ndarray           # int16 [2E]
    n_het: np.ndarray          # int16 [2E], non-carbon heavy atoms
    X: np.ndarray              # float32 [2E, len(SIDE_COLS)]
    truncated: bool


def _atom_mass(atom) -> float:
    sym = atom.GetSymbol()
    base = chem.MONO[sym] if sym in chem.MONO else _PT.GetMostCommonIsotopeMass(atom.GetAtomicNum())
    return base + atom.GetTotalNumHs() * _H


def mol_from_smiles(smiles: str):
    """Stereo-free RDKit molecule of the largest part, or None."""
    if not isinstance(smiles, str) or not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    return largest_part(mol)


def _sugar_atoms(mol, ri) -> np.ndarray:
    """Atoms of 5- or 6-membered saturated rings with exactly one ring O and at least two exocyclic O on ring carbons."""
    out = np.zeros(mol.GetNumAtoms(), dtype=bool)
    for ring in ri.AtomRings():
        if len(ring) not in (5, 6):
            continue
        atoms = [mol.GetAtomWithIdx(i) for i in ring]
        if sum(a.GetAtomicNum() == 8 for a in atoms) != 1 or any(a.GetIsAromatic() for a in atoms):
            continue
        if any(a.GetAtomicNum() not in (6, 8) for a in atoms):
            continue
        ring_set = set(ring)
        exo_o = 0
        ok = True
        for a in atoms:
            if a.GetAtomicNum() != 6:
                continue
            if any(b.GetBondType() != Chem.BondType.SINGLE for b in a.GetBonds() if b.GetOtherAtomIdx(a.GetIdx()) in ring_set):
                ok = False
                break
            exo_o += sum(1 for n in a.GetNeighbors() if n.GetIdx() not in ring_set and n.GetAtomicNum() == 8)
        if ok and exo_o >= 2:
            out[list(ring)] = True
    return out


def atom_table(mol) -> np.ndarray:
    """float32 [n_atoms, len(ATOM_COLS)]."""
    ri = mol.GetRingInfo()
    n = mol.GetNumAtoms()
    t = np.zeros((n, len(ATOM_COLS)), dtype=np.float32)
    dbl_o = np.zeros(n, dtype=bool)
    for a in mol.GetAtoms():
        for b in a.GetBonds():
            if b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(a).GetAtomicNum() == 8 and a.GetAtomicNum() != 8:
                dbl_o[a.GetIdx()] = True
    sugar = _sugar_atoms(mol, ri)
    for a in mol.GetAtoms():
        i = a.GetIdx()
        nbrs = list(a.GetNeighbors())
        z = a.GetAtomicNum()
        basic = False
        if z == 7 and a.GetFormalCharge() == 0:
            if a.GetIsAromatic():
                basic = a.GetTotalNumHs() == 0 and a.GetDegree() == 2      # pyridine-like
            else:
                amide = any(n.GetAtomicNum() in (6, 16, 15) and dbl_o[n.GetIdx()] for n in nbrs)
                to_o = any(n.GetAtomicNum() == 8 for n in nbrs)
                multiple = any(b.GetBondType() != Chem.BondType.SINGLE for b in a.GetBonds())
                aryl = any(n.GetIsAromatic() for n in nbrs)
                basic = not (amide or to_o or multiple or aryl)
        t[i] = (z, a.GetIsAromatic(), ri.MinAtomRingSize(i), a.GetDegree(), a.GetTotalNumHs(),
                sum(n.GetAtomicNum() == 8 for n in nbrs), sum(n.GetAtomicNum() == 7 for n in nbrs), dbl_o[i],
                sum(n.GetIsAromatic() for n in nbrs), sum(dbl_o[n.GetIdx()] for n in nbrs), sugar[i], basic)
    return t


def _side(start: int, adj, blocked: set) -> int:
    seen, stack = 1 << start, [start]
    while stack:
        x = stack.pop()
        for y, k in adj[x]:
            if k not in blocked and not (seen >> y) & 1:
                seen |= 1 << y
                stack.append(y)
    return seen


def _popmass(mask: int, amass: np.ndarray) -> float:
    m, i = 0.0, 0
    while mask:
        if mask & 1:
            m += amass[i]
        mask >>= 1
        i += 1
    return m


def enumerate_events(mol):
    """[(mask of side 0, (bond k1, bond k2 or -1))], truncated flag. Side 0 holds the first atom of bond k1."""
    n = mol.GetNumAtoms()
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    single = [b.GetBondType() == Chem.BondType.SINGLE for b in mol.GetBonds()]
    label, adj = cut_classes(n, bonds)
    amass = np.array([_atom_mass(a) for a in mol.GetAtoms()])
    total = float(amass.sum())
    acyc, ring_ev = [], []
    classes: dict[int, list[int]] = {}
    for k, lab in enumerate(label):
        if lab == 0:
            if single[k]:
                acyc.append((_side(bonds[k][0], adj, {k}), (k, -1)))
        else:
            classes.setdefault(lab, []).append(k)
    for _, members in sorted(classes.items(), key=lambda kv: kv[1][0]):
        if len(members) < 2:
            continue
        blocked = set(members)
        comp_of, comps = {}, []
        for k in members:
            for end in bonds[k]:
                if end not in comp_of:
                    mask = _side(end, adj, blocked)
                    cidx = len(comps)
                    comps.append(mask)
                    i, mm = 0, mask
                    while mm:
                        if mm & 1:
                            comp_of[i] = cidx
                        mm >>= 1
                        i += 1
        if len(comps) != len(members):
            continue
        link: dict[int, list] = {}
        for k in members:
            a, b = comp_of[bonds[k][0]], comp_of[bonds[k][1]]
            link.setdefault(a, []).append((k, b))
            link.setdefault(b, []).append((k, a))
        order_comp, order_edge, cur, prev, ok = [0], [], 0, -1, True
        for _ in range(len(members)):
            nxt = [(k, c) for k, c in link.get(cur, []) if k != prev]
            if not nxt:
                ok = False
                break
            prev, cur = nxt[0]
            order_edge.append(prev)
            order_comp.append(cur)
        if not ok or order_comp[-1] != 0 or len(set(order_edge)) != len(members):
            continue
        order_comp = order_comp[:-1]
        prefix = [0]
        for c in order_comp:
            prefix.append(prefix[-1] | comps[c])
        local = []
        kk = len(members)
        for a in range(kk):
            for b in range(a + 1, kk):
                side = prefix[b + 1] ^ prefix[a + 1]
                k1, k2 = order_edge[a], order_edge[b]
                if not (side >> bonds[k1][0]) & 1:
                    side = ((1 << n) - 1) ^ side          # side 0 holds the first atom of k1
                m = _popmass(side, amass)
                local.append((abs(total - 2 * m), round(m, 4), side, (k1, k2)))
        local.sort(key=lambda t: (round(t[0], 4), t[1]))          # mass-only tie-breaks: atom order does not matter
        ring_ev.extend((s, kk2) for _, _, s, kk2 in local[:MAX_CLASS_EVENTS])
    events = acyc + ring_ev
    truncated = len(events) > MAX_EVENTS
    return events[:MAX_EVENTS], truncated, bonds, amass


def events_of(mol) -> Events | None:
    """Events of a prepared molecule (see mol_from_smiles); None when it is too large or has no atom."""
    if mol is None:
        return None
    n = mol.GetNumAtoms()
    if n > MAX_ATOMS or n < 1:
        return None
    at = atom_table(mol)
    events, truncated, bonds, amass = enumerate_events(mol)
    total = float(amass.sum())
    E = len(events)
    if E == 0:
        z = np.zeros(0)
        return Events(total, n, 0, z, z.astype(np.int8), z.astype(np.int16), z.astype(np.int16),
                      np.zeros((0, len(SIDE_COLS)), np.float32), truncated)
    nbytes = 8 * ((n + 63) // 64)
    full = (1 << n) - 1
    buf = b"".join(m.to_bytes(nbytes, "little") for s, _ in events for m in (s, full ^ s))
    raw = np.frombuffer(buf, dtype=np.uint8).reshape(2 * E, nbytes)
    member = np.unpackbits(raw, axis=1, bitorder="little")[:, :n].astype(np.float32)
    z = at[:, _ATOM_IDX["Z"]]
    n_h = at[:, _ATOM_IDX["nH"]]
    is_n = (z == 7).astype(np.float32)
    is_o = (z == 8).astype(np.float32)
    is_x = ((z != 6) & (z != 7) & (z != 8)).astype(np.float32)
    is_arom = at[:, _ATOM_IDX["arom"]]
    is_oh = ((z == 8) & (n_h > 0)).astype(np.float32)
    is_sugar = at[:, _ATOM_IDX["sugar"]]
    is_basic = at[:, _ATOM_IDX["basicN"]]
    comp = member @ np.stack([np.ones(n, np.float32), is_n, is_o, is_x, is_arom, is_oh, is_sugar, is_basic, n_h], 1)
    side_mass = member.astype(np.float64) @ amass
    # cut atoms per side
    bond_objs = list(mol.GetBonds())
    a1 = np.empty(2 * E, dtype=np.int64)
    b1 = np.empty(2 * E, dtype=np.int64)
    a2 = np.full(2 * E, -1, dtype=np.int64)
    b2 = np.full(2 * E, -1, dtype=np.int64)
    ev = np.zeros((2 * E, len(EVENT_COLS)), dtype=np.float32)
    nb = np.ones(2 * E, dtype=np.int8)
    ri = mol.GetRingInfo()
    for e, (s, (k1, k2)) in enumerate(events):
        i, j = bonds[k1]                                   # side 0 holds atom i
        a1[2 * e], b1[2 * e], a1[2 * e + 1], b1[2 * e + 1] = i, j, j, i
        bo = bond_objs[k1]
        row = (0.0 if k2 < 0 else 1.0, float(ri.MinBondRingSize(k1)), float(bo.GetIsAromatic()), float(bo.GetIsConjugated()))
        ev[2 * e] = row
        ev[2 * e + 1] = row
        if k2 >= 0:
            nb[2 * e] = nb[2 * e + 1] = 2
            u, v = bonds[k2]
            if not (s >> u) & 1:
                u, v = v, u                                # u on side 0
            a2[2 * e], b2[2 * e], a2[2 * e + 1], b2[2 * e + 1] = u, v, v, u
    X = np.empty((2 * E, len(SIDE_COLS)), dtype=np.float32)
    c = 0
    X[:, c:c + len(EVENT_COLS)] = ev
    c += len(EVENT_COLS)
    X[:, c:c + len(ATOM_COLS)] = at[a1]
    c += len(ATOM_COLS)
    X[:, c:c + len(ATOM_COLS)] = at[b1]
    c += len(ATOM_COLS)
    has2 = a2 >= 0
    blk = np.full((2 * E, len(A2_COLS)), -1.0, dtype=np.float32)
    blk[has2] = at[a2[has2]][:, _A2_IDX]
    X[:, c:c + len(A2_COLS)] = blk
    c += len(A2_COLS)
    blk = np.full((2 * E, len(A2_COLS)), -1.0, dtype=np.float32)
    blk[has2] = at[b2[has2]][:, _A2_IDX]
    X[:, c:c + len(A2_COLS)] = blk
    c += len(A2_COLS)
    heavy, nN, nO, nX, narom, nOH, nsug, nbas, nHyd = (comp[:, k] for k in range(9))
    X[:, c:c + len(PIECE_COLS)] = np.stack([heavy, (side_mass / total).astype(np.float32), nN, nO, nX, narom, nOH,
                                            nsug, nbas, nHyd], 1)
    c += len(PIECE_COLS)
    other = np.arange(2 * E) ^ 1
    X[:, c:c + len(OTHER_COLS)] = np.stack([heavy[other], nN[other], nO[other], narom[other], nsug[other],
                                            nbas[other]], 1)
    c += len(OTHER_COLS)
    assert c == len(SIDE_COLS)
    return Events(total, n, E, side_mass, nb, np.rint(nOH).astype(np.int16),
                  np.rint(nN + nO + nX).astype(np.int16), X, truncated)


def events_from_smiles(smiles: str) -> Events | None:
    return events_of(mol_from_smiles(smiles))
