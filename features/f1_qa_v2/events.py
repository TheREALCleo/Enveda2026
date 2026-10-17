"""Depth-1 cleavage events of a candidate, each with a bond type.

An EVENT is what F3-cf calls a depth-1 event (features/f3_cf/fragmenter.py): one acyclic single bond cut,
or a ring opening, i.e. two bonds of one cycle-equivalence class (bonds lying on exactly the same cycles),
whose joint removal splits the molecule in two. Each event gives two PIECES. Unlike F3-cf, which pools
all fragments into one mass list, every event here keeps a TYPE, so that a learnt table can say how often
a cleavage of that type shows up as a peak at a given collision energy and ion class.

Atom types (computed on the stereo-free heavy-atom graph of the SMILES as given; the harness passes the
metric's canonical tautomer):

    fine   element, aromatic, in a non-aromatic ring, heavy degree, attached H (capped at 3), heteroatom
           neighbours (capped at 2), carbonyl-like (double bond to O or S)      e.g. 'C|r|3|1|2|-'
    mid    element, aromatic, carbonyl-like, any heteroatom neighbour           e.g. 'C|-|1|'
    coarse element and aromaticity                                              e.g. 'C', 'ca'

Event types:

    acyclic  fine   'A:' + the two fine atom types, sorted            coarse  'A:' + two coarse types, sorted
    ring     fine   'R:' + the two bonds as (two mid types, order), sorted
             coarse 'R:' + aromatic or aliphatic + whether any of the four atoms is not carbon

Caps: at most MAX_CLASS_EVENTS ring events per cycle class (lightest smaller piece first, F3-cf's rule),
MAX_ATOMS heavy atoms (larger candidates get no events and NaN features). All orderings use masses and
type strings, never atom indices, so the result does not depend on atom order.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rdkit import Chem, RDLogger

from features.common import chem
from features.f3_cf.fragmenter import cut_classes, largest_part

RDLogger.DisableLog("rdApp.*")

MAX_ATOMS = 120
MAX_CLASS_EVENTS = 60
_H = chem.MONO["H"]
_PT = Chem.GetPeriodicTable()
_ORDER = {Chem.BondType.SINGLE: "1", Chem.BondType.DOUBLE: "2", Chem.BondType.TRIPLE: "3",
          Chem.BondType.AROMATIC: "a"}


@dataclass
class Events:
    """Events of one candidate. Arrays are indexed by event; pieces are (a, b) per event."""
    mass: float               # mass of the fragmented (largest) part, hydrogens on their atoms
    fine: list                # fine type string per event
    coarse: list              # coarse type string per event
    nb: np.ndarray            # int8, bonds cut (1 acyclic, 2 ring opening)
    m_a: np.ndarray           # float64, mass of piece a (atoms with their own H)
    m_b: np.ndarray
    oh_a: np.ndarray          # int16, O-H groups in piece a
    oh_b: np.ndarray
    het_a: np.ndarray         # int16, non-carbon heavy atoms in piece a
    het_b: np.ndarray

    @property
    def n(self) -> int:
        return len(self.fine)


def _atom_mass(atom) -> float:
    sym = atom.GetSymbol()
    base = chem.MONO[sym] if sym in chem.MONO else _PT.GetMostCommonIsotopeMass(atom.GetAtomicNum())
    return base + atom.GetTotalNumHs() * _H


def atom_types(mol):
    """(fine, mid, coarse) type strings per atom."""
    fine, mid, coarse = [], [], []
    for a in mol.GetAtoms():
        sym = a.GetSymbol()
        arom = a.GetIsAromatic()
        ring = a.IsInRing() and not arom
        nhet = sum(1 for n in a.GetNeighbors() if n.GetAtomicNum() not in (1, 6))
        carbonyl = any(b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(a).GetAtomicNum() in (8, 16)
                       for b in a.GetBonds())
        c = sym.lower() + "a" if arom else sym
        coarse.append(c)
        mid.append(f"{c}|{'=' if carbonyl else '-'}|{1 if nhet else 0}")
        fine.append(f"{c}|{'r' if ring else '-'}|{a.GetDegree()}|{min(a.GetTotalNumHs(), 3)}|{min(nhet, 2)}|"
                    f"{'=' if carbonyl else '-'}")
    return fine, mid, coarse


def _side(start: int, adj, blocked) -> np.ndarray:
    seen = np.zeros(len(adj), dtype=bool)
    seen[start] = True
    stack = [start]
    while stack:
        x = stack.pop()
        for y, k in adj[x]:
            if k not in blocked and not seen[y]:
                seen[y] = True
                stack.append(y)
    return seen


def _empty(mass: float) -> Events:
    z = lambda t: np.zeros(0, dtype=t)
    return Events(mass, [], [], z("int8"), z("float64"), z("float64"), z("int16"), z("int16"), z("int16"), z("int16"))


def events_of_mol(mol) -> Events | None:
    """Events of an RDKit molecule (its largest part); None when it has more than MAX_ATOMS heavy atoms."""
    mol = largest_part(mol)
    n = mol.GetNumAtoms()
    if n > MAX_ATOMS:
        return None
    atoms = list(mol.GetAtoms())
    amass = np.array([_atom_mass(a) for a in atoms])
    total = float(amass.sum())
    if n < 2:
        return _empty(total)
    is_oh = np.array([a.GetAtomicNum() == 8 and a.GetTotalNumHs() > 0 for a in atoms], dtype=np.int16)
    is_het = np.array([a.GetAtomicNum() != 6 for a in atoms], dtype=np.int16)
    fine_t, mid_t, coarse_t = atom_types(mol)
    blist = list(mol.GetBonds())
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in blist]
    order = [_ORDER.get(b.GetBondType(), "1") for b in blist]
    label, adj = cut_classes(n, bonds)

    rows = []          # (fine, coarse, nb, mask)

    def pair_str(t, i, j):
        x, y = t[i], t[j]
        return f"{x}~{y}" if x <= y else f"{y}~{x}"

    classes: dict[int, list[int]] = {}
    for k, lab in enumerate(label):
        if lab == 0:
            if order[k] == "1":
                i, j = bonds[k]
                rows.append(("A:" + pair_str(fine_t, i, j), "A:" + pair_str(coarse_t, i, j), 1,
                             _side(i, adj, (k,))))
        else:
            classes.setdefault(lab, []).append(k)
    for members in classes.values():
        if len(members) < 2:
            continue
        bdesc = {k: pair_str(mid_t, *bonds[k]) + "/" + order[k] for k in members}
        local = []
        for x in range(len(members)):
            for y in range(x + 1, len(members)):
                k1, k2 = members[x], members[y]
                side = _side(bonds[k1][0], adj, (k1, k2))
                if side.all():
                    continue                                        # not a cut (defensive)
                d1, d2 = sorted((bdesc[k1], bdesc[k2]))
                arom = "ar" if "a" in (order[k1], order[k2]) else "al"
                het = "x" if any(is_het[i] for i in (*bonds[k1], *bonds[k2])) else "c"
                m = float(amass[side].sum())
                local.append((min(m, total - m), d1 + "&" + d2, ("R:" + d1 + "&" + d2, f"R:{arom}{het}", 2, side)))
        if len(local) > MAX_CLASS_EVENTS:
            local.sort(key=lambda t: (round(t[0], 4), t[1]))
            local = local[:MAX_CLASS_EVENTS]
        rows.extend(t[2] for t in local)
    if not rows:
        return _empty(total)
    member = np.stack([r[3] for r in rows]).astype(np.float64)       # events x atoms, piece a
    m_a = member @ amass
    oh_a = (member @ is_oh).round().astype(np.int16)
    het_a = (member @ is_het).round().astype(np.int16)
    return Events(total, [r[0] for r in rows], [r[1] for r in rows], np.array([r[2] for r in rows], dtype=np.int8),
                  m_a, total - m_a, oh_a, (int(is_oh.sum()) - oh_a).astype(np.int16), het_a,
                  (int(is_het.sum()) - het_a).astype(np.int16))


def events_of_smiles(smiles: str) -> Events | None:
    """Events of a SMILES (stereo removed); None when it cannot be parsed or is too large."""
    if not isinstance(smiles, str) or not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    return events_of_mol(mol)
