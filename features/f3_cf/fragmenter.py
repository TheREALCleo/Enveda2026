"""Bounded combinatorial fragmenter on RDKit molecular graphs.

Own implementation. The approach (fragments as atom bit sets of the intact
graph, cost = weighted count of the bonds on the fragment's boundary, hydrogen
shifts applied at matching time) follows MAGMa (Ridder et al. 2012; bond
weights from NLeSC/MAGMa pars.py, Apache-2.0) and the MAGMa-style engine in
coleygroup/ms-pred (src/ms_pred/magma/fragmentation.py, MIT, (c) 2023 Samuel
Goldman), both read for the method; no code was copied. Scoring ideas from
MetFrag (LGPL) are taken from the papers only.

Definitions (also in specs.py):
- depth-1 event: one acyclic single bond cut, or a ring opening = two ring
  bonds whose joint removal disconnects the molecule. Two ring bonds do that
  exactly when they lie on the same set of cycles (cycle-equivalent bonds),
  which is found exactly from a spanning tree: every non-tree bond gets one
  bit, every tree bond the bits of the fundamental cycles through it, and
  bonds with equal non-zero labels form a class. Any two bonds of a class are
  one event.
- each event splits the molecule into two PIECES; both are depth-1 fragments.
- depth-2 fragment: molecule minus one piece of each of two events from
  different classes whose pieces are disjoint. Exactly one such pair of pieces
  exists per pair of events and the remainder is always connected, so this is
  the complete set of fragments reachable by two events, without any
  connectivity test.
- caps: at most MAX_CLASS_EVENTS events per ring class (those with the lightest
  smaller piece are kept), MAX_EVENTS events in total (cheapest first), and
  MAX_DEPTH2 depth-2 fragments (lowest (cost, mass) first). All tie-breaks use
  mass and cost, so the result does not depend on atom order.

A molecule with several disconnected parts is fragmented as its largest part.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rdkit import Chem

from features.common import chem

MAX_ATOMS = 120            # heavy atoms; larger candidates are not fragmented
MAX_CLASS_EVENTS = 300
MAX_EVENTS = 800
MAX_DEPTH2 = 20000

_H = chem.MONO["H"]
_PT = Chem.GetPeriodicTable()
_ORDER_W = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2, Chem.BondType.TRIPLE: 3, Chem.BondType.AROMATIC: 3}


@dataclass
class Fragments:
    """Fragments of one candidate, sorted by mass. Index 0..n-1 over depth-1 pieces and depth-2 fragments."""
    mol_mass: float            # mass of the fragmented (largest) part
    n_heavy: int
    mass: np.ndarray           # float64, ascending
    nb: np.ndarray             # int16, bonds cut to isolate the fragment
    cost: np.ndarray           # float32, MAGMa-style bond cost
    depth: np.ndarray          # int8, 1 or 2
    n_oh: np.ndarray           # int16, O-H groups in the fragment
    n_het: np.ndarray          # int16, non-carbon heavy atoms in the fragment
    ev_a: np.ndarray           # int32, event of the (first) cut
    ev_b: np.ndarray           # int32, second event for depth 2, else -1
    piece: np.ndarray          # int32, piece index for depth-1 fragments, else -1
    par_a: np.ndarray          # int32, depth 2: piece index of the parent fragment after the first event alone
    par_b: np.ndarray          # int32, same for the second event
    n_events: int
    event_cheap: np.ndarray    # bool per event: acyclic C-heteroatom single bond, both pieces >= 3 heavy atoms
    n_pieces: int
    n_depth2: int
    truncated: bool


def _atom_mass(atom) -> float:
    sym = atom.GetSymbol()
    base = chem.MONO[sym] if sym in chem.MONO else _PT.GetMostCommonIsotopeMass(atom.GetAtomicNum())
    return base + atom.GetTotalNumHs() * _H


def largest_part(mol):
    parts = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    if len(parts) <= 1:
        return mol
    return max(parts, key=lambda m: (m.GetNumHeavyAtoms(), Chem.MolToSmiles(m)))


def cut_classes(n: int, bonds: list[tuple[int, int]]):
    """Cycle-equivalence label per bond (0 = bridge). Exact, via fundamental cycles of a spanning forest."""
    adj = [[] for _ in range(n)]
    for k, (i, j) in enumerate(bonds):
        adj[i].append((j, k))
        adj[j].append((i, k))
    parent, pbond, level = [-1] * n, [-1] * n, [-1] * n
    tree = [False] * len(bonds)
    for root in range(n):
        if level[root] >= 0:
            continue
        level[root] = 0
        queue = [root]
        for x in queue:
            for y, k in adj[x]:
                if level[y] < 0:
                    level[y], parent[y], pbond[y] = level[x] + 1, x, k
                    tree[k] = True
                    queue.append(y)
    label = [0] * len(bonds)
    bit = 1
    for k, (u, v) in enumerate(bonds):
        if tree[k]:
            continue
        label[k] = bit
        while u != v:                       # walk both ends up to their meeting point
            if level[u] < level[v]:
                u, v = v, u
            label[pbond[u]] ^= bit
            u = parent[u]
        bit <<= 1
    return label, adj


def _side(start: int, adj, blocked: set) -> int:
    """Bit set of atoms reachable from `start` without crossing the blocked bonds."""
    seen, stack = 1 << start, [start]
    while stack:
        x = stack.pop()
        for y, k in adj[x]:
            if k not in blocked and not (seen >> y) & 1:
                seen |= 1 << y
                stack.append(y)
    return seen


def _empty(mass: float, n_heavy: int) -> Fragments:
    z = lambda t: np.zeros(0, dtype=t)
    return Fragments(mass, n_heavy, z("float64"), z("int16"), z("float32"), z("int8"), z("int16"), z("int16"),
                     z("int32"), z("int32"), z("int32"), z("int32"), z("int32"), 0, np.zeros(0, dtype=bool), 0, 0, False)


def fragment(mol) -> Fragments | None:
    """Fragments of a (stereo-stripped) RDKit molecule; None when it is too large."""
    mol = largest_part(mol)
    n = mol.GetNumAtoms()
    atoms = list(mol.GetAtoms())
    amass = np.array([_atom_mass(a) for a in atoms])
    total = float(amass.sum())
    if n > MAX_ATOMS:
        return None
    if n < 2:
        return _empty(total, n)
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    bw = []
    for b in mol.GetBonds():
        hetero = b.GetBeginAtom().GetAtomicNum() != 6 or b.GetEndAtom().GetAtomicNum() != 6
        bw.append(_ORDER_W.get(b.GetBondType(), 3) * (1 if hetero else 2))
    single = [b.GetBondType() == Chem.BondType.SINGLE for b in mol.GetBonds()]
    label, adj = cut_classes(n, bonds)
    full = (1 << n) - 1

    # ---- depth-1 events: (mask of one piece, bonds cut, cost, class id, smaller-piece mass) ----
    def mask_mass(mask: int) -> float:
        m, i = 0.0, 0
        while mask:
            if mask & 1:
                m += amass[i]
            mask >>= 1
            i += 1
        return m

    events = []
    classes: dict[int, list[int]] = {}
    for k, lab in enumerate(label):
        if lab == 0:
            if single[k]:
                side = _side(bonds[k][0], adj, {k})
                events.append((side, 1, bw[k], -(k + 1), True))
        else:
            classes.setdefault(lab, []).append(k)
    for cid, (lab, members) in enumerate(sorted(classes.items(), key=lambda kv: kv[1][0])):
        if len(members) < 2:
            continue
        blocked = set(members)
        comp_of, comps = {}, []
        for k in members:                                   # label the pieces left when the whole class is cut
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
            continue                                        # not a simple cycle of pieces; skip defensively
        link: dict[int, list] = {}
        for k in members:
            a, b = comp_of[bonds[k][0]], comp_of[bonds[k][1]]
            link.setdefault(a, []).append((k, b))
            link.setdefault(b, []).append((k, a))
        order_comp, order_edge, cur, prev = [0], [], 0, -1
        ok = True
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
        order_comp = order_comp[:-1]                        # comps[t] --order_edge[t]--> comps[t+1 mod k]
        prefix = [0]
        for c in order_comp:
            prefix.append(prefix[-1] | comps[c])
        local = []
        kk = len(members)
        for a in range(kk):
            for b in range(a + 1, kk):
                side = prefix[b + 1] ^ prefix[a + 1]        # comps a+1 .. b
                local.append((side, 2, bw[order_edge[a]] + bw[order_edge[b]], cid, False))
        if len(local) > MAX_CLASS_EVENTS:
            keyed = []
            for ev in local:
                m = mask_mass(ev[0])
                keyed.append((min(m, total - m), ev[2], ev))
            keyed.sort(key=lambda t: (round(t[0], 4), t[1]))
            local = [t[2] for t in keyed[:MAX_CLASS_EVENTS]]
        events.extend(local)

    truncated = False
    if len(events) > MAX_EVENTS:
        keyed = []
        for ev in events:
            m = mask_mass(ev[0])
            keyed.append((ev[2], round(min(m, total - m), 4), ev))
        keyed.sort(key=lambda t: (t[0], t[1]))
        events = [t[2] for t in keyed[:MAX_EVENTS]]
        truncated = True
    n_events = len(events)
    if n_events == 0:
        return _empty(total, n)

    # ---- pieces: 2e is the stored side of event e, 2e+1 its complement ----
    nbytes = 8 * ((n + 63) // 64)
    buf = b"".join(m.to_bytes(nbytes, "little") for ev in events for m in (ev[0], full ^ ev[0]))
    raw = np.frombuffer(buf, dtype=np.uint8).reshape(2 * n_events, nbytes)
    member = np.unpackbits(raw, axis=1, bitorder="little")[:, :n].astype(np.float64)
    words = raw.view(np.uint64).reshape(2 * n_events, nbytes // 8)
    n_h = np.array([a.GetTotalNumHs() for a in atoms], dtype=np.float64)
    is_oh = np.array([a.GetAtomicNum() == 8 and a.GetTotalNumHs() > 0 for a in atoms], dtype=np.float64)
    is_het = np.array([a.GetAtomicNum() != 6 for a in atoms], dtype=np.float64)
    p_mass = member @ amass
    p_oh = member @ is_oh
    p_het = member @ is_het
    p_heavy = member.sum(axis=1)
    p_nb = np.repeat(np.array([ev[1] for ev in events], dtype=np.int64), 2)
    p_cost = np.repeat(np.array([ev[2] for ev in events], dtype=np.float64), 2)
    p_class = np.repeat(np.array([ev[3] for ev in events], dtype=np.int64), 2)
    p_event = np.repeat(np.arange(n_events), 2)
    tot_oh, tot_het = float(is_oh.sum()), float(is_het.sum())
    cheap = np.array([ev[4] and ev[2] == 1 for ev in events], dtype=bool)
    cheap &= (p_heavy[0::2] >= 3) & (p_heavy[1::2] >= 3)

    # ---- depth 2: molecule minus two disjoint pieces of different classes ----
    P = 2 * n_events
    disjoint = np.ones((P, P), dtype=bool)
    for w in range(words.shape[1]):
        col = words[:, w]
        disjoint &= (col[:, None] & col[None, :]) == 0
    disjoint &= p_class[:, None] != p_class[None, :]
    ii, jj = np.nonzero(np.triu(disjoint, k=1))
    d2_mass = total - p_mass[ii] - p_mass[jj]
    d2_cost = p_cost[ii] + p_cost[jj]
    if len(ii) > MAX_DEPTH2:
        keep = np.lexsort((np.round(d2_mass, 4), d2_cost))[:MAX_DEPTH2]
        ii, jj, d2_mass, d2_cost = ii[keep], jj[keep], d2_mass[keep], d2_cost[keep]
        truncated = True
    n2 = len(ii)

    mass = np.concatenate([p_mass, d2_mass])
    nb = np.concatenate([p_nb, p_nb[ii] + p_nb[jj]])
    cost = np.concatenate([p_cost, d2_cost])
    depth = np.concatenate([np.ones(P, dtype=np.int8), np.full(n2, 2, dtype=np.int8)])
    n_oh = np.concatenate([p_oh, tot_oh - p_oh[ii] - p_oh[jj]])
    n_het = np.concatenate([p_het, tot_het - p_het[ii] - p_het[jj]])
    ev_a = np.concatenate([p_event, p_event[ii]])
    ev_b = np.concatenate([np.full(P, -1), p_event[jj]])
    piece = np.concatenate([np.arange(P), np.full(n2, -1)])
    par_a = np.concatenate([np.full(P, -1), ii ^ 1])
    par_b = np.concatenate([np.full(P, -1), jj ^ 1])
    order = np.argsort(mass, kind="stable")
    take = lambda x, t: np.ascontiguousarray(x[order]).astype(t)
    return Fragments(total, n, take(mass, "float64"), take(nb, "int16"), take(cost, "float32"), take(depth, "int8"),
                     take(np.rint(n_oh), "int16"), take(np.rint(n_het), "int16"), take(ev_a, "int32"),
                     take(ev_b, "int32"), take(piece, "int32"), take(par_a, "int32"), take(par_b, "int32"),
                     n_events, cheap, P, n2, truncated)
