"""Exclusion-aware values for the four cs_prior_ columns.

features.f3_cs.priors.PriorTables.features removes a candidate's own training row and nothing else.
That is right at test time. It is wrong for a class-2 training row: the true structure is still in the
tables there, so every decoy that shares its formula, scaffold or ring system counts one structure
more than the truth does, and the truth's nearest decoys see it as a near neighbour. In a real class-2
molecule the truth is not a training structure at all. A ranker given both would learn "the candidate
whose formula count is one lower is the answer".

`HidingPriors` computes the same four features through the same PriorTables.features call, after
taking named rows out of the tables and putting them back afterwards:

    with priors.hidden([true_key]):            # class 2: the truth is not a training structure
        row = priors.features(mol, cand_key)   # and the candidate never counts itself

Rows are named by the official metric key (the tables hold one row per key), which also closes the
gap the F3 report names: a candidate stored in training as another tautomer is still left out.
A test checks that hiding a structure equals rebuilding the tables without it.
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np

PRIOR_COLUMNS = ("cs_prior_scaffold_logn", "cs_prior_ringsys_logn", "cs_prior_formula_logn", "cs_prior_max_tanimoto")


class HidingPriors:
    def __init__(self, tables, row_keys):
        self.t = tables
        self.row_of = {k: i for i, k in enumerate(row_keys) if isinstance(k, str) and k}
        self._hidden: dict[int, tuple] = {}

    # ---- hide / restore one row of the tables
    def _hide(self, r: int) -> None:
        t = self.t
        scaf = t.row_scaffold[r]
        if scaf:
            t.scaffold_n[scaf] -= 1
        for s in t.row_ringsys[r]:
            t.ringsys_n[s] -= 1
        t.formula_n[t.row_formula[r]] -= 1
        pos = int(t.rank[r])
        saved_fp = t.fps[pos].copy()
        t.fps[pos] = 0                       # Tanimoto 0 to everything: never a nearest neighbour
        key = t.keys[r]
        had_key = bool(key) and t.key_index.get(key) == r
        if had_key:
            del t.key_index[key]             # so features() does not subtract the row a second time
        self._hidden[r] = (saved_fp, had_key)

    def _restore(self, r: int) -> None:
        t = self.t
        saved_fp, had_key = self._hidden.pop(r)
        scaf = t.row_scaffold[r]
        if scaf:
            t.scaffold_n[scaf] += 1
        for s in t.row_ringsys[r]:
            t.ringsys_n[s] += 1
        t.formula_n[t.row_formula[r]] += 1
        t.fps[int(t.rank[r])] = saved_fp
        if had_key:
            t.key_index[t.keys[r]] = r

    @contextmanager
    def hidden(self, keys):
        """Take the rows of these metric keys out of the tables for the duration of the block."""
        rows = []
        for k in keys or ():
            r = self.row_of.get(k)
            if r is not None and r not in self._hidden:
                self._hide(r)
                rows.append(r)
        try:
            yield self
        finally:
            for r in reversed(rows):
                self._restore(r)

    def features(self, mol, cand_key) -> dict:
        """The four prior features of a stereo-stripped RDKit molecule, its own row (by metric key) left out."""
        with self.hidden([cand_key]):
            return self.t.features(mol)


def prior_frame(pairs, hp: HidingPriors, hidden_by_group: dict) -> np.ndarray:
    """float32 [n_pairs, 4] in PRIOR_COLUMNS order for a pair grid (molecule_id, cand_key, smiles).

    hidden_by_group: molecule_id -> metric keys hidden for every candidate of that group (the truth for
    class-2 groups, nothing for class-1 groups). Values that do not depend on a group's hidden set are
    computed once per candidate.
    """
    from features.f3_cs.compute import parse
    out = np.full((len(pairs), len(PRIOR_COLUMNS)), np.nan, dtype=np.float32)
    mols, base = {}, {}

    def mol_of(smiles):
        if smiles not in mols:
            mols[smiles] = parse(smiles)
        return mols[smiles]

    groups = pairs.groupby("molecule_id", sort=False).indices
    keys, smiles = pairs["cand_key"].to_numpy(), pairs["smiles"].to_numpy()
    for gid, idx in groups.items():
        hidden = [k for k in (hidden_by_group.get(gid) or ()) if k in hp.row_of]
        with hp.hidden(hidden):
            for i in idx:
                mol = mol_of(smiles[i])
                if mol is None:
                    continue
                if hidden:
                    try:
                        row = hp.features(mol, keys[i])
                    except Exception:
                        continue
                else:
                    ck = (keys[i], smiles[i])
                    if ck not in base:
                        try:
                            base[ck] = hp.features(mol, keys[i])
                        except Exception:
                            base[ck] = None
                    row = base[ck]
                    if row is None:
                        continue
                out[i] = [row.get(c, np.nan) for c in PRIOR_COLUMNS]
    return out
