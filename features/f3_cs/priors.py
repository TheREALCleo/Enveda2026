"""Tables behind the cs_prior_* columns, built from training STRUCTURES only.

    tables = PriorTables.build(structures)        # needs a SMILES column
    tables.save(path); tables = PriorTables.load(path)
    row = tables.features(mol)                    # mol: stereo-stripped RDKit molecule

    python -m features.f3_cs.priors               # build from the sample's structures.parquet into the cache

Leave-one-structure-out: a candidate that is itself a training structure
(same first InChIKey block, computed on the stereo-stripped molecule) has its
own row removed from every count and from the nearest-neighbour search. Two
tautomers of one structure stored under different InChIKeys are NOT recognised
as the same row; that is the known gap (1.7% of sample candidates have a stored
key that differs from the metric key).
"""
from __future__ import annotations

import math
import pickle
import time
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

FP_BITS = 1024
_GEN = None
_BANDS = (0.85, 0.7, 0.55, 0.4, 0.0)       # similarity floors for the popcount-bounded search
_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _popcount_rows(x: np.ndarray) -> np.ndarray:
    """Bits set per row of a uint64 matrix."""
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x).sum(axis=1, dtype=np.int64)
    return _POP8[x.view(np.uint8)].sum(axis=1, dtype=np.int64)


def fingerprint(mol) -> np.ndarray:
    """Morgan radius 2, FP_BITS bits, packed into uint64 words."""
    global _GEN
    if _GEN is None:
        _GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_BITS)
    bits = _GEN.GetFingerprintAsNumPy(mol).astype(np.uint8)
    return np.packbits(bits).view(np.uint64)


def scaffold_smiles(mol) -> str:
    try:
        return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol))
    except Exception:
        return ""


def ring_system_smiles(mol) -> tuple:
    """Canonical SMILES of each ring system (ring atoms and ring bonds only), sorted, duplicates removed."""
    from features.f3_cs.compute import ring_systems
    out = set()
    for atoms in ring_systems(mol):
        bonds = [b.GetIdx() for b in mol.GetBonds()
                 if b.IsInRing() and b.GetBeginAtomIdx() in atoms and b.GetEndAtomIdx() in atoms]
        try:
            out.add(Chem.MolFragmentToSmiles(mol, atomsToUse=sorted(atoms), bondsToUse=bonds, canonical=True))
        except Exception:
            pass
    return tuple(sorted(out))


def structure_key(mol) -> str:
    try:
        return Chem.MolToInchiKey(mol)[:14]
    except Exception:
        return ""


class PriorTables:
    def __init__(self, keys, scaffolds, ringsys, formulas, fps):
        self.keys = list(keys)
        self.row_scaffold = list(scaffolds)
        self.row_ringsys = list(ringsys)
        self.row_formula = list(formulas)
        self.key_index = {k: i for i, k in enumerate(self.keys) if k}
        self.scaffold_n: dict[str, int] = {}
        self.ringsys_n: dict[str, int] = {}
        self.formula_n: dict[str, int] = {}
        for s in self.row_scaffold:
            if s:
                self.scaffold_n[s] = self.scaffold_n.get(s, 0) + 1
        for rs in self.row_ringsys:
            for s in rs:
                self.ringsys_n[s] = self.ringsys_n.get(s, 0) + 1
        for f in self.row_formula:
            self.formula_n[f] = self.formula_n.get(f, 0) + 1
        fps = np.ascontiguousarray(fps, dtype=np.uint64)
        pop = _popcount_rows(fps)
        self.order = np.argsort(pop, kind="stable")            # rows sorted by popcount for the bounded search
        self.fps = fps[self.order]
        self.pop = pop[self.order]
        self.rank = np.empty(len(self.order), dtype=np.int64)  # original row -> position in sorted arrays
        self.rank[self.order] = np.arange(len(self.order))

    # ---- construction -----------------------------------------------------
    @classmethod
    def build(cls, structures, smiles_col: str = "normalized_smiles", key_col: str | None = None, log=None):
        """structures: DataFrame with a SMILES column. key_col: stored first InChIKey block, if trusted."""
        from features.f3_cs.compute import composition, formula_key, parse
        smiles = structures[smiles_col].tolist()
        stored = structures[key_col].tolist() if key_col else None
        keys, scaffolds, ringsys, formulas = [], [], [], []
        fps = np.zeros((len(smiles), FP_BITS // 64), dtype=np.uint64)
        t0 = time.time()
        for i, smi in enumerate(smiles):
            mol = parse(smi)
            if mol is None:
                keys.append(""); scaffolds.append(""); ringsys.append(()); formulas.append("")
                continue
            keys.append(stored[i] if stored else structure_key(mol))
            scaffolds.append(scaffold_smiles(mol))
            ringsys.append(ring_system_smiles(mol))
            formulas.append(formula_key(composition(mol)))
            fps[i] = fingerprint(mol)
            if log and (i + 1) % 25000 == 0:
                log(f"{i + 1}/{len(smiles)} structures, {time.time() - t0:.0f} s")
        return cls(keys, scaffolds, ringsys, formulas, fps)

    def save(self, path) -> None:
        inv = np.empty_like(self.fps)
        inv[self.order] = self.fps                              # back to original row order
        with open(path, "wb") as fh:
            pickle.dump(dict(keys=self.keys, scaffolds=self.row_scaffold, ringsys=self.row_ringsys,
                             formulas=self.row_formula, fps=inv), fh, protocol=4)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as fh:
            d = pickle.load(fh)
        return cls(d["keys"], d["scaffolds"], d["ringsys"], d["formulas"], d["fps"])

    # ---- queries ----------------------------------------------------------
    def max_tanimoto(self, fp: np.ndarray, exclude_row: int = -1) -> float:
        """Largest Tanimoto to any row except `exclude_row`, by a popcount-bounded band search."""
        a = int(_popcount_rows(fp[None, :])[0])
        n = len(self.pop)
        if n == 0 or a == 0:
            return np.nan
        skip = int(self.rank[exclude_row]) if exclude_row >= 0 else -1
        best, lo_done, hi_done = -1.0, None, None
        for floor in _BANDS:
            # Tanimoto <= min(a, b) / max(a, b), so only popcounts in [a * floor, a / floor] can reach `floor`
            lo = int(np.searchsorted(self.pop, math.ceil(a * floor), side="left")) if floor > 0 else 0
            hi = int(np.searchsorted(self.pop, math.floor(a / floor), side="right")) if floor > 0 else n
            parts = [(lo, hi)] if lo_done is None else [(lo, lo_done), (hi_done, hi)]
            for s, e in parts:
                if e <= s:
                    continue
                inter = _popcount_rows(self.fps[s:e] & fp)
                tan = inter / (self.pop[s:e] + a - inter)
                if s <= skip < e:
                    tan[skip - s] = -1.0
                if tan.size:
                    best = max(best, float(tan.max()))
            lo_done, hi_done = (lo, hi) if lo_done is None else (min(lo, lo_done), max(hi, hi_done))
            if best >= floor:
                break
        return best if best >= 0 else np.nan

    def features(self, mol) -> dict:
        from features.f3_cs.compute import composition, formula_key
        row = self.key_index.get(structure_key(mol), -1)
        scaf = scaffold_smiles(mol)
        rings = ring_system_smiles(mol)
        form = formula_key(composition(mol))
        out = {}
        if scaf:
            own = row >= 0 and self.row_scaffold[row] == scaf
            out["cs_prior_scaffold_logn"] = math.log1p(max(self.scaffold_n.get(scaf, 0) - own, 0))
        else:
            out["cs_prior_scaffold_logn"] = np.nan
        if rings:
            own_rings = set(self.row_ringsys[row]) if row >= 0 else set()
            out["cs_prior_ringsys_logn"] = math.log1p(min(max(self.ringsys_n.get(s, 0) - (s in own_rings), 0) for s in rings))
        else:
            out["cs_prior_ringsys_logn"] = np.nan
        own = row >= 0 and self.row_formula[row] == form
        out["cs_prior_formula_logn"] = math.log1p(max(self.formula_n.get(form, 0) - own, 0))
        try:
            out["cs_prior_max_tanimoto"] = self.max_tanimoto(fingerprint(mol), row)
        except Exception:
            out["cs_prior_max_tanimoto"] = np.nan
        return out


def cache_path() -> Path:
    from features.common.paths import SAMPLE_DIR
    return SAMPLE_DIR / "cache_f3" / "prior_tables.pkl"


def load_sample_tables() -> PriorTables:
    return PriorTables.load(cache_path())


if __name__ == "__main__":
    from features.common import sample
    structures = sample.load_structures()
    out = cache_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tables = PriorTables.build(structures, key_col="inchikey14", log=lambda m: print(m, flush=True))
    tables.save(out)
    print(f"saved {out} ({len(tables.keys)} rows, {len(tables.scaffold_n)} scaffolds, "
          f"{len(tables.ringsys_n)} ring systems, {len(tables.formula_n)} formulas) in {time.time() - t0:.0f} s")
