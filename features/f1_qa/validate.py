"""Sample diagnostics for F1. Reads labels for VALIDATION only; compute.py never does.

    python -m features.f1_qa.validate            # writes data/fe_sample/cache_f1/diagnostics.csv and prints

Per feature: coverage and spread (diagnose.basic_stats), source shift (KS between
the two Enveda sources), the closest other qa_ column (absolute Spearman),
correlation with label-derived structure properties (pooled, and averaged within
source because the two sources differ in chemistry), and two stability numbers:
drop-one (one random spectrum removed) and split-half (two disjoint halves of a
molecule's spectra), both as Spearman across molecules, seed 0.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from features.common import chem, sample
from features.common.paths import SAMPLE_DIR
from features.f1_qa.compute import ALL_NAMES, compute
from features.tools import diagnose

CACHE = SAMPLE_DIR / "cache_f1"
SEED = 0


# ----------------------------------------------------------------------------- label-derived properties
def _sugar_rings(mol) -> int:
    from rdkit import Chem
    n = 0
    for ring in mol.GetRingInfo().AtomRings():
        if len(ring) not in (5, 6):
            continue
        atoms = [mol.GetAtomWithIdx(i) for i in ring]
        carbons = [a for a in atoms if a.GetSymbol() == "C"]
        if sum(a.GetSymbol() == "O" for a in atoms) != 1 or len(carbons) != len(ring) - 1:
            continue
        if any(a.GetHybridization() != Chem.HybridizationType.SP3 for a in carbons):
            continue
        exo = sum(any(nb.GetSymbol() == "O" and nb.GetIdx() not in ring for nb in a.GetNeighbors()) for a in carbons)
        if exo >= len(ring) - 3:
            n += 1
    return n


def properties(labels: pd.DataFrame) -> pd.DataFrame:
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    smarts = {k: Chem.MolFromSmarts(v) for k, v in dict(
        cooh="C(=O)[OX2H1,OX1-]", phenol="c[OX2H]", oh_aliph="[CX4][OX2H]",
        amine_aliph="[NX3;!$(NC=[O,S,N]);!$(N-a);!$(N-S(=O)=O);!$(N-[OX2,OX1])]([#6])",
        n_pyridine="[nX2]", ester="[#6][CX3](=O)[OX2H0][#6]", amide="C(=O)[NX3]",
        sulf="S(=O)(=O)[OX2,OX1]", carbonyl="[CX3]=[OX1]").items()}
    rows = []
    for r in labels.itertuples():
        comp = chem.parse_formula(r.molecular_formula)
        mol = Chem.MolFromSmiles(r.normalized_smiles)
        c, h, n, o = (comp.get(e, 0) for e in "CHNO")
        hal = sum(comp.get(e, 0) for e in ("F", "Cl", "Br", "I"))
        row = dict(molecule_id=r.molecule_id, mass=r.mono_mass, n_c=c, n_h=h, n_n=n, n_o=o, n_s=comp.get("S", 0),
                   n_hal=hal, n_heavy_hal=sum(comp.get(e, 0) for e in ("Cl", "Br", "I")),
                   h_per_c=h / max(c, 1), o_per_c=o / max(c, 1), h_frac_mass=h * 1.00783 / r.mono_mass,
                   rdbe=chem.rdbe(comp), rdbe_per_c=chem.rdbe(comp) / max(c, 1), n_odd=float(n % 2), has_n=float(n > 0),
                   n_sugar=_sugar_rings(mol), arom_rings=rdMolDescriptors.CalcNumAromaticRings(mol),
                   rings=rdMolDescriptors.CalcNumRings(mol), fsp3=rdMolDescriptors.CalcFractionCSP3(mol),
                   rot_bonds=rdMolDescriptors.CalcNumRotatableBonds(mol),
                   arom_atom_frac=sum(a.GetIsAromatic() for a in mol.GetAtoms()) / mol.GetNumAtoms())
        for key, patt in smarts.items():
            row[f"n_{key}"] = len(mol.GetSubstructMatches(patt))
        row["has_sugar"] = float(row["n_sugar"] > 0)
        row["has_cooh"] = float(row["n_cooh"] > 0)
        row["has_acid"] = float(row["n_cooh"] + row["n_phenol"] + row["n_sulf"] > 0)
        row["has_basic_n"] = float(row["n_amine_aliph"] + row["n_n_pyridine"] > 0)
        row["has_amine"] = float(row["n_amine_aliph"] > 0)
        row["rot_per_heavy"] = row["rot_bonds"] / mol.GetNumAtoms()
        rows.append(row)
    return pd.DataFrame(rows).set_index("molecule_id")


# ----------------------------------------------------------------------------- statistics
def _spearman(x: np.ndarray, y: np.ndarray, min_n: int = 25) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < min_n or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return np.nan
    return float(np.corrcoef(rankdata(x[ok]), rankdata(y[ok]))[0, 1])


def _partial_spearman(x, y, z, min_n: int = 25) -> float:
    """Spearman of x and y after removing rank-linear dependence on z."""
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if ok.sum() < min_n or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return np.nan
    rx, ry, rz = (rankdata(v[ok]) for v in (x, y, z))
    res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)
    ex, ey = res(rx), res(ry)
    if ex.std() == 0 or ey.std() == 0:
        return np.nan
    return float(np.corrcoef(ex, ey)[0, 1])


def property_table(table: pd.DataFrame, props: pd.DataFrame, source: pd.Series) -> pd.DataFrame:
    """Every (feature, property) pair: pooled, within-source mean and mass-partial Spearman."""
    props = props.reindex(table.index)
    src = source.reindex(table.index).to_numpy()
    mass = props["mass"].to_numpy(dtype=float)
    out = []
    for feat in table.columns:
        x = table[feat].to_numpy(dtype=float)
        for prop in props.columns:
            y = props[prop].to_numpy(dtype=float)
            within = [_spearman(x[src == s], y[src == s]) for s in np.unique(src)]
            out.append(dict(feature=feat, prop=prop, rho=_spearman(x, y),
                            rho_within=float(np.nanmean(within)) if np.isfinite(within).any() else np.nan,
                            rho_within_min_abs=float(np.nanmin(np.abs(within))) if np.isfinite(within).all() else np.nan,
                            same_sign=bool(np.isfinite(within).all() and len(set(np.sign(within))) == 1),
                            rho_partial_mass=_partial_spearman(x, y, mass) if prop != "mass" else np.nan,
                            n=int((np.isfinite(x) & np.isfinite(y)).sum())))
    return pd.DataFrame(out)


def stability(spectra: pd.DataFrame, full: pd.DataFrame) -> pd.DataFrame:
    """Drop-one and split-half stability of every column (Spearman across molecules)."""
    rng = np.random.default_rng(SEED)
    drop, half_a, half_b = [], [], []
    for _, idx in spectra.groupby("molecule_id", sort=False).indices.items():
        idx = np.asarray(idx)
        if len(idx) < 2:
            continue
        perm = rng.permutation(idx)
        drop.extend(perm[1:])
        half_a.extend(perm[: len(perm) // 2])
        half_b.extend(perm[len(perm) // 2:])
    t_drop = compute(spectra.iloc[sorted(drop)], include_dropped=True)
    t_a = compute(spectra.iloc[sorted(half_a)], include_dropped=True)
    t_b = compute(spectra.iloc[sorted(half_b)], include_dropped=True)
    rows = []
    for col in full.columns:
        f = full[col].reindex(t_drop.index).to_numpy(dtype=float)
        d = t_drop[col].to_numpy(dtype=float)
        a, b = t_a[col].to_numpy(dtype=float), t_b[col].reindex(t_a.index).to_numpy(dtype=float)
        rows.append(dict(feature=col, stab_drop1=_spearman(f, d), n_drop1=int((np.isfinite(f) & np.isfinite(d)).sum()),
                         stab_half=_spearman(a, b), n_half=int((np.isfinite(a) & np.isfinite(b)).sum())))
    return pd.DataFrame(rows).set_index("feature")


def nearest_neighbour(table: pd.DataFrame) -> pd.DataFrame:
    corr = table.rank().corr(min_periods=25).abs()
    np.fill_diagonal(corr.values, np.nan)
    return pd.DataFrame(dict(nearest=corr.idxmax(), nearest_rho=corr.max()))


def main(argv) -> int:
    pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 30)
    CACHE.mkdir(parents=True, exist_ok=True)
    spectra, labels = sample.load_queries(), sample.load_labels()
    t0 = time.time()
    table = compute(spectra, include_dropped=True)
    seconds = time.time() - t0
    props = properties(labels)
    source = labels.set_index("molecule_id").source_lib

    stats = diagnose.basic_stats(table)
    stats["ks_source"] = diagnose.source_shift(table, labels)
    stats = stats.join(nearest_neighbour(table)).join(stability(spectra, table))
    pt = property_table(table, props, source)
    pt.to_csv(CACHE / "property_correlations.csv", index=False)
    pt["score"] = pt.rho_within.abs()
    best = pt.sort_values("score", ascending=False).groupby("feature", sort=False).head(1).set_index("feature")
    stats["best_prop"] = best.prop
    stats["rho_pooled"] = best.rho
    stats["rho_within"] = best.rho_within
    stats["rho_partial_mass"] = best.rho_partial_mass
    stats.to_csv(CACHE / "diagnostics.csv")
    diagnose.redundancy(table, 0.90).to_csv(CACHE / "redundancy_090.csv", index=False)

    print(f"compute: {len(table)} molecules x {table.shape[1]} columns in {seconds:.2f} s "
          f"({seconds / len(table) * 1e3:.2f} ms per molecule)")
    show = ["coverage", "n_unique", "frac_zero", "std", "ks_source", "nearest", "nearest_rho", "stab_drop1",
            "stab_half", "n_half", "best_prop", "rho_within", "rho_partial_mass"]
    print(stats[show].round(3).to_string())
    print("\nredundant pairs (|Spearman| >= 0.97):")
    print(diagnose.redundancy(table, 0.97).round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
