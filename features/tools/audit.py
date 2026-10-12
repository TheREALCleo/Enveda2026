"""Cross-family audit of the ranker features on the local sample.

    python -m features.tools.build_features --regime class2
    python -m features.tools.build_features --regime class1_strict
    python -m features.tools.audit
    python -m features.tools.audit --tag ppm8          # audit a run made at another tolerance
    python -m features.tools.audit --compare ppm8      # family by family against the default run

Reads data/fe_sample/features_<regime>[_<tag>].parquet and reports, per regime:
dead or constant ranker features, pairs of features from different families
whose absolute Spearman correlation reaches 0.97 on the pair grid, and the
within-molecule AUC of every pair-level feature. Writes audit_<regime>.csv
next to the inputs and, after a default run of both regimes, features/AUDIT.csv
(one row per ranker feature: ledger fields, coverage, and the AUCs of both
regimes). Sample diagnostics only; not MRR@25.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from features.common import sample
from features.common.paths import SAMPLE_DIR
from features.tools import diagnose

PAIR_PREFIXES = ("cf_", "pm_", "pl_")
THRESHOLD = 0.97


def family(name: str) -> str:
    return name.split("_", 1)[0]


def _name(kind: str, regime: str, tag: str = "", ext: str = "parquet"):
    return SAMPLE_DIR / f"{kind}_{regime}{'_' + tag if tag else ''}.{ext}"


def compare(regime: str, tag: str, noise: float = 0.005) -> pd.DataFrame:
    """Family by family: the run tagged `tag` against the default run of the same regime.

    Per feature present in both: share of rows whose value differs, Spearman between the two runs,
    and for pair-level features the within-molecule AUCs of both. A pair feature counts as worse
    (better) when its strength |auc_isomer - 0.5| falls (rises) by more than `noise`; where the
    isomer AUC is 0.5 by construction (formula-level features) the same test is made on auc_all.
    The two runs share molecules, candidates and decoys, so the differences are paired: 0.005 is
    far above their run-to-run noise (which is zero: the pipeline is deterministic).
    """
    a = pd.read_parquet(_name("features", regime)).set_index(["molecule_id", "cand_key"])
    b = pd.read_parquet(_name("features", regime, tag)).set_index(["molecule_id", "cand_key"]).reindex(a.index)
    cols = [c for c in a.columns if c in b.columns and b[c].notna().any()]
    cands = sample.load_candidates()
    pair_cols = [c for c in cols if c.startswith(PAIR_PREFIXES)]
    ra, rb = diagnose.pair_report(a[pair_cols], cands), diagnose.pair_report(b[pair_cols], cands)
    rows = []
    for c in cols:
        x, y = a[c].to_numpy(dtype="float64"), b[c].to_numpy(dtype="float64")
        both = np.isfinite(x) & np.isfinite(y)
        changed = (np.isfinite(x) != np.isfinite(y)) | (both & (np.abs(x - y) > 1e-6))
        rho = pd.Series(x[both]).corr(pd.Series(y[both]), method="spearman") if both.sum() > 2 else np.nan
        row = dict(feature=c, family=family(c), frac_changed=float(changed.mean()), spearman=rho,
                   coverage_default=float(np.isfinite(x).mean()), coverage_tag=float(np.isfinite(y).mean()))
        if c in ra.index:
            row.update(auc_isomer_default=ra.at[c, "auc_isomer"], auc_isomer_tag=rb.at[c, "auc_isomer"],
                       auc_all_default=ra.at[c, "auc_all"], auc_all_tag=rb.at[c, "auc_all"])
            flat = not (abs(ra.at[c, "auc_isomer"] - 0.5) > 0.002 or abs(rb.at[c, "auc_isomer"] - 0.5) > 0.002)
            col = "auc_all" if flat else "auc_isomer"
            row["delta_strength"] = abs(rb.at[c, col] - 0.5) - abs(ra.at[c, col] - 0.5)
        rows.append(row)
    t = pd.DataFrame(rows).set_index("feature")
    t.to_csv(_name("audit_compare", regime, tag, "csv"))
    print(f"\n== {regime}: default against '{tag}', {len(cols)} features in both runs")
    for fam, g in t.groupby("family"):
        line = (f"  {fam}: {len(g)} features, {int((g.frac_changed > 0).sum())} change at all, "
                f"median share of rows changed {g.frac_changed.median():.4f}, lowest Spearman {g.spearman.min():.4f}")
        if "delta_strength" in g and g.delta_strength.notna().any():
            d = g.delta_strength.dropna()
            line += (f"; strength: mean change {d.mean():+.4f}, worse by more than {noise}: {int((d < -noise).sum())}, "
                     f"better: {int((d > noise).sum())}, largest loss {d.min():+.4f} ({d.idxmin()}), "
                     f"largest gain {d.max():+.4f} ({d.idxmax()})")
        print(line)
    return t


def audit(regime: str, tag: str = "") -> pd.DataFrame:
    path = _name("features", regime, tag)
    table = pd.read_parquet(path).set_index(["molecule_id", "cand_key"])
    cands = sample.load_candidates()
    stats = diagnose.basic_stats(table)
    print(f"\n== {regime}: {table.shape[1]} ranker features x {table.shape[0]:,} pairs")
    by_family = pd.Series([family(c) for c in table.columns]).value_counts().sort_index()
    print("  per family:", by_family.to_dict())

    dead = stats[(stats.coverage == 0) | (stats.n_unique <= 1)]
    print(f"  all-missing or constant: {len(dead)}", list(dead.index)[:30])
    thin = stats[(stats.coverage > 0) & (stats.coverage < 0.05)]
    print(f"  coverage under 5%: {len(thin)}", list(thin.index)[:30])
    print(f"  infinities: {int(stats.n_inf.sum())}")

    red = diagnose.redundancy(table, THRESHOLD, min_overlap=200)
    cross = red[[family(a) != family(b) for a, b in zip(red.a, red.b)]]
    within = red[[family(a) == family(b) for a, b in zip(red.a, red.b)]]
    print(f"  pairs at |Spearman| >= {THRESHOLD}: {len(cross)} across families, {len(within)} within a family")
    for r in cross.itertuples():
        print(f"    {r.abs_spearman:.3f}  {r.a}  <->  {r.b}")
    for r in within.itertuples():
        print(f"    (same family) {r.abs_spearman:.3f}  {r.a}  <->  {r.b}")

    pair_cols = [c for c in table.columns if c.startswith(PAIR_PREFIXES)]
    rep = diagnose.pair_report(table[pair_cols], cands)
    rep["strength_isomer"] = (rep.auc_isomer - 0.5).abs()
    out = stats.join(rep, how="left")
    out.to_csv(_name("audit", regime, tag, "csv"))
    top = rep.dropna(subset=["auc_isomer"]).sort_values("strength_isomer", ascending=False).head(15)
    print("  strongest pair features against same-formula decoys:")
    for r in top.itertuples():
        print(f"    {r.Index:32s} auc_isomer {r.auc_isomer:.3f}  auc_all {r.auc_all:.3f}  n {r.n_isomer_molecules}")
    silent = rep[(rep.strength_isomer < 0.01) & ((rep.auc_all - 0.5).abs() < 0.01)]
    print(f"  pair features within 0.01 of 0.5 on both AUCs: {len(silent)}", list(silent.index)[:40])
    return out


def write_repo_audit() -> pd.DataFrame:
    """features/AUDIT.csv from the two default audits and the ledger (aggregate numbers only)."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    c2 = pd.read_csv(_name("audit", "class2", ext="csv"), index_col=0)
    c1 = pd.read_csv(_name("audit", "class1_strict", ext="csv"), index_col=0).reindex(c2.index)
    ledger = pd.read_csv(root / "LEDGER.csv").set_index("name").reindex(c2.index)
    out = pd.DataFrame({
        "family": ledger.family, "group": ledger.group, "level": ledger.level, "cost": ledger.cost,
        "needs_library": ledger.needs_library, "prior": ledger.prior,
        "coverage": c2.coverage, "n_unique": c2.n_unique, "frac_zero": c2.frac_zero,
        "coverage_c1s": c1.coverage, "auc_all_c1s": c1.auc_all, "auc_isomer_c1s": c1.auc_isomer,
        "n_isomer_mol_c1s": c1.n_isomer_molecules,
        "coverage_c2": c2.coverage, "auc_all_c2": c2.auc_all, "auc_isomer_c2": c2.auc_isomer,
        "n_isomer_mol_c2": c2.n_isomer_molecules}, index=c2.index).round(4)
    out.index.name = "feature"
    out.to_csv(root / "AUDIT.csv")
    print(f"\nwrote features/AUDIT.csv: {len(out)} ranker features")
    return out


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", default="", help="audit features_<regime>_<tag>.parquet instead of the default run")
    ap.add_argument("--compare", default="", metavar="TAG", help="compare the run tagged TAG with the default run")
    args = ap.parse_args(argv)
    for regime in ("class1_strict", "class2"):
        tag = args.compare or args.tag
        if not _name("features", regime, tag).exists():
            if not tag:
                print(f"missing features_{regime}.parquet; run features.tools.build_features --regime {regime}")
            continue
        if args.compare:
            compare(regime, args.compare)
        else:
            audit(regime, args.tag)
    if not args.compare and not args.tag and all(_name("audit", r, ext="csv").exists() for r in ("class1_strict", "class2")):
        write_repo_audit()


if __name__ == "__main__":
    main()
