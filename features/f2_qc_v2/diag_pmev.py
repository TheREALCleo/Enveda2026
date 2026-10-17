"""Why are F4's interface-agreement features (`pm_ev_`) weak on natural products? Design-set diagnosis.

    python -I features/f2_qc_v2/diag_pmev.py --work data/run_20261015/experiments/main --out data/run_20261015/analysis/f2_qc_v2

Reads the run's feature chunks (class2 rows only) and the miss table. Uses np_dev (200 tuned-on natural products)
and the e180 stratum; the 45 clean natural products (stratum `np`) are deliberately left out.

For each pm_ev_ column and, for comparison, the strongest cf_ columns:
  vary_iso   share of pools in which the truth's value differs from at least one same-formula decoy
  auc_iso    mean over pools of P(truth > same-formula decoy), ties half (pools without a same-formula decoy skipped)
  miss_diff  among np_dev misses: share of (truth, top competitor) pairs in which the column differs
  miss_right share of those pairs ordered the right way (truth higher; for 'lower is better' columns, lower)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.analysis.common import Timer, Work, load_meta, parser  # noqa: E402

LOWER_BETTER = {"pm_ev_conflict_total", "pm_ev_conflict_max", "pm_ev_n_conflict", "pm_ev_miss_total",
                "pm_ev_loss_formula_conflict", "pm_ev_ion_formula_conflict", "pm_ev_water_chain_deficit",
                "pm_ev_sugar_mass_gap", "pm_ev_floor_deficit", "pm_ev_hexose_miss", "pm_ev_sugar_other_miss",
                "pm_ev_acetyl_miss", "cf_top_unexpl_b2", "cf_dep_cost_mean", "cf_sc_magma"}
CF = ["cf_exp_int_d1", "cf_sc_metfrag_d1", "cf_cut_cheap_recall", "cf_top_base", "cf_exp_idf", "cf_top_unexpl_b2"]


def pool_auc(v: np.ndarray, truth: np.ndarray, lower: bool) -> float:
    if lower:
        v = -v
    t = v[truth]
    d = v[~truth]
    ok = np.isfinite(d)
    if not np.isfinite(t).all() or ok.sum() == 0:
        return np.nan
    d = d[ok]
    return float(((t[0] > d).sum() + 0.5 * (t[0] == d).sum()) / len(d))


def main() -> int:
    ap = parser(__doc__)
    args = ap.parse_args()
    work, out, log = Path(args.work), Path(args.out), Timer()
    out.mkdir(parents=True, exist_ok=True)
    from experiments.features import feature_names, load_features
    names = [n for n in feature_names() if n.startswith("pm_ev_")] + CF
    meta = load_meta(work, Path(args.out).parent)
    log(f"loading {len(names)} columns")
    _, x, _ = load_features(Work(work), names)
    keep = meta.regime.eq("class2") & meta.stratum.isin(["np_dev", "e180"])
    rows = np.flatnonzero(keep.to_numpy())
    m = meta.iloc[rows].reset_index(drop=True)
    x = x[rows]
    log(f"{m.group_id.nunique()} groups, {len(m):,} rows")
    res = []
    groups = m.groupby("group_id", sort=False).indices
    strat = m.groupby("group_id", sort=False).stratum.first()
    for j, name in enumerate(names):
        lower = name in LOWER_BETTER
        for s in ("np_dev", "e180"):
            aucs, vary = [], []
            for g, idx in groups.items():
                if strat[g] != s:
                    continue
                sf = m.same_formula.to_numpy()[idx] | m.is_true.to_numpy()[idx]
                ii = idx[sf]
                tr = m.is_true.to_numpy()[ii]
                if tr.sum() != 1 or len(ii) < 2:
                    continue
                v = x[ii, j]
                vary.append(bool(np.nanmax(np.abs(v[~tr] - v[tr][0])) > 0) if np.isfinite(v).any() else False)
                aucs.append(pool_auc(v.astype(float), tr, lower))
            res.append({"feature": name, "stratum": s, "pools": len(aucs), "vary_iso": float(np.mean(vary)),
                        "auc_iso": float(np.nanmean(aucs))})
    t = pd.DataFrame(res).pivot(index="feature", columns="stratum", values=["vary_iso", "auc_iso"])
    t.columns = [f"{a}_{b}" for a, b in t.columns]
    # np_dev misses: truth against the top competitor
    miss = pd.read_csv(Path(args.out).parent / "np_misses.csv")
    miss = miss[(miss.stratum == "np_dev") & (miss.regime == "class2") & (miss.decoy_rank == 1)]
    pos = {(g, k): i for i, (g, k) in enumerate(zip(m.group_id, m.cand_key))}
    pairs = [(pos[(r.group_id, r.truth_key)], pos[(r.group_id, r.decoy_key)]) for r in miss.itertuples()
             if (r.group_id, r.truth_key) in pos and (r.group_id, r.decoy_key) in pos]
    pi = np.array(pairs)
    md, mr = {}, {}
    for j, name in enumerate(names):
        a, b = x[pi[:, 0], j].astype(float), x[pi[:, 1], j].astype(float)
        if name in LOWER_BETTER:
            a, b = -a, -b
        ok = np.isfinite(a) & np.isfinite(b)
        diff = ok & (a != b)
        md[name] = diff.mean()
        mr[name] = (a[diff] > b[diff]).mean() if diff.any() else np.nan
    t["miss_diff"] = pd.Series(md)
    t["miss_right"] = pd.Series(mr)
    t["n_miss_pairs"] = len(pi)
    t["lower_better"] = [n in LOWER_BETTER for n in t.index]
    t.to_csv(out / "diag_pmev.csv")
    pd.set_option("display.width", 200)
    print(t.round(3).to_string())
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
