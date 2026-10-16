"""Part 1(d): why a feature family is weak, feature by feature, from the stored table alone.

    python -I experiments/analysis/diagnose.py --work <run>/experiments/main --out <dir>

Per ranker feature, on the class2 rows of every molecule (1.37 M rows), read in blocks of columns:

    nan_rate, nan_rate_np, nan_rate_e180   share of missing values (natural-product pools: np + np_dev)
    const_in_pool                          share of pools where the feature takes one value (NaN aside)
    within_share                           within-pool sum of squares over total sum of squares: 0 for a
                                           molecule-level feature, which cannot order one pool by itself
    auc_np, auc_e180                       mean over pools of P(truth > decoy) + P(tie)/2; 0.5 = no signal.
                                           Pools where the feature is constant count as 0.5.
    shift_smd                              standardised mean difference, natural products minus E180:
                                           molecule-level features per molecule, other features on
                                           the truth rows (what a true structure looks like)
    shift_ks                               Kolmogorov-Smirnov statistic of the same two samples

Plus, per molecule-level family, how well it tells natural-product molecules from Enveda-180 ones
(cross-validated AUC of a small gradient-boosted classifier): a family that mostly identifies the
source library has little left to say about which candidate is right.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.analysis.common import FAMILIES, Timer, family_of, load_columns, load_meta, parser, write_json  # noqa: E402

NP = ("np", "np_dev")
E180 = ("e180", "e180_xref", "e180_dev")


def block_stats(x: np.ndarray, codes: np.ndarray, n_groups: int, is_true: np.ndarray, grp_np: np.ndarray,
                grp_e180: np.ndarray, row_np: np.ndarray, row_e180: np.ndarray, level: str, first_row: np.ndarray) -> dict:
    from scipy.stats import ks_2samp
    ok = np.isfinite(x)
    v = np.where(ok, x, 0.0).astype(np.float64)
    cnt = np.bincount(codes, ok, n_groups)
    s1 = np.bincount(codes, v, n_groups)
    mean_g = np.divide(s1, cnt, out=np.zeros(n_groups), where=cnt > 0)
    grand = v[ok].mean() if ok.any() else 0.0
    ss_tot = float(((v - grand) ** 2)[ok].sum())
    ss_w = float(((v - mean_g[codes]) ** 2)[ok].sum())
    vmax = np.full(n_groups, -np.inf)
    vmin = np.full(n_groups, np.inf)
    np.maximum.at(vmax, codes[ok], v[ok])
    np.minimum.at(vmin, codes[ok], v[ok])
    const = (vmax <= vmin) | (cnt <= 1)
    t_val = np.full(n_groups, np.nan)
    t_val[codes[is_true]] = np.where(ok[is_true], v[is_true], np.nan)
    tv = t_val[codes]
    dec = ~is_true & ok & np.isfinite(tv)
    below = np.bincount(codes, dec & (v < tv), n_groups)
    ties = np.bincount(codes, dec & (v == tv), n_groups)
    nd = np.bincount(codes, dec, n_groups)
    auc = np.where(nd > 0, (below + 0.5 * ties) / np.maximum(nd, 1), np.nan)
    auc = np.where(const, 0.5, auc)
    if level == "molecule":
        a, b = x[first_row & row_np], x[first_row & row_e180]
    else:
        a, b = x[is_true & row_np], x[is_true & row_e180]
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if a.size > 2 and b.size > 2:
        sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        smd = float((a.mean() - b.mean()) / sd) if sd > 0 else 0.0
        ks = float(ks_2samp(a, b).statistic)
    else:
        smd = ks = np.nan
    return {"nan_rate": float(1 - ok.mean()), "nan_rate_np": float(1 - ok[row_np].mean()), "nan_rate_e180": float(1 - ok[row_e180].mean()),
            "const_in_pool": float(const.mean()), "within_share": ss_w / ss_tot if ss_tot > 0 else 0.0,
            "auc_np": float(np.nanmean(auc[grp_np])), "auc_e180": float(np.nanmean(auc[grp_e180])),
            "shift_smd": smd, "shift_ks": ks}


def domain_auc(work: Path, meta: pd.DataFrame, names: list, log) -> float:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.metrics import roc_auc_score
    first = meta.regime.eq("class2") & ~meta.molecule_id.duplicated()
    idx = np.flatnonzero(first.to_numpy())
    x = load_columns(work, names)[idx]
    y = meta.stratum.iloc[idx].isin(NP).to_numpy()
    p = cross_val_predict(HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=0), x, y,
                          cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))


def main() -> int:
    args = parser(__doc__).parse_args()
    work, out, log = Path(args.work), Path(args.out), Timer()
    from experiments.sets import ledger
    led = ledger().set_index("name")
    meta = load_meta(work, out)
    keep = (meta.regime == "class2").to_numpy()
    rows = np.flatnonzero(keep)
    m = meta.iloc[rows].reset_index(drop=True)
    codes, uniq = pd.factorize(m.group_id)
    n_groups = len(uniq)
    first_row = np.r_[True, codes[1:] != codes[:-1]]
    gstrat = m.stratum.to_numpy()[first_row]
    grp_np, grp_e180 = np.isin(gstrat, NP), np.isin(gstrat, E180)
    row_np, row_e180 = m.stratum.isin(NP).to_numpy(), m.stratum.isin(E180).to_numpy()
    is_true = m.is_true.to_numpy()
    names = list(led.index)
    from experiments.features import feature_names
    names = feature_names()
    stats = []
    for b in range(0, len(names), 40):
        block = names[b:b + 40]
        x = load_columns(work, block)[rows]
        for j, n in enumerate(block):
            s = block_stats(x[:, j], codes, n_groups, is_true, grp_np, grp_e180, row_np, row_e180,
                            str(led.loc[n, "level"]), first_row)
            stats.append({"feature": n, "family": family_of(n), "group": led.loc[n, "group"], "level": led.loc[n, "level"], **s})
        log(f"features {b + len(block)}/{len(names)}")
        del x
    t = pd.DataFrame(stats)
    t["signal_np"] = (t.auc_np - 0.5).abs()
    t["signal_e180"] = (t.auc_e180 - 0.5).abs()
    t.to_csv(out / "diagnose_features.csv", index=False)
    fam = t.groupby("family").agg(n=("feature", "size"), nan_rate_median=("nan_rate", "median"),
                                  nan_rate_np_median=("nan_rate_np", "median"), const_in_pool_median=("const_in_pool", "median"),
                                  within_share_median=("within_share", "median"), within_share_max=("within_share", "max"),
                                  signal_np_median=("signal_np", "median"), signal_np_max=("signal_np", "max"),
                                  signal_e180_median=("signal_e180", "median"), signal_e180_max=("signal_e180", "max"),
                                  abs_shift_smd_median=("shift_smd", lambda s: s.abs().median()),
                                  shift_ks_median=("shift_ks", "median"))
    fam = fam.reindex(FAMILIES)
    log("source-library classifier on the molecule-level families")
    dom = {}
    for f in ("f1_qa", "f2_qc"):
        dom[f] = domain_auc(work, meta, t[t.family == f].feature.tolist(), log)
    fam["np_vs_e180_auc_from_family"] = pd.Series(dom)
    fam.to_csv(out / "diagnose_families.csv")
    by_group = t.groupby(["family", "group"]).agg(n=("feature", "size"), nan_rate=("nan_rate", "median"),
                                                 within_share=("within_share", "median"), signal_np=("signal_np", "median"),
                                                 signal_e180=("signal_e180", "median"), abs_smd=("shift_smd", lambda s: s.abs().median()))
    by_group.to_csv(out / "diagnose_groups.csv")
    write_json(out / "diagnose.json", {"np_vs_e180_auc": dom})
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 200)
    print(fam.round(4).to_string())
    print(by_group.round(4).to_string())
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
