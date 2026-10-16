"""Indicative add-one check for the molecule-level families with the row-order fix, small enough for the CPU.

    python -I experiments/analysis/addone_smoke.py --work <run>/experiments/main --out <dir> [--n-e180 1500] [--seed 11]

The 2026-10-15 add-one models stopped after one or two rounds (truth-first row order; ANALYSIS.md),
so the add-one leg of the decision rule could not be read from that run. This trains, on a subsample
(every natural-product molecule plus --n-e180 random Enveda-180 molecules, both regimes), with rows
shuffled inside groups, the harness's own cross-fitting (experiments.train.run_experiment) on the CPU:

    base             the 12 pm_mass_ and pm_iso_ features
    base + F1        + the 71 qa_ features
    base + F2        + the 68 qc_ features
    base + F1 + F2

one seed, five folds, default XGBoost settings. It is a smoke-scale indication: a smaller and
differently mixed training population than the full protocol, one seed, CPU. The laptop rerun
(LAPTOP.md, step 2) is the measurement.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.analysis.common import Timer, Work, load_meta, parser, write_json  # noqa: E402


def main() -> int:
    ap = parser(__doc__)
    ap.add_argument("--n-e180", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    work, out, log = Path(args.work), Path(args.out), Timer()
    from experiments import config as cfgmod, sets
    from experiments.analysis.contrib import boot, holm, p_two_sided
    from experiments.evaluate import per_group
    from experiments.features import load_features
    from experiments.train import make_data, run_experiment, shuffle_within_groups
    cfg = cfgmod.load(None)
    base = sets.features_of(list(cfg["ablate"]["base"]))
    f1, f2 = sets.features_of("family:f1_qa"), sets.features_of("family:f2_qc")
    names = base + f1 + f2
    meta = load_meta(work, out)
    mols = meta.drop_duplicates("molecule_id")[["molecule_id", "stratum", "fold"]]
    rng = np.random.default_rng(20261017)
    e180 = mols[mols.stratum.isin(["e180", "e180_xref"]) & (mols.fold >= 1)].molecule_id.to_numpy()
    keep = set(mols[mols.stratum.isin(["np", "np_dev"])].molecule_id) | set(rng.choice(e180, args.n_e180, replace=False))
    log(f"loading {len(names)} columns")
    m_all, x_all, _ = load_features(Work(work), names)
    rows = np.flatnonzero(m_all.molecule_id.isin(keep).to_numpy())
    m, x = m_all.iloc[rows].reset_index(drop=True), np.ascontiguousarray(x_all[rows])
    del x_all, m_all
    m, x = shuffle_within_groups(m, x, int(cfg["seed"]))
    data = make_data(m, x, names, "smoke-subsample")
    data.row_order = "shuffled"
    log(f"subsample: {m.molecule_id.nunique()} molecules, {len(data.groups)} groups, {len(m):,} rows")
    exps = {"base": base, "base+F1": base + f1, "base+F2": base + f2, "base+F1+F2": base + f1 + f2}
    models = out / "addone_smoke_models"
    pgs, info = {}, {}
    for name, feats in exps.items():
        t0 = time.time()
        inf = run_experiment(data, cfg, f"smoke-{name}", feats, "xgb", [args.seed], models, device="cpu", threads=4,
                             fresh=True, label=f"smoke {name}")
        info[name] = {"seconds": round(time.time() - t0, 1),
                      "best_iter": [f["best_iter"] for f in inf["fits"].values()]}
        pred = pd.read_parquet(models / f"smoke-{name}" / "pred.parquet")
        pgs[name] = per_group(m, pred, 25)
        log(f"{name}: {info[name]}")
    rows_out = []
    for name in ("base+F1", "base+F2", "base+F1+F2"):
        j = pgs[name].merge(pgs["base"], on="group_id", suffixes=("", "__b"))
        for regime in ("class2", "class1_strict"):
            for panel, mask in (("np", j.stratum.eq("np")), ("np_dev", j.stratum.eq("np_dev")),
                                ("e180 subsample", j.stratum.isin(["e180", "e180_xref"]))):
                part = j[mask & j.regime.eq(regime)]
                if len(part) < 2:
                    continue
                d = (part.rr - part["rr__b"]).to_numpy()
                means = boot(d, 10000, rng)
                rows_out.append({"comparison": f"{name} minus base", "regime": regime, "panel": panel, "n": len(part),
                                 "mrr_with": part.rr.mean(), "mrr_base": part["rr__b"].mean(), "delta": d.mean(),
                                 "ci_lo": np.quantile(means, 0.025), "ci_hi": np.quantile(means, 0.975), "p": p_two_sided(means)})
    t = pd.DataFrame(rows_out)
    t["p_holm"] = np.nan
    for _, idx in t.groupby(["regime", "panel"]).groups.items():
        t.loc[idx, "p_holm"] = holm(t.loc[idx, "p"].to_numpy())
    t.to_csv(out / "addone_smoke.csv", index=False)
    write_json(out / "addone_smoke.json", {"fits": info, "n_e180": args.n_e180, "seed": args.seed,
                                           "molecules": int(m.molecule_id.nunique()), "rows": int(len(m))})
    pd.set_option("display.width", 220)
    print(t.round(4).to_string(index=False))
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
