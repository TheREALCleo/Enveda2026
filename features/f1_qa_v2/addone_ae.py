"""Indicative CPU add-one for the f1_qa_v2 (`ae_`) features, adapted from experiments/analysis/addone_smoke.py.

    # 1. the subsample (same rule and seed as addone_smoke.py): every np and np_dev molecule + --n-e180
    python -I features/f1_qa_v2/addone_ae.py --work <run> --out <dir> --list-molecules <dir>/addone_mols.txt
    # 2. ae_ features for those molecules' pools
    python -I features/f1_qa_v2/proto_eval.py --work <run> --tables <t> --out <dir> --molecule-list <dir>/addone_mols.txt --tag addone
    # 3. the fits
    python -I features/f1_qa_v2/addone_ae.py --work <run> --out <dir> --ae <dir>/proto_addone.parquet

Arms (harness cross-fitting, experiments.train.run_experiment; rows shuffled inside groups; one seed; five
folds; default XGBoost settings; CPU, --threads). --arms addone (default):
    base           the 12 pm_mass_ and pm_iso_ features
    base+F1        + the 71 qa_ features (old F1)
    base+AE        + the ae_ features
    base+F1+AE     both
--arms context (the remove-one question at smoke scale: does AE add next to every other family?):
    full-F1        the 426 ranker features without the 71 qa_ features
    full-F1+AE     the same plus the ae_ features
    full           all 426 (reference for the old F1's remove-one)
Per-molecule reciprocal rank at 25 (experiments.evaluate.per_group), paired bootstrap over molecules
(10,000 resamples), Holm within (regime, panel). Indicative only: smaller and differently mixed training
population than the laptop protocol, one seed, CPU.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.analysis.common import Timer, load_meta, parser, write_json  # noqa: E402


def subsample(meta: pd.DataFrame, n_e180: int) -> set:
    mols = meta.drop_duplicates("molecule_id")[["molecule_id", "stratum", "fold"]]
    rng = np.random.default_rng(20261017)
    e180 = mols[mols.stratum.isin(["e180", "e180_xref"]) & (mols.fold >= 1)].molecule_id.to_numpy()
    return set(mols[mols.stratum.isin(["np", "np_dev"])].molecule_id) | set(rng.choice(e180, n_e180, replace=False))


def load_subset(work: Path, names, keep: set):
    """(meta, float32 matrix) for the rows of the kept molecules only, in chunk order (as load_features)."""
    import pyarrow.parquet as pq
    from experiments.features import META
    metas, xs = [], []
    for f in sorted((work / "features" / "chunks").glob("part-*.parquet")):
        mid = pq.read_table(f, columns=["molecule_id"]).column(0).to_numpy(zero_copy_only=False)
        rows = np.flatnonzero(pd.Series(mid).isin(keep).to_numpy())
        if rows.size == 0:
            continue
        tbl = pq.read_table(f, columns=META + list(names)).take(rows)
        metas.append(tbl.select(META).to_pandas())
        xs.append(np.column_stack([tbl.column(n).to_numpy(zero_copy_only=False).astype(np.float32) for n in names]))
    return pd.concat(metas, ignore_index=True), np.ascontiguousarray(np.concatenate(xs))


def main() -> int:
    ap = parser(__doc__)
    ap.add_argument("--n-e180", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--list-molecules", default=None, help="write the subsample's molecule ids and stop")
    ap.add_argument("--ae", default=None, help="parquet of ae_ features keyed by molecule_id, cand_key")
    ap.add_argument("--meta-cache", default=None, help="meta.parquet of the run (default <out>/meta.parquet)")
    ap.add_argument("--arms", choices=("addone", "context"), default="addone")
    ap.add_argument("--e180-keep", type=int, default=None,
                    help="keep only this many of the subsample's E180 molecules (seeded), to save time")
    args = ap.parse_args()
    work, out, log = Path(args.work), Path(args.out), Timer()
    meta_dir = Path(args.meta_cache).parent if args.meta_cache else out
    meta = load_meta(work, meta_dir)
    keep = subsample(meta, args.n_e180)
    if args.e180_keep is not None:
        st = meta.drop_duplicates("molecule_id").set_index("molecule_id").stratum
        e = sorted(m for m in keep if st[m] in ("e180", "e180_xref"))
        sub = set(np.random.default_rng(7).permutation(e)[:args.e180_keep].tolist())
        keep = {m for m in keep if st[m] in ("np", "np_dev")} | sub
    if args.list_molecules:
        Path(args.list_molecules).write_text("\n".join(sorted(keep)), encoding="utf-8")
        log(f"wrote {len(keep)} molecule ids")
        return 0
    from experiments import config as cfgmod, sets
    from experiments.analysis.contrib import boot, holm, p_two_sided
    from experiments.evaluate import per_group
    from experiments.features import feature_names
    from experiments.train import make_data, run_experiment, shuffle_within_groups
    cfg = cfgmod.load(None)
    base = sets.features_of(list(cfg["ablate"]["base"]))
    f1 = sets.features_of("family:f1_qa")
    full = feature_names()
    names = base + f1 if args.arms == "addone" else full
    log(f"loading {len(names)} columns for {len(keep)} molecules")
    m, x = load_subset(work, names, keep)
    ae = pd.read_parquet(args.ae)
    ae_cols = [c for c in ae.columns if c.startswith("ae_") and not c.startswith("ae_x_")]
    j = m[["molecule_id", "cand_key"]].merge(ae[["molecule_id", "cand_key"] + ae_cols], on=["molecule_id", "cand_key"],
                                              how="left", validate="many_to_one")
    missing = j[ae_cols[0]].isna() & ~j.molecule_id.isin(set(ae.molecule_id))
    if missing.any():
        raise SystemExit(f"{int(missing.sum())} rows have no ae_ features: rerun proto_eval with the molecule list")
    x = np.concatenate([x, j[ae_cols].to_numpy(np.float32)], axis=1)
    names = names + ae_cols
    m, x = shuffle_within_groups(m, x, int(cfg["seed"]))
    data = make_data(m, x, names, "ae-smoke-subsample")
    data.row_order = "shuffled"
    log(f"subsample: {m.molecule_id.nunique()} molecules, {len(data.groups)} groups, {len(m):,} rows; ae_ columns {ae_cols}")
    if args.arms == "addone":
        exps = {"base": base, "base+F1": base + f1, "base+AE": base + ae_cols, "base+F1+AE": base + f1 + ae_cols}
        pairs = (("base+F1", "base"), ("base+AE", "base"), ("base+F1+AE", "base"), ("base+AE", "base+F1"),
                 ("base+F1+AE", "base+F1"))
    else:
        no_f1 = [n for n in full if n not in set(f1)]
        exps = {"full-F1": no_f1, "full-F1+AE": no_f1 + ae_cols, "full": full}
        pairs = (("full-F1+AE", "full-F1"), ("full", "full-F1"), ("full-F1+AE", "full"))
    models = out / f"{args.arms}_ae_models"
    pgs, info = {}, {}
    for name, feats in exps.items():
        t0 = time.time()
        inf = run_experiment(data, cfg, f"ae-{name}", feats, "xgb", [args.seed], models, device="cpu",
                             threads=args.threads, fresh=True, label=f"ae {name}")
        info[name] = {"seconds": round(time.time() - t0, 1), "best_iter": [f["best_iter"] for f in inf["fits"].values()]}
        pred = pd.read_parquet(models / f"ae-{name}" / "pred.parquet")
        pgs[name] = per_group(m, pred, 25)
        log(f"{name}: {info[name]}")
    rng = np.random.default_rng(20261017)
    rows_out = []
    for name, ref in pairs:
        jj = pgs[name].merge(pgs[ref], on="group_id", suffixes=("", "__b"))
        for regime in ("class2", "class1_strict"):
            for panel, mask in (("np", jj.stratum.eq("np")), ("np_dev", jj.stratum.eq("np_dev")),
                                ("e180 subsample", jj.stratum.isin(["e180", "e180_xref"]))):
                part = jj[mask & jj.regime.eq(regime)]
                if len(part) < 2:
                    continue
                d = (part.rr - part["rr__b"]).to_numpy()
                means = boot(d, 10000, rng)
                rows_out.append({"comparison": f"{name} minus {ref}", "regime": regime, "panel": panel, "n": len(part),
                                 "mrr_with": part.rr.mean(), "mrr_ref": part["rr__b"].mean(), "delta": d.mean(),
                                 "sd": d.std(ddof=1), "ci_lo": np.quantile(means, 0.025),
                                 "ci_hi": np.quantile(means, 0.975), "p": p_two_sided(means)})
    t = pd.DataFrame(rows_out)
    t["p_holm"] = np.nan
    for _, idx in t.groupby(["regime", "panel"]).groups.items():
        t.loc[idx, "p_holm"] = holm(t.loc[idx, "p"].to_numpy())
    t.to_csv(out / f"{args.arms}_ae.csv", index=False)
    write_json(out / f"{args.arms}_ae.json", {"fits": info, "n_e180": args.n_e180, "seed": args.seed, "ae_columns": ae_cols,
                                        "molecules": int(m.molecule_id.nunique()), "rows": int(len(m))})
    pd.set_option("display.width", 240)
    print(t.round(4).to_string(index=False))
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
