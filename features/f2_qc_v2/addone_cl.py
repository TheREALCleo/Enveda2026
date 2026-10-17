"""Indicative CPU check of the cl_ family with the harness's own cross-fitting (adapted from
experiments/analysis/addone_smoke.py; that file is not modified).

    python -I features/f2_qc_v2/addone_cl.py --work <run>/experiments/main --model <model dir> --out <dir>
        [--with-np] [--n-e180 800] [--seed 11] [--threads 2] [--arms addone,removeone[,joint]] [--tag design]

Subsample: the np_dev molecules, plus --n-e180 random Enveda-180 molecules of folds 1-5 (seed 20261017, as in
addone_smoke), plus the 45 clean natural products only with --with-np (every such run is a look at them: log it).
Both regimes. Rows are shuffled inside groups; one seed, five folds, the harness's default XGBoost settings, CPU.

cl_ values are computed here for every selected molecule that lacks them in <out>/cl_cache.parquet (label-free; the
model must not have seen any query truth, e.g. learn.py --folds proto). class1_strict rows get the class2 values,
which is exact for a model that saw none of the run's truths.

Arms (each is one harness experiment):
    addone     base (12 pm_mass_/pm_iso_), base + F2, base + CL
    removeone  full - F2, full - F2 + CL
    joint      full - F1 - F2, full - F1 - F2 + CL
Comparisons, per regime and panel, with a paired bootstrap over molecules (10,000 resamples) and Holm within
(regime, panel): base+CL - base, base+CL - (base+F2), (full-F2+CL) - (full-F2), (full-F1-F2+CL) - (full-F1-F2).
Writes <out>/addone_cl_<tag>.csv and .json. Memory: only the selected rows are read from the chunks.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CL = ["cl_llr", "cl_llr_obs", "cl_expl", "cl_top_absent", "cl_base_expl"]


def _cl_worker(args):
    from features.f2_qc_v2.compute import compute
    from features.f2_qc_v2.model import Model
    spectra, pairs, model_dir = args
    return compute(spectra, pairs, Model.load(Path(model_dir)), all_features=True).reset_index()


def cl_table(work: Path, out: Path, model_dir: str, ids: set, workers: int, log) -> pd.DataFrame:
    cache = out / "cl_cache.parquet"
    have = pd.read_parquet(cache) if cache.exists() else None
    done = set(have.molecule_id) if have is not None else set()
    todo = sorted(ids - done)
    if todo:
        pools = pd.read_parquet(work / "pools" / "pools.parquet", columns=["molecule_id", "cand_key", "smiles"])
        pools = pools[pools.molecule_id.isin(set(todo))]
        q = pd.read_parquet(work / "split" / "queries.parquet")
        q = q[q.molecule_id.isin(set(todo))]
        log(f"computing cl_ for {len(todo)} molecules, {len(pools):,} pairs")
        blocks = [set(todo[i::workers * 4]) for i in range(workers * 4)]
        tasks = [(q[q.molecule_id.isin(b)], pools[pools.molecule_id.isin(b)], model_dir) for b in blocks if b]
        parts = []
        if workers > 1:
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(workers) as ex:
                for i, f in enumerate(ex.map(_cl_worker, tasks)):
                    parts.append(f)
                    log(f"cl block {i + 1}/{len(tasks)}")
        else:
            parts = [_cl_worker(t) for t in tasks]
        new = pd.concat(parts, ignore_index=True)
        have = new if have is None else pd.concat([have, new], ignore_index=True)
        have.to_parquet(cache, index=False)
    return have[have.molecule_id.isin(ids)]


def load_rows(work: Path, names, keep_ids: set):
    """META + named columns of the chunk rows whose molecule is in keep_ids, in chunk order."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from experiments.features import META
    files = sorted((work / "features" / "chunks").glob("part-*.parquet"))
    metas, xs = [], []
    ids = pa.array(sorted(keep_ids))
    for f in files:
        t = pq.read_table(f, columns=META + list(names))
        t = t.filter(pc.is_in(t.column("molecule_id"), value_set=ids))
        if t.num_rows == 0:
            continue
        metas.append(t.select(META).to_pandas())
        xs.append(np.column_stack([t.column(n).to_numpy(zero_copy_only=False).astype(np.float32) for n in names]))
    return pd.concat(metas, ignore_index=True), np.concatenate(xs)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--with-np", action="store_true")
    ap.add_argument("--n-e180", type=int, default=800)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--arms", default="addone,removeone")
    ap.add_argument("--tag", default="design")
    args = ap.parse_args()
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:7.1f} s] {m}", flush=True)  # noqa: E731
    work, out = Path(args.work), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    from experiments import config as cfgmod, sets
    from experiments.analysis.common import write_json
    from experiments.analysis.contrib import boot, holm, p_two_sided
    from experiments.evaluate import per_group
    from experiments.train import make_data, run_experiment, shuffle_within_groups
    cfg = cfgmod.load(None)
    mols = pd.read_parquet(work / "split" / "molecules.parquet", columns=["molecule_id", "stratum", "fold"])
    rng = np.random.default_rng(20261017)
    e180 = np.sort(mols[mols.stratum.isin(["e180", "e180_xref"]) & (mols.fold >= 1)].molecule_id.to_numpy())
    keep = set(mols[mols.stratum.eq("np_dev")].molecule_id) | set(rng.choice(e180, args.n_e180, replace=False))
    if args.with_np:
        keep |= set(mols[mols.stratum.eq("np")].molecule_id)
    cl = cl_table(work, out, args.model, keep, args.threads, log)
    arms = args.arms.split(",")
    base = sets.features_of(list(cfg["ablate"]["base"]))
    f1, f2 = sets.features_of("family:f1_qa"), sets.features_of("family:f2_qc")
    from experiments.features import feature_names
    full = feature_names()
    names = list(dict.fromkeys(base + f2 + (full if ("removeone" in arms or "joint" in arms) else [])))
    log(f"loading {len(names)} columns for {len(keep)} molecules")
    m, x = load_rows(work, names, keep)
    key = pd.MultiIndex.from_arrays([m.molecule_id, m.cand_key])
    c = cl.set_index(["molecule_id", "cand_key"]).reindex(key)[CL].to_numpy(np.float32)
    if np.isnan(c).all(axis=1).mean() > 0.01:
        raise RuntimeError("more than 1 % of rows have no cl_ value: the cl table does not cover the pools")
    x = np.concatenate([x, c], axis=1)
    names = names + CL
    m, x = shuffle_within_groups(m, x, int(cfg["seed"]))
    data = make_data(m, x, names, "f2_qc_v2-" + args.tag)
    data.row_order = "shuffled"
    log(f"subsample: {m.molecule_id.nunique()} molecules, {len(data.groups)} groups, {len(m):,} rows")
    no_f2 = [f for f in full if f not in set(f2)]
    no_f12 = [f for f in no_f2 if f not in set(f1)]
    exps = {}
    if "addone" in arms:
        exps.update({"base": base, "base+F2": base + f2, "base+CL": base + CL})
    if "removeone" in arms:
        exps.update({"full-F2": no_f2, "full-F2+CL": no_f2 + CL})
    if "joint" in arms:
        exps.update({"full-F1-F2": no_f12, "full-F1-F2+CL": no_f12 + CL})
    models = out / f"addone_cl_models_{args.tag}"
    pgs, info = {}, {}
    for name, feats in exps.items():
        t1 = time.time()
        inf = run_experiment(data, cfg, f"cl-{name}", feats, "xgb", [args.seed], models, device="cpu",
                             threads=args.threads, fresh=True, label=f"cl {name}")
        info[name] = {"seconds": round(time.time() - t1, 1), "n_features": len(feats),
                      "best_iter": [f["best_iter"] for f in inf["fits"].values()]}
        pgs[name] = per_group(m, pd.read_parquet(models / f"cl-{name}" / "pred.parquet"), 25)
        log(f"{name}: {info[name]}")
    comps = [("base+CL", "base"), ("base+CL", "base+F2"), ("base+F2", "base"), ("full-F2+CL", "full-F2"),
             ("full-F1-F2+CL", "full-F1-F2")]
    rows = []
    brng = np.random.default_rng(20261017)
    for a, b in comps:
        if a not in pgs or b not in pgs:
            continue
        j = pgs[a].merge(pgs[b], on="group_id", suffixes=("", "__b"))
        for regime in ("class2", "class1_strict"):
            for panel, mask in (("np", j.stratum.eq("np")), ("np_dev", j.stratum.eq("np_dev")),
                                ("e180 subsample", j.stratum.isin(["e180", "e180_xref"]))):
                part = j[mask & j.regime.eq(regime)]
                if len(part) < 2:
                    continue
                d = (part.rr - part["rr__b"]).to_numpy()
                means = boot(d, 10000, brng)
                rows.append({"comparison": f"{a} minus {b}", "regime": regime, "panel": panel, "n": len(part),
                             "mrr_a": part.rr.mean(), "mrr_b": part["rr__b"].mean(), "delta": d.mean(),
                             "ci_lo": np.quantile(means, 0.025), "ci_hi": np.quantile(means, 0.975),
                             "p": p_two_sided(means), "sd": d.std(ddof=1)})
    t = pd.DataFrame(rows)
    t["p_holm"] = np.nan
    for _, idx in t.groupby(["regime", "panel"]).groups.items():
        t.loc[idx, "p_holm"] = holm(t.loc[idx, "p"].to_numpy())
    t.to_csv(out / f"addone_cl_{args.tag}.csv", index=False)
    write_json(out / f"addone_cl_{args.tag}.json", {"fits": info, "n_e180": args.n_e180, "seed": args.seed,
                                                    "with_np": args.with_np, "molecules": int(m.molecule_id.nunique()),
                                                    "rows": int(len(m)), "seconds": round(time.time() - t0, 1)})
    pd.set_option("display.width", 220)
    print(t.round(4).to_string(index=False))
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
