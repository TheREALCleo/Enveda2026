"""Prototype: compute the cl_ features for the class2 pools of chosen strata and measure within-pool signal.

    python -I features/f2_qc_v2/proto_eval.py --work <run>/experiments/main --model <model dir> --out <dir>
        --strata np_dev,e180 [--n-e180 300] [--workers 2] [--tag design]

The pools are those of the run (pools/pools.parquet); class1_strict groups have the same candidates and, with a model
that saw none of the run's query truths, the same cl_ values, so each molecule is computed once.

Writes <out>/cl_<tag>.parquet (molecule_id, cand_key, is_true, same_formula, stratum and every cl_ column) and
<out>/cl_<tag>_summary.csv:
  auc_iso      mean over pools of P(truth > same-formula decoy), ties half
  auc_all      same against every decoy
  top1_iso     share of pools in which the truth is strictly above every same-formula decoy
  miss_right   on the full model's misses in these strata (np_misses.csv, class2): share of (truth, top competitor)
               pairs that the column orders correctly (ties excluded), and miss_n the number of pairs
and, for comparison, the same for the strongest F3-cf columns read from the run's feature chunks.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

LOWER_BETTER = {"cl_top_absent", "cf_top_unexpl_b2"}
CF = ["cf_exp_int_d1", "cf_sc_metfrag_d1", "cf_cut_cheap_recall", "cf_exp_idf", "pm_ev_agree_share",
      "pl_te_morgan_frag_llr", "pl_ana_prop_max"]


def _work(args):
    from features.f2_qc_v2.compute import compute
    from features.f2_qc_v2.model import Model
    spectra, pairs, model_dir, instr = args
    model = Model.load(Path(model_dir))
    tim = {}
    t0 = time.time()
    f = compute(spectra, pairs, model, all_features=True, timings=tim, instr_override=instr)
    tim["total"] = time.time() - t0
    return f, tim


def pool_metrics(df: pd.DataFrame, cols, lower=LOWER_BETTER) -> pd.DataFrame:
    rows = []
    for c in cols:
        a_iso, a_all, top = [], [], []
        for _, g in df.groupby("molecule_id", sort=False):
            v = g[c].to_numpy(float)
            if c in lower:
                v = -v
            t = g.is_true.to_numpy(bool)
            if t.sum() != 1 or not np.isfinite(v[t]).all():
                continue
            tv = v[t][0]
            for mask, acc in ((~t & g.same_formula.to_numpy(bool), a_iso), (~t, a_all)):
                d = v[mask]
                d = d[np.isfinite(d)]
                if len(d):
                    acc.append(((tv > d).sum() + 0.5 * (tv == d).sum()) / len(d))
            d = v[~t & g.same_formula.to_numpy(bool)]
            d = d[np.isfinite(d)]
            if len(d):
                top.append(float((tv > d).all()))
        rows.append({"feature": c, "pools": len(a_iso), "auc_iso": np.mean(a_iso) if a_iso else np.nan,
                     "auc_all": np.mean(a_all) if a_all else np.nan, "top1_iso": np.mean(top) if top else np.nan})
    return pd.DataFrame(rows)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--strata", default="np_dev,e180")
    ap.add_argument("--n-e180", type=int, default=300)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--tag", default="design")
    ap.add_argument("--seed", type=int, default=20261017)
    ap.add_argument("--instr", type=int, default=None, help="instrument class assumed for the queries (default: read)")
    ap.add_argument("--no-compare", action="store_true", help="skip the comparison columns from the run's chunks")
    args = ap.parse_args()
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:7.1f} s] {m}", flush=True)  # noqa: E731
    work, out = Path(args.work), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mols = pd.read_parquet(work / "split" / "molecules.parquet", columns=["molecule_id", "stratum", "fold"])
    strata = args.strata.split(",")
    rng = np.random.default_rng(args.seed)
    chosen = []
    for s in strata:
        ids = mols[mols.stratum == s].molecule_id.to_numpy()
        if s in ("e180", "e180_xref") and len(ids) > args.n_e180:
            ids = rng.choice(np.sort(ids), args.n_e180, replace=False)
        chosen.extend(ids)
    chosen = set(chosen)
    pools = pd.read_parquet(work / "pools" / "pools.parquet",
                            columns=["molecule_id", "cand_key", "smiles", "is_true", "same_formula"])
    pools = pools[pools.molecule_id.isin(chosen)].reset_index(drop=True)
    q = pd.read_parquet(work / "split" / "queries.parquet")
    q = q[q.molecule_id.isin(chosen)].reset_index(drop=True)
    log(f"{len(chosen)} molecules, {len(pools):,} pairs, {len(q):,} spectra")
    ids = sorted(chosen)
    blocks = [set(ids[i::args.workers * 4]) for i in range(args.workers * 4)]
    tasks = [(q[q.molecule_id.isin(b)], pools[pools.molecule_id.isin(b)][["molecule_id", "cand_key", "smiles"]],
              args.model, args.instr) for b in blocks]
    feats, tims = [], []
    if args.workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(args.workers) as ex:
            for f, tim in ex.map(_work, tasks):
                feats.append(f)
                tims.append(tim)
                log(f"block done: {len(f):,} pairs, {tim}")
    else:
        for t in tasks:
            f, tim = _work(t)
            feats.append(f)
            tims.append(tim)
            log(f"block done: {len(f):,} pairs, {tim}")
    f = pd.concat(feats).reset_index()
    df = pools.drop(columns=["smiles"]).merge(f, on=["molecule_id", "cand_key"], how="left")
    df = df.merge(mols[["molecule_id", "stratum"]], on="molecule_id")
    tot = {k: sum(t[k] for t in tims) for k in tims[0]}
    log(f"CPU seconds: {tot}; {1e3 * tot['total'] / len(pools):.2f} ms per pair")
    cf_cols = [] if args.no_compare else CF
    if cf_cols:   # comparison columns from the run's chunks (class2 rows)
        from experiments.analysis.common import Work
        from experiments.features import load_features
        meta, x, _ = load_features(Work(work), CF)
        keep = (meta.regime == "class2") & meta.molecule_id.isin(chosen)
        cmp_ = meta.loc[keep, ["molecule_id", "cand_key"]].copy()
        for j, c in enumerate(CF):
            cmp_[c] = x[keep.to_numpy(), j]
        del x
        df = df.merge(cmp_, on=["molecule_id", "cand_key"], how="left")
    df.to_parquet(out / f"cl_{args.tag}.parquet", index=False)
    from features.f2_qc_v2.compute import CANDIDATE_NAMES
    cols = CANDIDATE_NAMES + cf_cols
    res = []
    for s in strata:
        r = pool_metrics(df[df.stratum == s], cols)
        r.insert(0, "stratum", s)
        res.append(r)
    res = pd.concat(res)
    miss_path = work.parents[1] / "analysis" / "np_misses.csv"
    if miss_path.exists():
        miss = pd.read_csv(miss_path)
        miss = miss[(miss.regime == "class2") & (miss.decoy_rank == 1) & miss.molecule_id.isin(chosen)]
        ix = df.set_index(["molecule_id", "cand_key"])
        right, n = {}, {}
        for c in cols:
            a = ix.reindex(list(zip(miss.molecule_id, miss.truth_key)))[c].to_numpy(float)
            b = ix.reindex(list(zip(miss.molecule_id, miss.decoy_key)))[c].to_numpy(float)
            if c in LOWER_BETTER:
                a, b = -a, -b
            ok = np.isfinite(a) & np.isfinite(b) & (a != b)
            right[c] = float((a[ok] > b[ok]).mean()) if ok.any() else np.nan
            n[c] = int(ok.sum())
        mstrat = miss.stratum.iloc[0] if len(miss) else ""
        res = res.merge(pd.DataFrame({"feature": list(right), "miss_right": list(right.values()),
                                      "miss_n": list(n.values())}).assign(miss_stratum=mstrat), on="feature", how="left")
    res.to_csv(out / f"cl_{args.tag}_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(res.round(3).to_string(index=False))
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
