"""Prototype: compute the ae_ features for the class-2 pools of chosen strata and measure within-pool signal.

    python -I features/f1_qa_v2/proto_eval.py --work <run>/experiments/main --tables <dir> --out <dir> \
        --strata np_dev,e180 [--n-e180 300] [--seed 20261017] [--extra] [--misses <analysis>/np_misses.csv] \
        [--tag design]

Labels are read here only to measure (is_true) and to hide the truth from the tables (as the builder does).
Within-pool AUC: per pool, P(truth > decoy) with ties counted half, over decoys with a defined value
(pools where the truth's value is undefined are skipped); averaged over pools. 'iso' restricts decoys to
the truth's formula. With --misses, for each class-2 molecule the full model did not rank first, the share
of molecules where the feature puts the truth above the full model's top competitor.

Writes <out>/proto_<tag>.parquet (features per pair, with is_true and same_formula) and
<out>/proto_<tag>_auc.csv. Competition-derived: --out must be under the git-ignored data/ folder.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

LOWER_IS_BETTER = {"ae_surv_absz"}
_S: dict = {}


def _init(tables_dir: str):
    from features.f1_qa_v2.compute import Scorer
    from features.f1_qa_v2.tables import Tables
    t = Tables.load(Path(tables_dir))
    sv = json.loads((Path(tables_dir) / "survival.json").read_text(encoding="utf-8"))
    _S["scorer"] = Scorer(t, sv)


def _run(args):
    from features.f1_qa_v2.compute import compute
    spectra, pairs, hidden, extra = args
    sc = _S["scorer"]
    t0 = time.time()
    fr = compute(spectra, pairs, sc.t, None, hidden=hidden, scorer=sc, extra=extra)
    return fr.reset_index(), time.time() - t0


def within_pool_auc(df: pd.DataFrame, col: str, iso: bool) -> tuple[float, int]:
    vals = []
    for _, g in df.groupby("molecule_id", sort=False):
        t = g[g.is_true]
        if t.empty:
            continue
        tv = float(t[col].iloc[0])
        if not np.isfinite(tv):
            continue
        d = g[~g.is_true]
        if iso:
            d = d[d.same_formula]
        dv = d[col].to_numpy(dtype=np.float64)
        dv = dv[np.isfinite(dv)]
        if dv.size == 0:
            continue
        if col in LOWER_IS_BETTER:
            tv, dv = -tv, -dv
        vals.append(float(((dv < tv).sum() + 0.5 * (dv == tv).sum()) / dv.size))
    return (float(np.mean(vals)) if vals else np.nan), len(vals)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--tables", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--strata", default="np_dev,e180")
    ap.add_argument("--n-e180", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261017)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--extra", action="store_true")
    ap.add_argument("--misses", default=None)
    ap.add_argument("--tag", default="design")
    ap.add_argument("--molecule-list", default=None, help="file of molecule ids (overrides --strata selection)")
    args = ap.parse_args()
    t0 = time.time()
    work, out = Path(args.work), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mols = pd.read_parquet(work / "split" / "molecules.parquet", columns=["molecule_id", "metric_key", "stratum"])
    strata = args.strata.split(",")
    rng = np.random.default_rng(args.seed)
    keep = []
    for s in strata:
        ids = mols[mols.stratum.eq(s)].molecule_id.to_numpy()
        if s in ("e180", "e180_xref") and len(ids) > args.n_e180:
            ids = rng.choice(np.sort(ids), args.n_e180, replace=False)
        keep.extend(ids.tolist())
    keep = set(keep)
    if args.molecule_list:
        keep = set(Path(args.molecule_list).read_text(encoding="utf-8").split())
        strata = sorted(mols[mols.molecule_id.isin(keep)].stratum.unique())
    q = pd.read_parquet(work / "split" / "queries.parquet")
    q = q[q.molecule_id.isin(keep)]
    pools = pd.read_parquet(work / "pools" / "pools.parquet",
                            columns=["molecule_id", "cand_key", "smiles", "is_true", "same_formula"])
    pools = pools[pools.molecule_id.isin(keep)].reset_index(drop=True)
    truth = dict(zip(mols.molecule_id, mols.metric_key))
    print(f"proto_eval: {len(keep)} molecules, {len(pools):,} pairs, {len(q):,} spectra", flush=True)
    ids = sorted(keep)
    chunks = [ids[i::max(1, args.workers * 4)] for i in range(max(1, args.workers * 4))]
    tasks = []
    for ch in chunks:
        s = set(ch)
        p = pools[pools.molecule_id.isin(s)]
        tasks.append((q[q.molecule_id.isin(s)], p[["molecule_id", "cand_key", "smiles"]],
                      {m: truth[m] for m in ch}, args.extra))
    frames, secs = [], 0.0
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.tables,)) as ex:
        for fr, s in ex.map(_run, tasks):
            frames.append(fr)
            secs += s
    feat = pd.concat(frames, ignore_index=True)
    df = pools[["molecule_id", "cand_key", "is_true", "same_formula"]].merge(feat, on=["molecule_id", "cand_key"],
                                                                             how="left", validate="one_to_one")
    df = df.merge(mols[["molecule_id", "stratum"]], on="molecule_id")
    df.to_parquet(out / f"proto_{args.tag}.parquet", index=False)
    cols = [c for c in feat.columns if c.startswith("ae_")]
    rows = []
    for s in strata:
        part = df[df.stratum.eq(s)]
        for c in cols:
            a_all, n_all = within_pool_auc(part, c, False)
            a_iso, n_iso = within_pool_auc(part, c, True)
            rows.append({"stratum": s, "feature": c, "auc_all": a_all, "n_all": n_all, "auc_iso": a_iso,
                         "n_iso": n_iso, "nan_share": float(part[c].isna().mean())})
    auc = pd.DataFrame(rows)
    if args.misses:
        mm = pd.read_csv(args.misses)
        mm = mm[mm.regime.eq("class2") & mm.decoy_rank.eq(1) & mm.molecule_id.isin(keep)]
        mrows = []
        for c in cols:
            wins, n = 0.0, 0
            for r in mm.itertuples(index=False):
                g = df[df.molecule_id.eq(r.molecule_id)]
                tv = g[g.is_true][c]
                dv = g[g.cand_key.eq(r.decoy_key)][c]
                if tv.empty or dv.empty or not (np.isfinite(tv.iloc[0]) and np.isfinite(dv.iloc[0])):
                    continue
                a, b = float(tv.iloc[0]), float(dv.iloc[0])
                if c in LOWER_IS_BETTER:
                    a, b = -a, -b
                wins += 1.0 if a > b else (0.5 if a == b else 0.0)
                n += 1
            mrows.append({"feature": c, "truth_beats_top_competitor": wins / n if n else np.nan, "n_misses": n})
        auc = auc.merge(pd.DataFrame(mrows), on="feature", how="left")
    auc.to_csv(out / f"proto_{args.tag}_auc.csv", index=False)
    pd.set_option("display.width", 200)
    print(auc.round(3).to_string(index=False))
    print(f"proto_eval: {secs:.0f} CPU s for {len(pools):,} pairs = {1e3 * secs / max(len(pools), 1):.2f} ms per pair; "
          f"wall {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
