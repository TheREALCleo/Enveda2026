"""Laptop builder for the f1_qa_v2 (`ae_`) features: one output part per harness feature chunk.

    python -I features/f1_qa_v2/laptop_build.py --work data\\experiments\\main --workers 20
    python -I features/f1_qa_v2/laptop_build.py --work data\\experiments\\largepool --workers 20 \\
        --tables data\\experiments\\main\\extra\\f1_qa_v2_tables

Step 1, the table fit (once; skipped when <tables> already holds tables.npz, survival.json and
contrib_decoy_dkeys.npy). It runs

    python -I features/f1_qa_v2/fit_tables.py --train <train.parquet> --keys <work>/keys/train_keys.parquet \
        --exclude-molecules <work>/split/molecules.parquet --out <tables> --workers N --shards 4

on ALL of train.parquet: every row with a collision energy, a test adduct, a metric key in the run's keys
table, a precursor that agrees with the structure's mass, and a same-formula training isomer (the decoy);
at most 8 spectra per (structure, condition). Nothing is excluded at fit time, because every structure's
contribution is stored separately: the per-group truth exclusion (the harness's class2 rule: all rows of
the truth's metric key, in every library, plus every decoy-table record in which the truth served as the
decoy) and the per-candidate self-exclusion are applied exactly at lookup time in step 2 (tables.py). The
only fitted parameters outside the count tables, the survival model's, are fitted with every query
structure of <work>/split/molecules.parquet left out (diagnostic column only). Default tables directory:
<work>/extra/f1_qa_v2_tables. For the larger-pool run pass the main run's tables (--tables), so both runs
use one fit; its molecules are the same structures [assumed; check that largepool's split/molecules.parquet
holds the same metric keys, else let it fit its own].

    Measured here (2026-10-17, 2 workers, see STATUS.md): 710,129 spectra of 54,003 structures (all non-E180
    rows plus 5% of E180 structures) in 370 s, about 1.0 CPU ms per spectrum; one full Enveda-180 row group
    plus enveda-np-examples (--fit-row-groups 3,20, shards 4): 90,361 spectra of 19,801 structures in 70 s,
    1.5 CPU ms per spectrum including the reads, worker peak 1,119 MB. Laptop estimate [guess, scaled from those rates]: about 1.7 M spectra
    of about 230 k structures, 30 to 45 CPU-minutes of fitting, so 3 to 6 minutes on the default 12 fit
    workers plus the survival fit (about 1 minute on one core) and the assembly (1 to 2 minutes); worker
    peak 1.1 GB measured on an Enveda-180 row group, so about 13 GB for 12 workers; the main process 2 to
    4 GB while assembling; about 0.7 GB of tables on disk (58 MB measured for 19,801 structures).

Step 2: for every <work>/features/chunks/part-XXXXXX.parquet without an output, write
<work>/extra/f1_qa_v2/part-XXXXXX.parquet with columns group_id, cand_key, then FEATURE_NAMES (float32),
covering exactly the chunk's rows in the chunk's order. Resumable: existing parts are skipped, and a part is
written to a temporary name and renamed when complete.

    Measured here: 1.9 to 3.1 CPU ms per chunk row (both regimes share one computation per molecule and
    candidate), worker peak 112 to 163 MB plus the memory-mapped tables. Laptop estimate for the main run
    [guess]: 1,633,053 rows x about 3 ms = about 80 CPU-minutes, so 4 to 6 minutes on 20 workers plus
    about 1.5 minutes to load the inputs; outputs about 50 MB. The larger-pool run costs the same per row.

Inputs per chunk: the chunk's META columns group_id, molecule_id, cand_key (nothing else); the molecule's
spectra from <work>/split/queries.parquet (test schema); candidate SMILES from <work>/pools/pools.parquet
(the metric's canonical tautomer, as the harness passes them to every family). Labels: the true structure's
metric key per molecule (<work>/split/molecules.parquet) is used only to hide that structure from the
learnt tables, as the harness's class2 exclusion does; both regimes get the class2 hiding, so a
molecule's class2 and class1_strict rows are identical. No tier, in_train, is_true or row position is read.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from features.f1_qa_v2.compute import FEATURE_NAMES  # noqa: E402

_S: dict = {}


def _init(tables_dir: str) -> None:
    from features.f1_qa_v2.compute import Scorer
    from features.f1_qa_v2.tables import Tables
    t = Tables.load(Path(tables_dir), mmap=True)
    sv = json.loads((Path(tables_dir) / "survival.json").read_text(encoding="utf-8"))
    _S["scorer"] = Scorer(t, sv, cache_size=20000)


def _peak_rss_mb() -> float:
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return float(getattr(mi, "peak_wset", mi.rss)) / 2 ** 20
    except Exception:
        return float("nan")


def build_part(task: dict) -> dict:
    """Features for one chunk; writes the part and returns timing."""
    from features.f1_qa_v2.compute import compute
    t0 = time.time()
    rows: pd.DataFrame = task["rows"]                      # group_id, molecule_id, cand_key, in chunk order
    pairs = rows[["molecule_id", "cand_key"]].drop_duplicates().merge(task["smiles"], on=["molecule_id", "cand_key"],
                                                                      how="left", validate="one_to_one")
    sc = _S["scorer"]
    fr = compute(task["spectra"], pairs[["molecule_id", "cand_key", "smiles"]], sc.t, None, hidden=task["hidden"],
                 scorer=sc).reset_index()
    out = rows[["group_id", "molecule_id", "cand_key"]].merge(fr, on=["molecule_id", "cand_key"], how="left",
                                                               validate="many_to_one")
    if len(out) != len(rows) or not (out.group_id.to_numpy() == rows.group_id.to_numpy()).all() \
            or not (out.cand_key.to_numpy() == rows.cand_key.to_numpy()).all():
        raise AssertionError(f"{task['out']}: output rows do not match the chunk")
    out = out[["group_id", "cand_key"] + FEATURE_NAMES]
    for c in FEATURE_NAMES:
        out[c] = out[c].astype(np.float32)
    tmp = task["out"] + ".tmp"
    out.to_parquet(tmp, index=False)
    os.replace(tmp, task["out"])
    return {"chunk": task["chunk"], "rows": len(rows), "pairs": len(pairs), "seconds": time.time() - t0,
            "peak_rss_mb": _peak_rss_mb()}


def ensure_tables(args, tables: Path) -> None:
    fit = [sys.executable, "-I", str(Path(__file__).with_name("fit_tables.py"))]
    keys = str(Path(args.work) / "keys" / "train_keys.parquet")
    have = (tables / "survival.json").exists() and (tables / "tables.npz").exists()
    if have and (tables / "contrib_decoy_dkeys.npy").exists():
        print(f"laptop_build: tables found in {tables}", flush=True)
        return
    from features.common.paths import raw_dir
    train = Path(args.train) if args.train else raw_dir() / "train.parquet"
    if have:                                  # fitted before decoy keys existed: add them, nothing else changes
        cmd = fit + ["--train", str(train), "--keys", keys, "--out", str(tables), "--decoy-keys-only"]
    else:
        cmd = fit + ["--train", str(train), "--keys", keys,
                     "--exclude-molecules", str(Path(args.work) / "split" / "molecules.parquet"),
                     "--out", str(tables), "--workers", str(args.fit_workers or min(args.workers, 12)),
                     "--shards", str(args.shards)]
        for flag, val in (("--row-groups", args.fit_row_groups), ("--frac-e180", args.fit_frac_e180),
                          ("--frac-other", args.fit_frac_other), ("--surv-structures", args.fit_surv_structures)):
            if val is not None:
                cmd += [flag, str(val)]
    print("laptop_build: fitting tables: " + " ".join(cmd), flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True)
    print(f"laptop_build: table step {time.time() - t0:.0f} s; {_dir_mb(tables):.0f} MB in {tables}", flush=True)


def _dir_mb(d: Path) -> float:
    return sum(f.stat().st_size for f in Path(d).glob("*") if f.is_file()) / 2 ** 20


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, help="run work directory (data\\experiments\\main or ...\\largepool)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--tables", default=None, help="tables directory (default <work>/extra/f1_qa_v2_tables)")
    ap.add_argument("--out", default=None, help="output directory (default <work>/extra/f1_qa_v2)")
    ap.add_argument("--train", default=None, help="train.parquet (default: features.common.paths.raw_dir())")
    ap.add_argument("--shards", type=int, default=4, help="fit_tables tasks per row group")
    ap.add_argument("--fit-workers", type=int, default=None,
                    help="processes for the table fit (default min(--workers, 12): about 1.1 GB each)")
    ap.add_argument("--limit-chunks", type=int, default=None, help="build only this many missing chunks (timing)")
    ap.add_argument("--chunks", default=None, help="comma list of chunk numbers to build (smoke tests)")
    # smoke tests of the table step only; leave unset on the laptop (full scale)
    ap.add_argument("--fit-row-groups", default=None, help="smoke only: train.parquet row groups to fit on")
    ap.add_argument("--fit-frac-e180", type=float, default=None, help="smoke only: share of E180 structures")
    ap.add_argument("--fit-frac-other", type=float, default=None, help="smoke only: share of other structures")
    ap.add_argument("--fit-surv-structures", type=int, default=None, help="smoke only: survival-fit structures")
    args = ap.parse_args()
    import pyarrow.parquet as pq
    t0 = time.time()
    work = Path(args.work)
    tables = Path(args.tables) if args.tables else work / "extra" / "f1_qa_v2_tables"
    out_dir = Path(args.out) if args.out else work / "extra" / "f1_qa_v2"
    ensure_tables(args, tables)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted((work / "features" / "chunks").glob("part-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no feature chunks under {work / 'features' / 'chunks'}")
    if args.chunks:
        want = {int(x) for x in args.chunks.split(",")}
        files = [f for f in files if int(f.stem.split("-")[1]) in want]
    todo = [f for f in files if not (out_dir / f.name).exists()]
    if args.limit_chunks:
        todo = todo[:args.limit_chunks]
    print(f"laptop_build: {len(files)} chunks, {len(files) - len(todo)} done, {len(todo)} to build on "
          f"{args.workers} workers -> {out_dir}", flush=True)
    if not todo:
        return 0
    mols = pd.read_parquet(work / "split" / "molecules.parquet", columns=["molecule_id", "metric_key"])
    truth = dict(zip(mols.molecule_id, mols.metric_key))
    q = pd.read_parquet(work / "split" / "queries.parquet")
    q_idx = q.groupby("molecule_id").indices
    pools = pd.read_parquet(work / "pools" / "pools.parquet", columns=["molecule_id", "cand_key", "smiles"])
    p_idx = pools.groupby("molecule_id").indices
    print(f"laptop_build: inputs loaded ({len(q):,} spectra, {len(pools):,} pool rows), {time.time() - t0:.0f} s",
          flush=True)

    def tasks():
        for f in todo:
            rows = pq.read_table(f, columns=["group_id", "molecule_id", "cand_key"]).to_pandas()
            ids = rows.molecule_id.unique()
            q_rows = [q_idx[m] for m in ids if m in q_idx]
            yield {"chunk": f.stem, "out": str(out_dir / f.name), "rows": rows,
                   "spectra": q.iloc[np.concatenate(q_rows)] if q_rows else q.iloc[:0],
                   "smiles": pools.iloc[np.concatenate([p_idx[m] for m in ids])],
                   "hidden": {m: truth.get(m) for m in ids}}

    done_rows, secs, peak, n_done = 0, 0.0, 0.0, 0
    total = None
    t1 = time.time()
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(str(tables),)) as ex:
        it = tasks()
        pending = set()
        for _ in range(args.workers * 2):
            try:
                pending.add(ex.submit(build_part, next(it)))
            except StopIteration:
                break
        while pending:
            fu = next(as_completed(pending))
            pending.remove(fu)
            r = fu.result()
            n_done += 1
            done_rows += r["rows"]
            secs += r["seconds"]
            peak = max(peak, r["peak_rss_mb"])
            el = time.time() - t1
            left = el / n_done * (len(todo) - n_done)
            print(f"  {n_done}/{len(todo)} chunks, {done_rows:,} rows, {1e3 * secs / max(done_rows, 1):.2f} CPU ms "
                  f"per row, {el:.0f} s, about {left:.0f} s left, worker peak {peak:.0f} MB", flush=True)
            try:
                pending.add(ex.submit(build_part, next(it)))
            except StopIteration:
                pass
    info = {"chunks_built": n_done, "rows": done_rows, "cpu_ms_per_row": round(1e3 * secs / max(done_rows, 1), 3),
            "wall_seconds": round(time.time() - t0, 1), "worker_peak_mb": round(peak, 0), "workers": args.workers,
            "tables": str(tables), "features": FEATURE_NAMES}
    (out_dir / "build.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"laptop_build: done {json.dumps(info)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
