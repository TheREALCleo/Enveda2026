"""Laptop builder for the cleavage-likelihood family (f2_qc_v2, columns cl_*).

    $py = ".venv\\Scripts\\python.exe"
    & $py -I features\\f2_qc_v2\\laptop_build.py --work data\\experiments\\main --workers 20
    & $py -I features\\f2_qc_v2\\laptop_build.py --work data\\experiments\\largepool --workers 20 --models data\\experiments\\main\\extra\\f2_qc_v2_models

Two resumable steps.

1. Models (skipped for every model whose directory already holds model.json). Samples --n-structs training structures
   (structure-balanced, at most 30 % Enveda-180-only, up to two spectra each, adducts of the test list, timsTOF / other
   TOF / Orbitrap-FT, single or unrecorded energy) from train.parquet, builds one slot table, and fits one model per
   harness fold f of <work>/split/molecules.parquet with every structure that is the true structure of a query in fold
   f left out, plus 'all' (nothing left out; for the hidden test). Each model is fitted on 90 % of its structures and
   checked on the other 10 % (held-out log loss in learn.json). Output: <models>/fold<f>/, <models>/all/, learn.json.
   A larger-pool run with the same split can reuse the main run's models (--models); with another split, fit its own.

2. Features. For every input chunk <work>/features/chunks/part-XXXXXX.parquet writes
   <work>/extra/f2_qc_v2/part-XXXXXX.parquet with columns group_id, cand_key, then FEATURE_NAMES (float32), exactly the
   rows of the chunk in the same order. Parts that exist are skipped. Only label-free inputs reach the features:
   the query spectra (split/queries.parquet), the candidate SMILES (pools/pools.parquet) and the model. The group's
   `fold` chooses the model, which is how the truth is kept out of the learnt statistics (the harness's exclusion map
   serves the same purpose for the library); `is_true`, `tier`, row order and every other label column are never read.
   class2 and class1_strict groups of a molecule use the same model and get the same values (the fold model has seen
   neither regime's truth), so each (molecule, candidate) is computed once per chunk.

Estimates for the laptop (24 cores, 32 GB) from the session machine's measurements (STATUS.md): step 1 about 20 to 30
minutes for 120,000 structures (slot generation on --learn-workers processes, then seven fits on --threads cores) and
about 10 GB peak; step 2 measured at 6.25 CPU-ms per distinct (molecule, candidate), so about 2.4 CPU-hours for the main
run (1.37 M distinct pairs), 7 to 10 minutes on 20 workers, about 0.5 GB per worker, about 58 MB of output.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT_NAME = "f2_qc_v2"
_STATE: dict = {}


def peak_mb() -> float:
    try:
        import psutil
        info = psutil.Process().memory_info()
        return round(getattr(info, "peak_wset", info.rss) / 2 ** 20, 1)
    except Exception:
        return float("nan")


def default_train() -> Path:
    env = os.environ.get("ENVEDA_RAW_DIR")
    base = Path(env) if env else Path(__file__).resolve().parents[2] / "data" / "raw"
    return base / "train.parquet"


# ----------------------------------------------------------------------------- step 1
def learn_models(work: Path, models: Path, train: Path, n_structs: int, workers: int, threads: int, seed: int,
                 log) -> dict:
    from features.f2_qc_v2 import learn
    from features.f2_qc_v2 import model as md
    mols = pd.read_parquet(work / "split" / "molecules.parquet", columns=["metric_key", "fold"])
    fold_ex = md.fold_exclusions(mols)
    plan = {f"fold{f}": fold_ex[f] for f in sorted(fold_ex)}
    plan["all"] = set()
    todo = {k: v for k, v in plan.items() if not (models / k / "model.json").exists()}
    info_path = models / "learn.json"
    if not todo:
        log(f"models: all {len(plan)} present under {models}")
        return json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    models.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    keys = pd.read_parquet(work / "keys" / "train_keys.parquet", columns=["smiles", "metric_key", "canon_smiles"])
    elig = learn.eligible_rows(str(train), keys)
    del keys
    samp = learn.sample_rows(elig, n_structs, 2, 0.3, seed)
    del elig
    log(f"models: sample of {len(samp):,} spectra of {samp.metric_key.nunique():,} structures")
    X, y, w, r = learn.build_slots(str(train), samp, 0.1, seed, workers, log)
    key_of_row = dict(zip(samp.row, samp.metric_key))
    skey = np.array([key_of_row[x] for x in r], dtype=object)
    log(f"models: slot table {len(y):,} slots ({X.nbytes / 1e9:.1f} GB) in {time.time() - t0:.0f} s")
    rng = np.random.default_rng(seed + 1)
    ukeys = np.unique(skey.astype(str))
    is_val = np.isin(skey.astype(str), rng.choice(ukeys, max(1, len(ukeys) // 10), replace=False))
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {"models": {}}
    info.update({"sample_spectra": int(len(samp)), "sample_structures": int(samp.metric_key.nunique()),
                 "kept_slots": int(len(y)), "observed_share": float((y * w).sum() / w.sum()), "n_structs": n_structs})
    for name, excl in todo.items():
        t1 = time.time()
        allowed = ~np.isin(skey.astype(str), np.array(sorted(excl), dtype=str)) if excl else np.ones(len(y), bool)
        m = md.fit(X[allowed & ~is_val], y[allowed & ~is_val], w[allowed & ~is_val], threads=threads,
                   log=lambda s: log(f"models: {name} {s}"))
        rec = dict(md.evaluate(m, X[allowed & is_val], y[allowed & is_val], w[allowed & is_val]),
                   train_slots=int((allowed & ~is_val).sum()), excluded_keys=len(excl), seconds=round(time.time() - t1, 1))
        m.save(models / name, {"name": name, **rec})
        info["models"][name] = rec
        info["peak_mb"] = peak_mb()
        info_path.write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
        log(f"models: {name} {rec}; main-process peak {info['peak_mb']:,.0f} MB")
    info["seconds_this_run"] = round(time.time() - t0, 1)
    info_path.write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
    return info


# ----------------------------------------------------------------------------- step 2
def _init(models_dir: str, instr):
    from features.f2_qc_v2.model import Model
    _STATE["models"] = {p.name: Model.load(p) for p in Path(models_dir).iterdir() if (p / "model.json").exists()}
    _STATE["instr"] = instr
    _STATE["cache"] = {}


def _build(task: dict) -> dict:
    from features.f2_qc_v2.compute import FEATURE_NAMES, _Cache, compute
    t0 = time.time()
    meta = task["meta"]
    vals = {}
    for fold, ids in meta.groupby("fold").molecule_id.unique().items():
        name = f"fold{int(fold)}"
        if name not in _STATE["models"]:
            raise FileNotFoundError(f"no model {name} for chunk {task['chunk']}")
        pairs = task["pairs"][task["pairs"].molecule_id.isin(set(ids))]
        spectra = task["spectra"][task["spectra"].molecule_id.isin(set(ids))]
        cache = _STATE["cache"].setdefault(name, _Cache())
        f = compute(spectra, pairs, _STATE["models"][name], cache=cache, instr_override=_STATE["instr"])
        vals[int(fold)] = f
    key = pd.MultiIndex.from_arrays([meta.molecule_id.to_numpy(), meta.cand_key.to_numpy()])
    out = np.full((len(meta), len(FEATURE_NAMES)), np.nan, dtype=np.float32)
    folds = meta.fold.to_numpy()
    for fold, f in vals.items():
        rows = np.flatnonzero(folds == fold)
        out[rows] = f.reindex(key[rows]).to_numpy(np.float32)
    frame = pd.DataFrame({"group_id": meta.group_id.to_numpy(), "cand_key": meta.cand_key.to_numpy()})
    for j, n in enumerate(FEATURE_NAMES):
        frame[n] = out[:, j]
    tmp = Path(task["out"] + ".tmp")
    frame.to_parquet(tmp, index=False)
    os.replace(tmp, task["out"])
    return {"chunk": task["chunk"], "rows": len(frame), "pairs": int(len(task["pairs"])),
            "seconds": time.time() - t0, "nan_rows": int(np.isnan(out).all(axis=1).sum()), "peak_mb": peak_mb()}


def build_features(work: Path, models: Path, workers: int, limit: int | None, instr, log, out_dir: Path) -> dict:
    import pyarrow.parquet as pq
    from features.f2_qc_v2.compute import FEATURE_NAMES
    chunks = sorted((work / "features" / "chunks").glob("part-*.parquet"))
    if not chunks:
        raise FileNotFoundError(f"no feature chunks under {work / 'features' / 'chunks'}")
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [c for c in chunks if not (out_dir / c.name).exists()]
    log(f"features: {len(chunks)} chunks, {len(chunks) - len(todo)} done, "
        f"{min(len(todo), limit) if limit else len(todo)} to build on {workers} workers")
    if limit:
        todo = todo[:limit]
    if not todo:
        return {"chunks": len(chunks), "built": 0}
    pools = pd.read_parquet(work / "pools" / "pools.parquet", columns=["molecule_id", "cand_key", "smiles"])
    queries = pd.read_parquet(work / "split" / "queries.parquet")
    p_idx = pools.groupby("molecule_id").indices
    q_idx = queries.groupby("molecule_id").indices

    def task_of(c: Path) -> dict:
        meta = pq.read_table(c, columns=["group_id", "molecule_id", "cand_key", "fold"]).to_pandas()
        ids = meta.molecule_id.unique()
        prow = np.concatenate([p_idx[m] for m in ids if m in p_idx])
        qrow = np.concatenate([q_idx[m] for m in ids if m in q_idx]) if any(m in q_idx for m in ids) else np.zeros(0, int)
        pairs = pools.iloc[prow]
        pairs = pairs.merge(meta[["molecule_id", "cand_key"]].drop_duplicates(), on=["molecule_id", "cand_key"])
        return {"chunk": c.name, "out": str(out_dir / c.name), "meta": meta, "pairs": pairs,
                "spectra": queries.iloc[qrow]}

    t0 = time.time()
    rows_done, pairs_done, results = 0, 0, []
    total_rows = sum(pq.ParquetFile(c).metadata.num_rows for c in todo)
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(str(models), instr)) as ex:
        pending, it = set(), iter(todo)
        while True:
            while len(pending) < 2 * workers:
                c = next(it, None)
                if c is None:
                    break
                pending.add(ex.submit(_build, task_of(c)))
            if not pending:
                break
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                r = fut.result()
                results.append(r)
                rows_done += r["rows"]
                pairs_done += r["pairs"]
                el = time.time() - t0
                rate = rows_done / max(el, 1e-9)
                log(f"features: {len(results)}/{len(todo)} chunks, {rows_done:,}/{total_rows:,} rows, "
                    f"{rate:,.0f} rows/s, about {(total_rows - rows_done) / max(rate, 1e-9) / 60:.1f} min left")
    cpu = sum(r["seconds"] for r in results)
    info = {"chunks": len(chunks), "built": len(results), "rows": rows_done, "distinct_pairs": pairs_done,
            "wall_seconds": round(time.time() - t0, 1), "cpu_ms_per_distinct_pair": round(1e3 * cpu / max(pairs_done, 1), 2),
            "nan_rows": int(sum(r["nan_rows"] for r in results)), "features": FEATURE_NAMES, "models": str(models),
            "workers": workers, "worker_peak_mb": max(r["peak_mb"] for r in results), "main_peak_mb": peak_mb(),
            "output_bytes": int(sum(Path(r_out).stat().st_size for r_out in (str(out_dir / r["chunk"]) for r in results)))}
    log(f"features: {info}")
    return info


def verify(work: Path, out_dir: Path, existing_only: bool = False) -> dict:
    """Every chunk has an output part with the same (group_id, cand_key) sequence, float32 feature columns."""
    import pyarrow.parquet as pq
    from features.f2_qc_v2.compute import FEATURE_NAMES
    bad, n = [], 0
    for c in sorted((work / "features" / "chunks").glob("part-*.parquet")):
        o = out_dir / c.name
        if not o.exists():
            if not existing_only:
                bad.append((c.name, "missing"))
            continue
        a = pq.read_table(c, columns=["group_id", "cand_key"]).to_pandas()
        b = pq.read_table(o).to_pandas()
        if list(b.columns) != ["group_id", "cand_key"] + FEATURE_NAMES:
            bad.append((c.name, "columns"))
        elif len(a) != len(b) or not (a.group_id.to_numpy() == b.group_id.to_numpy()).all() or not (
                a.cand_key.to_numpy() == b.cand_key.to_numpy()).all():
            bad.append((c.name, "rows"))
        elif not all(str(b[f].dtype) == "float32" for f in FEATURE_NAMES):
            bad.append((c.name, "dtype"))
        n += 1
    return {"checked": n, "problems": bad[:20], "n_problems": len(bad)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, help="the run's work directory (data\\experiments\\main or ...\\largepool)")
    ap.add_argument("--workers", type=int, default=20, help="processes for the feature step")
    ap.add_argument("--learn-workers", type=int, default=8, help="processes for slot generation (each holds a row group)")
    ap.add_argument("--threads", type=int, default=None, help="threads for model fitting (default: --workers)")
    ap.add_argument("--train", default=None, help="train.parquet (default: ENVEDA_RAW_DIR or <repo>/data/raw)")
    ap.add_argument("--models", default=None, help="model directory (default: <work>/extra/f2_qc_v2_models)")
    ap.add_argument("--n-structs", type=int, default=120_000)
    ap.add_argument("--seed", type=int, default=20261017)
    ap.add_argument("--skip-learn", action="store_true", help="use the models as they are")
    ap.add_argument("--limit-chunks", type=int, default=None, help="build only this many missing chunks (timing runs)")
    ap.add_argument("--instr", type=int, default=None, help="instrument class assumed for the queries (default: read)")
    ap.add_argument("--out", default=None, help="output directory (default: <work>/extra/f2_qc_v2)")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    log = lambda m: print(f"[{time.strftime('%H:%M:%S')} {time.time() - t0:8.1f} s] {m}", flush=True)  # noqa: E731
    work = Path(args.work)
    models = Path(args.models) if args.models else work / "extra" / f"{OUT_NAME}_models"
    out_dir = Path(args.out) if args.out else work / "extra" / OUT_NAME
    if args.verify_only:
        print(json.dumps(verify(work, out_dir, existing_only=bool(args.limit_chunks)), indent=2))
        return 0
    learn_info = {}
    if not args.skip_learn:
        train = Path(args.train) if args.train else default_train()
        learn_info = learn_models(work, models, train, args.n_structs, args.learn_workers, args.threads or args.workers,
                                  args.seed, log)
    info = build_features(work, models, args.workers, args.limit_chunks, args.instr, log, out_dir)
    meta_path = out_dir / "build.json"
    prev = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    prev.setdefault("runs", []).append({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **info})
    prev["learn"] = learn_info or prev.get("learn")
    meta_path.write_text(json.dumps(prev, indent=2, default=str), encoding="utf-8")
    v = verify(work, out_dir, existing_only=bool(args.limit_chunks))
    log(f"verify{' (built parts only)' if args.limit_chunks else ''}: {v}")
    if v["n_problems"]:
        return 1
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
