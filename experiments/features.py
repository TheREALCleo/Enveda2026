"""Stage 6: the 426 ranker features for every (molecule, regime, candidate), in resumable chunks.

    python -m experiments features [--config FILE] [--workers N] [--fresh] [--limit-chunks N]

Each molecule is built once per leakage regime, as a row group with its own exclusion map (ledger
item 2). No group is ever built without one:

    class2          every library row of the true structure is hidden, by metric key, in every source
                    library; the F3 prior tables hide it too (experiments/priors.py)
    class1_strict   the true structure's rows from the query's own source library are hidden (the query
                    spectra, their unused siblings, same-batch dimers); built only where the truth has
                    a row from another source library, which is what makes it a class-1 molecule

A group is passed to features.tools.build_features.build_all under the id '<molecule_id>|<regime>',
so one call serves both regimes and the label-free families are simply computed for each copy.
build_all gets spectra in the test schema and the columns molecule_id, cand_key, smiles: no label,
no formula, no source tag. The label decides only which library rows are hidden.

The electron-mass offset (ledger item 3) is decided once from all query spectra with
features.f4_pm.compute.detect_electron_offset (label-free) and passed to every chunk, so chunks
cannot disagree; the decision is printed and stored in features/meta.json.

Every chunk is checked before it is written: one true candidate per group; the truth's own-source
rows invisible, and for class2 all of its rows; the truth's pl_ref_n_spectra equal to its visible
rows; exactly the ledger's ranker columns present. A failed check stops the chunk.

Development-sample molecules are built like every other molecule; their rows carry the strata
np_dev and e180_dev, and `cand_dev` marks a candidate that is the true structure of one of them.

Output: <work>/features/chunks/part-*.parquet with the metadata columns of META and one float32
column per ranker feature; meta.json with the offset decision, measured cost per family and worker
memory. Workers load the library store memory-mapped (see experiments/library.py).

Cost measured on one core of a 4-core laptop: label-free families 7 to 9 ms per pair; priors 20 ms
per pair against the full 275,810-structure tables; F5 about 5 ms per pair plus a per-molecule search
that grew by 48 ms per 166 k library rows (so about 0.7 s per molecule on the full library, an
extrapolation). ESTIMATES for the training laptop at the default plan (about 12,500 molecules, 15,000
groups, 1.65 M pair rows): about 40 ms per pair, 18 CPU-hours, 1 to 1.5 hours on 17 to 20 workers;
0.5 to 1 GB private memory per worker (236 MB measured with a 185 k-row library; the prior tables
add 180 MB at full size and the search scratch grows with library rows) plus about 5.5 GB of
memory-mapped library shared by all workers. The stage prints its real rate and time left, and
meta.json keeps the measured cost per family and the workers' peak memory.
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import REGIMES
from experiments import config as cfgmod
from experiments import util
from experiments.pools import load_pools
from experiments.priors import PRIOR_COLUMNS, HidingPriors, prior_frame
from experiments.split import load_split

META = ["molecule_id", "regime", "group_id", "cand_key", "is_true", "same_formula", "source_lib", "stratum", "fold",
        "role", "cand_fold", "cand_dev", "tier", "in_train", "has_ref", "n_ref_visible", "pool_size", "ht_weight",
        "truth_in_window"]
FAMILY_PREFIXES = ("qa_", "qc_", "cs_", "cf_", "pm_", "pl_")
_STATE: dict = {}


def feature_names() -> list:
    """The ledger's ranker features in build order (qa, qc, cs, cf, pm, pl)."""
    from features.tools.build_features import ranker_names
    names = ranker_names()
    return [n for fam in ("qa", "qc", "cs", "cf", "pm", "pl") for n in names[fam]]


def exclusion(regime: str, truth_key: str, source_lib: str) -> set:
    """Library rows hidden for one group. There is no regime without an exclusion."""
    if regime == "class2":
        return {truth_key}
    if regime == "class1_strict":
        return {(truth_key, source_lib)}
    raise ValueError(f"regime must be one of {REGIMES}, got {regime!r}")


def regimes_for(has_xref: bool, wanted) -> list:
    out = [r for r in ("class2",) if r in wanted]
    if has_xref and "class1_strict" in wanted:
        out.append("class1_strict")
    return out


def plan_groups(mols: pd.DataFrame, wanted, chunk_groups: int) -> pd.DataFrame:
    rows = []
    for rec in mols.sort_values("molecule_id", kind="stable").to_dict("records"):
        for regime in regimes_for(bool(rec["has_xref"]), wanted):
            rows.append(dict(group_id=f"{rec['molecule_id']}|{regime}", molecule_id=rec["molecule_id"], regime=regime,
                             truth_key=rec["metric_key"], source_lib=rec["source_lib"], stratum=rec["stratum"],
                             fold=int(rec["fold"]), role=rec["role"]))
    plan = pd.DataFrame(rows)
    plan["chunk"] = np.arange(len(plan)) // int(chunk_groups)
    return plan


def check_groups(groups, pairs: pd.DataFrame, matrix: pd.DataFrame, lib, exclude: dict) -> dict:
    """Integrity of one built chunk; raises on the first broken invariant. Returns per-group visible-row counts."""
    expected = feature_names()
    if list(matrix.columns) != expected:
        raise AssertionError("feature columns differ from the ledger's ranker features")
    if any(not c.startswith(FAMILY_PREFIXES) for c in matrix.columns):
        raise AssertionError("a non-feature column reached the feature matrix")
    n_true = pairs.groupby("molecule_id").is_true.sum()
    visible_truth = {}
    for g in groups:
        gid = g["group_id"]
        if int(n_true.get(gid, 0)) != 1:
            raise AssertionError(f"{gid}: {int(n_true.get(gid, 0))} true candidates in the pool")
        hidden = exclude.get(gid)
        if not hidden:
            raise AssertionError(f"{gid}: no exclusion map")
        if lib is None:
            continue
        s = lib.key_to_struct.get(g["truth_key"])
        if s is None:
            raise AssertionError(f"{gid}: the true structure is not in the library, so nothing can be hidden")
        lo, hi = int(lib.struct_ptr[s]), int(lib.struct_ptr[s + 1])
        vis = lib.visible(hidden)[lo:hi]
        own = lib.source_index.get(g["source_lib"])
        if own is None or (vis & (np.asarray(lib.row_src[lo:hi]) == own)).any():
            raise AssertionError(f"{gid}: rows of the true structure from the query's own source are visible")
        if g["regime"] == "class2" and vis.any():
            raise AssertionError(f"{gid}: class2 group with visible rows of the true structure")
        visible_truth[gid] = int(vis.sum())
        truth_row = matrix.loc[(gid, g["truth_key"])]
        if "pl_ref_n_spectra" in matrix.columns and int(truth_row["pl_ref_n_spectra"]) != visible_truth[gid]:
            raise AssertionError(f"{gid}: pl_ref_n_spectra of the truth is {truth_row['pl_ref_n_spectra']}, "
                                 f"visible rows {visible_truth[gid]}")
    return visible_truth


def compute_groups(groups, spectra: pd.DataFrame, pool: pd.DataFrame, lib, hp, tol, electron_offset: float):
    """Features and metadata for a list of groups. spectra and pool hold the rows of the groups' molecules.

    Returns (frame with META + feature columns, timings in seconds per family).
    """
    from features.tools.build_features import build_all, ranker_matrix
    by_mol_s = dict(tuple(spectra.groupby("molecule_id", sort=False)))
    by_mol_p = dict(tuple(pool.groupby("molecule_id", sort=False)))
    s_parts, p_parts, exclude = [], [], {}
    for g in groups:
        s_parts.append(by_mol_s[g["molecule_id"]].assign(molecule_id=g["group_id"]))
        p_parts.append(by_mol_p[g["molecule_id"]].assign(real_molecule_id=g["molecule_id"], molecule_id=g["group_id"],
                                                         regime=g["regime"]))
        exclude[g["group_id"]] = exclusion(g["regime"], g["truth_key"], g["source_lib"])
    spectra_g = pd.concat(s_parts, ignore_index=True)
    pairs_g = pd.concat(p_parts, ignore_index=True)

    stamps = [time.time()]
    frames = build_all(spectra_g, pairs_g[["molecule_id", "cand_key", "smiles"]], library=lib, exclude=exclude,
                       priors=None, tol=tol, electron_offset=float(electron_offset),
                       log=lambda _msg: stamps.append(time.time()))
    order = ["qa", "qc", "cs", "cf", "pm"] + (["pl"] if lib is not None else [])
    timings = {name: stamps[i + 1] - stamps[i] for i, name in enumerate(order) if i + 1 < len(stamps)}
    matrix = ranker_matrix(frames, pairs_g)
    if lib is None:
        matrix = matrix.reindex(columns=feature_names())
    t0 = time.time()
    if hp is not None:
        hidden = {g["group_id"]: ([g["truth_key"]] if g["regime"] == "class2" else []) for g in groups}
        matrix.loc[:, list(PRIOR_COLUMNS)] = prior_frame(pairs_g, hp, hidden)
    timings["priors"] = time.time() - t0
    check_groups(groups, pairs_g, matrix, lib, exclude)

    g_meta = {g["group_id"]: g for g in groups}
    gid = pairs_g.molecule_id.to_numpy()
    out = pd.DataFrame({
        "molecule_id": pairs_g.real_molecule_id.to_numpy(), "regime": pairs_g.regime.to_numpy(), "group_id": gid,
        "cand_key": pairs_g.cand_key.to_numpy(), "is_true": pairs_g.is_true.to_numpy(bool),
        "same_formula": pairs_g.same_formula.to_numpy(bool),
        "source_lib": [g_meta[x]["source_lib"] for x in gid], "stratum": [g_meta[x]["stratum"] for x in gid],
        "fold": np.array([g_meta[x]["fold"] for x in gid], dtype=np.int8), "role": [g_meta[x]["role"] for x in gid],
        "cand_fold": pairs_g.cand_fold.to_numpy(np.int8), "cand_dev": pairs_g.cand_dev.to_numpy(bool),
        "tier": pairs_g.tier.to_numpy(),
        "in_train": pairs_g.in_train.to_numpy(bool)})
    n_ref = matrix["pl_ref_n_spectra"].to_numpy() if lib is not None else np.full(len(out), np.nan, np.float32)
    out["has_ref"] = np.nan_to_num(n_ref) > 0
    out["n_ref_visible"] = n_ref.astype(np.float32)
    out["pool_size"] = pairs_g.groupby("molecule_id").cand_key.transform("size").to_numpy(np.int32)
    out["ht_weight"] = pairs_g.ht_weight.to_numpy(np.float32)
    out["truth_in_window"] = pairs_g.truth_in_window.to_numpy(bool)
    feats = matrix.reset_index(drop=True)
    return pd.concat([out[META], feats], axis=1), timings


# ----------------------------------------------------------------------------- workers
def _init_worker(store_dir, priors_dir, mmap: bool, tol_args: tuple, electron_offset: float, use_priors: bool) -> None:
    from experiments.library import load_priors, load_store
    from features.tools.build_features import tolerance
    _STATE["lib"] = load_store(store_dir, mmap=mmap)
    _STATE["hp"] = None
    if use_priors:
        loaded = load_priors(priors_dir)
        if loaded is None:
            raise FileNotFoundError(f"features.priors is on but {priors_dir} has no prior tables")
        _STATE["hp"] = HidingPriors(*loaded)
    _STATE["tol"], _ = tolerance(*tol_args)
    _STATE["electron_offset"] = electron_offset


def _build_chunk(task: dict) -> dict:
    t0 = time.time()
    frame, timings = compute_groups(task["groups"], task["spectra"], task["pool"], _STATE["lib"], _STATE["hp"],
                                    _STATE["tol"], _STATE["electron_offset"])
    util.write_parquet(frame, task["out"])
    return {"chunk": task["chunk"], "groups": len(task["groups"]), "pairs": len(frame), "seconds": time.time() - t0,
            "timings": timings, "peak_rss_mb": util.peak_rss_mb(), "rss_mb": util.rss_mb()}


def decide_electron_offset(queries: pd.DataFrame, setting) -> dict:
    """The value passed to every build_all call, and how it was reached (ledger item 3)."""
    from features.f4_pm.compute import detect_electron_offset
    found = detect_electron_offset(queries)
    if setting not in (None, "auto"):
        return dict(found, used=float(setting), how="set in the config (features.electron_offset)")
    if found["electron_offset"] is None:
        return dict(found, used=1.0, how="undecided (fewer than 20 molecules in both polarities): training value 1.0 kept")
    return dict(found, used=float(found["electron_offset"]), how="measured from the query spectra")


def load_features(paths, names=None, need_x: bool = True):
    """(meta frame, float32 matrix [rows, len(names)], names) from every chunk on disk, in chunk order."""
    import pyarrow.parquet as pq
    d = paths.work / "features" / "chunks"
    files = sorted(d.glob("part-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no feature chunks under {d}: run `python -m experiments features` first")
    names = list(names) if names is not None else feature_names()
    counts = [pq.ParquetFile(f).metadata.num_rows for f in files]
    x = np.empty((sum(counts), len(names)), dtype=np.float32) if need_x else None
    metas, at = [], 0
    for f, n in zip(files, counts):
        tbl = pq.read_table(f, columns=META + (names if need_x else []))
        metas.append(tbl.select(META).to_pandas())
        if need_x:
            for j, name in enumerate(names):
                x[at:at + n, j] = tbl.column(name).to_numpy(zero_copy_only=False)
        at += n
    return pd.concat(metas, ignore_index=True), x, names


def run(cfg, workers: int | None = None, fresh: bool = False, limit_chunks: int | None = None) -> dict:
    t0 = time.time()
    paths = cfgmod.Paths(cfg)
    out = paths.stage("features")
    chunks_dir = out / "chunks"
    fcfg = cfg["features"]
    workers = workers or cfgmod.n_workers(cfg, "features")
    mols, queries = load_split(paths)
    pools, pool_stats = load_pools(paths)
    store, lib_dir = paths.work / "library" / "store", paths.work / "library"
    if util.read_json(store / "library.json") is None:
        raise FileNotFoundError(f"{store} is missing: run `python -m experiments library` first")

    # per candidate: the fold of the query molecule it is the true structure of (-9: of none), and whether that
    # molecule belongs to the development sample; training uses both to drop held-out structures (train.fold_rows)
    key_fold = mols.groupby("metric_key").fold.first()
    key_dev = mols.groupby("metric_key").dev_sample.first()
    pools = pools.assign(cand_fold=pools.cand_key.map(key_fold).fillna(-9).astype(np.int8),
                         cand_dev=pools.cand_key.map(key_dev).fillna(False).astype(bool),
                         truth_in_window=pools.molecule_id.map(pool_stats.set_index("molecule_id").truth_in_window).astype(bool))
    plan = plan_groups(mols, list(fcfg["regimes"]), int(fcfg["chunk_groups"]))
    plan_id = util.stable_hash(cfgmod.config_hash(cfg, ["features", "tolerance", "chem", "pools", "queries", "split", "seed"]),
                               len(pools), len(queries), len(plan), int(pools.ht_weight.sum()))
    old = util.read_json(out / "plan.json")
    if fresh and chunks_dir.exists():
        shutil.rmtree(chunks_dir)
    elif old and old.get("plan_id") != plan_id and chunks_dir.exists() and any(chunks_dir.glob("part-*.parquet")):
        raise RuntimeError("features: the plan changed (config, split or pools) but chunks of the old plan are on disk; "
                           "rerun with --fresh to rebuild them")
    chunks_dir.mkdir(parents=True, exist_ok=True)
    util.write_json(out / "plan.json", {"plan_id": plan_id, "groups": len(plan), "chunks": int(plan.chunk.max()) + 1})

    eo = decide_electron_offset(queries, fcfg.get("electron_offset", "auto"))
    util.log(f"features: electron-mass gap {eo['gap_mda']:+.3f} mDa over {eo['n']} molecules -> offset {eo['used']} ({eo['how']})")
    tol_args = (float(cfg["tolerance"]["fragment_ppm"]), float(cfg["tolerance"]["fragment_abs"]), "")
    pairs_per_group = pools.groupby("molecule_id").size()
    plan["pairs"] = plan.molecule_id.map(pairs_per_group).to_numpy()
    todo = [c for c in sorted(plan.chunk.unique()) if not (chunks_dir / f"part-{c:06d}.parquet").exists()]
    if limit_chunks:
        todo = todo[:int(limit_chunks)]
    n_chunks = int(plan.chunk.max()) + 1
    by_class = plan.groupby("regime").size().to_dict()
    util.log(f"features: {len(plan):,} groups ({by_class}), {int(plan.pairs.sum()):,} pair rows, {n_chunks:,} chunks, "
             f"{n_chunks - len(todo)} already done; {workers} workers, library {'memory-mapped' if cfg['library']['mmap'] else 'copied'}")

    q_idx, p_idx = queries.groupby("molecule_id").indices, pools.groupby("molecule_id").indices

    def tasks():
        for c in todo:
            part = plan[plan.chunk == c]
            ids = part.molecule_id.unique()
            yield {"chunk": int(c), "out": str(chunks_dir / f"part-{c:06d}.parquet"), "groups": part.to_dict("records"),
                   "spectra": queries.iloc[np.concatenate([q_idx[m] for m in ids])],
                   "pool": pools.iloc[np.concatenate([p_idx[m] for m in ids])]}

    todo_pairs = float(plan[plan.chunk.isin(todo)].pairs.sum())
    results, failures = util.run_pool(
        _build_chunk, tasks(), workers, "features", total_units=todo_pairs, unit="pairs",
        units_of=lambda t: float(sum(g["pairs"] for g in t["groups"])), initializer=_init_worker,
        initargs=(str(store), str(lib_dir), bool(cfg["library"]["mmap"]), tol_args, eo["used"], bool(fcfg["priors"])))

    info = {"plan_id": plan_id, "groups": int(len(plan)), "groups_by_regime": {k: int(v) for k, v in by_class.items()},
            "pairs": int(plan.pairs.sum()), "chunks": n_chunks, "electron_offset": eo, "workers": workers,
            "tolerance": dict(cfg["tolerance"]), "feature_names": feature_names(), "failures": failures,
            "priors_built": bool(fcfg["priors"])}
    if results:
        pairs_done = sum(r["pairs"] for r in results)
        fam = {}
        for r in results:
            for k, v in r["timings"].items():
                fam[k] = fam.get(k, 0.0) + v
        info["this_run"] = {
            "chunks": len(results), "pairs": int(pairs_done), "wall_seconds": round(time.time() - t0, 1),
            "cpu_ms_per_pair": round(1e3 * sum(r["seconds"] for r in results) / max(pairs_done, 1), 2),
            "cpu_ms_per_pair_by_family": {k: round(1e3 * v / max(pairs_done, 1), 2) for k, v in fam.items()},
            "worker_peak_rss_mb": round(max(r["peak_rss_mb"] for r in results), 0)}
        util.log(f"features: {info['this_run']['cpu_ms_per_pair']} CPU ms per pair "
                 f"({info['this_run']['cpu_ms_per_pair_by_family']}); worker peak memory "
                 f"{info['this_run']['worker_peak_rss_mb']:,.0f} MB")
    else:
        earlier = util.read_json(out / "meta.json", {}) or {}
        if earlier.get("this_run") or earlier.get("last_build"):
            info["last_build"] = earlier.get("this_run") or earlier.get("last_build")
    done = len(list(chunks_dir.glob("part-*.parquet")))
    info["chunks_on_disk"] = done
    util.write_json(out / "meta.json", info)
    util.write_stage(paths, "features", cfg, t0, **{k: v for k, v in info.items() if k != "feature_names"})
    if failures:
        raise RuntimeError(f"features: {len(failures)} chunks failed (first: {failures[0]}); finished chunks are kept, rerun to retry")
    if done == n_chunks:
        meta, _, _ = load_features(paths, need_x=False)
        n_true = meta.groupby("group_id").is_true.sum()
        if len(n_true) != len(plan) or not (n_true == 1).all():
            raise RuntimeError("features: the chunks on disk do not hold every planned group with one true candidate each")
        util.log(f"features: complete, {len(meta):,} pair rows in {len(n_true):,} groups")
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m experiments features", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="YAML merged over experiments/default.yaml")
    ap.add_argument("--workers", type=int, default=None, help="processes (default: workers.features; see doctor)")
    ap.add_argument("--fresh", action="store_true", help="delete existing chunks and rebuild")
    ap.add_argument("--limit-chunks", type=int, default=None, help="build only this many missing chunks (timing runs)")
    args = ap.parse_args(argv)
    run(cfgmod.load(args.config), args.workers, args.fresh, args.limit_chunks)
    return 0
