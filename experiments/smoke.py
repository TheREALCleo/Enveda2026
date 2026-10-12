"""Stage 11: every stage end to end at toy scale, on whatever builds are installed.

    python -m experiments smoke [--config FILE] [--work DIR] [--fresh] [--keep-going]

It exists so that a code-path failure shows up in minutes, not three hours into a run. It

1. cuts a toy training file from the real train.parquet (about 100 query structures of every stratum,
   the training structures in their mass windows, a random background; a few tens of thousands of
   rows) and a list of the development-sample structures, under <work>/raw;
2. runs each stage as its own process with experiments/smoke.yaml, exactly as the runbook does:
   doctor --quick, keys, split, pools (the first 2.5 M lines of PubChem and 150 k rows of COCONUT),
   library, features, features again (must find nothing to do), train with all three models, train
   --final, the primary model once more with the development sample train-only (cross-validation
   and --final), evaluate, evaluate --final, ablate --plan --quick, ablate --quick, report;
3. checks the result end to end: folds disjoint by metric key and no development-sample molecule in
   the holdout; one true candidate per pool; features from the memory-mapped library equal features
   from an in-memory copy and equal what is on disk; features unchanged when the truth flag is moved
   to another candidate (no column reads the label); MRR@25 recomputed from SMILES strings by the
   notebook-style scorer equals the harness's own; the development-sample molecules are scored, appear
   only in the strata np_dev and e180_dev, and the clean panels count clean molecules only; and the
   final-holdout scores are the same whether the development sample is scored or only trained on.

Nothing it prints is a result: the models are tiny and the pools come from a slice of PubChem.
Default work directory: data/experiments/smoke (git-ignored, about 0.3 GB). Measured on a 4-core
laptop: just under 4 minutes; about 11 minutes with `--toy n_background=24000
max_rows_per_structure_and_library=10 --work data/experiments/smoke_big`, which builds a 185 k-row
reference library and is the run the cost estimates in the other modules were scaled from.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from experiments import config as cfgmod
from experiments import util

LIGHT = ["ingest_lib", "normalized_smiles", "inchikey14", "molecular_formula", "adduct", "instrument_type"]


def build_toy_raw(real_cfg, toy_raw: Path, scfg: dict, seed: int) -> dict:
    """A small train.parquet with the real schema, and the development-sample key list."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from experiments.split import NP_SOURCE, dev_sample_keys
    from features.common import chem
    from features.tools import build_sample as bs
    paths = cfgmod.Paths(real_cfg)
    toy_raw.mkdir(parents=True, exist_ok=True)
    light = pq.read_table(paths.train, columns=LIGHT).to_pandas()
    light["row_id"] = np.arange(len(light), dtype=np.int64)
    dev, dev_source = dev_sample_keys(paths, light)
    rng = np.random.default_rng(seed)
    formula = light.groupby("inchikey14", sort=True).molecular_formula.first()
    mass = formula.map(bs._mass)
    n_libs = light.groupby("inchikey14").ingest_lib.nunique()
    q = light[light.instrument_type.eq("timsTOF") & light.adduct.isin(chem.TEST_ADDUCTS)]
    q = q[q.inchikey14.map(mass).between(*bs.TEST_MASS_RANGE)]
    np_keys = np.sort(q.loc[q.ingest_lib.eq(NP_SOURCE), "inchikey14"].unique())
    e_keys = np.sort(q.loc[q.ingest_lib.eq("enveda-180"), "inchikey14"].unique())
    is_dev = lambda keys: np.isin(keys, list(dev))
    xref = n_libs.reindex(e_keys).to_numpy() > 1

    def pick(pool, n):
        return list(rng.choice(pool, size=min(int(n), len(pool)), replace=False)) if len(pool) else []

    chosen = (pick(np_keys[~is_dev(np_keys)], scfg["n_np_clean"]) + pick(np_keys[is_dev(np_keys)], scfg["n_np_dev"])
              + pick(e_keys[~is_dev(e_keys) & xref], scfg["n_e180_xref"]) + pick(e_keys[~is_dev(e_keys) & ~xref], scfg["n_e180"])
              + pick(e_keys[is_dev(e_keys)], scfg["n_e180_dev"]))
    by_mass = mass.dropna().sort_values()
    values, index = by_mass.to_numpy(), by_mass.index.to_numpy()
    near = set()
    for key in chosen:
        m = mass[key]
        lo, hi = np.searchsorted(values, [m * (1 - scfg["window_ppm"] * 1e-6), m * (1 + scfg["window_ppm"] * 1e-6)])
        window = index[lo:hi]
        near |= set(pick(window[window != key], scfg["max_candidates_per_query"]))
    rest = np.setdiff1d(index, np.array(sorted(set(chosen) | near), dtype=object))
    background = set(pick(rest, scfg["n_background"]))
    capped = light[light.inchikey14.isin((near | background) - set(chosen))]
    capped = capped.iloc[rng.permutation(len(capped))]
    capped = capped[capped.groupby(["inchikey14", "ingest_lib"]).cumcount() < int(scfg["max_rows_per_structure_and_library"])]
    rows = np.sort(np.concatenate([light.loc[light.inchikey14.isin(chosen), "row_id"].to_numpy(), capped.row_id.to_numpy()]))

    pf = pq.ParquetFile(str(paths.train))
    writer, offset = None, 0
    prog = util.Progress(pf.metadata.num_row_groups, "smoke: cutting the toy training file", "row groups", every=10.0)
    for rg in range(pf.metadata.num_row_groups):
        n = pf.metadata.row_group(rg).num_rows
        lo, hi = np.searchsorted(rows, [offset, offset + n])
        if hi > lo:
            tbl = pf.read_row_group(rg).take(pa.array(rows[lo:hi] - offset))
            writer = writer or pq.ParquetWriter(str(toy_raw / "train.parquet"), tbl.schema)
            writer.write_table(tbl)
        offset += n
        prog.update()
    writer.close()
    pd.DataFrame({"inchikey14": sorted(dev)}).to_parquet(toy_raw / "dev_sample_labels.parquet", index=False)
    info = {"rows": int(len(rows)), "query_structures": len(chosen), "window_structures": len(near), "background": len(background),
            "dev_sample_source": dev_source, "source_train": str(paths.train)}
    util.write_json(toy_raw / "toy.json", info)
    util.log(f"smoke: toy training file with {info['rows']:,} rows, {len(chosen)} intended query structures, "
             f"{len(near)} window structures, {len(background)} background structures")
    return info


# ----------------------------------------------------------------------------- end-to-end checks
def _same(a: pd.DataFrame, b: pd.DataFrame, cols) -> bool:
    x, y = a[cols].to_numpy(np.float32), b[cols].to_numpy(np.float32)
    return x.shape == y.shape and bool(np.array_equal(x, y, equal_nan=True))


def check_run(cfg) -> list:
    """Checks on the finished toy run. Returns [(name, passed, detail)]."""
    from experiments import features as feat
    from experiments.evaluate import load_pred, per_group, seed_columns
    from experiments.library import load_priors, load_store
    from experiments.metric import score_submission
    from experiments.pools import check_pools, load_pools
    from experiments.priors import HidingPriors
    from experiments.split import check_split, is_dev_stratum, load_split
    from features.tools.build_features import tolerance
    paths = cfgmod.Paths(cfg)
    dev_mode = cfg["split"].get("dev_sample", "score_flagged")
    out = []

    def check(name, fn):
        try:
            ok, detail = fn()
        except Exception as exc:  # noqa: BLE001
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        out.append((name, bool(ok), detail))
        util.log(f"smoke check: {'PASS' if ok else 'FAIL'} {name}: {detail}")

    mols, queries = load_split(paths)
    pools, stats = load_pools(paths)

    def folds():
        check_split(mols, dev_mode)
        dev = mols[mols.dev_sample]
        ok = not (dev.fold == 0).any() and (dev_mode != "score_flagged" or (dev.fold >= 1).all())
        return ok, (f"{mols.metric_key.nunique()} structures in folds {sorted(int(f) for f in mols.fold.unique())}; "
                    f"{len(dev)} development-sample molecules ({dev_mode}): {int((dev.fold >= 1).sum())} in folds 1..K, "
                    f"{int((dev.fold < 0).sum())} train-only, {int((dev.fold == 0).sum())} in the holdout; "
                    f"{int((~mols.dev_sample & (mols.fold >= 0)).sum())} clean molecules evaluated")
    check("folds are disjoint by metric key and no development-sample molecule is in the holdout", folds)

    def pool_truth():
        check_pools(pools, mols)
        return True, f"{len(pools):,} candidates, one true candidate in each of {pools.molecule_id.nunique()} pools"
    check("the truth is in every pool exactly once after deduplication", pool_truth)

    meta, x, names = feat.load_features(paths)
    plan = feat.plan_groups(mols, list(cfg["features"]["regimes"]), int(cfg["features"]["chunk_groups"]))
    part = plan[plan.chunk == 0].head(6)
    key_fold = mols.groupby("metric_key").fold.first()
    key_dev = mols.groupby("metric_key").dev_sample.first()
    pool_cols = pools.assign(cand_fold=pools.cand_key.map(key_fold).fillna(-9).astype(np.int8),
                             cand_dev=pools.cand_key.map(key_dev).fillna(False).astype(bool),
                             truth_in_window=pools.molecule_id.map(stats.set_index("molecule_id").truth_in_window).astype(bool))
    ids = part.molecule_id.unique()
    spectra, pool = queries[queries.molecule_id.isin(ids)], pool_cols[pool_cols.molecule_id.isin(ids)]
    eo = float(util.read_json(paths.work / "features" / "meta.json")["electron_offset"]["used"])
    tol, _ = tolerance(float(cfg["tolerance"]["fragment_ppm"]), float(cfg["tolerance"]["fragment_abs"]), "")
    store = paths.work / "library" / "store"
    hp = HidingPriors(*load_priors(paths.work / "library")) if cfg["features"]["priors"] else None
    groups = part.to_dict("records")
    built = {}

    def mmap_equal():
        built["mmap"], _ = feat.compute_groups(groups, spectra, pool, load_store(store, mmap=True), hp, tol, eo)
        built["ram"], _ = feat.compute_groups(groups, spectra, pool, load_store(store, mmap=False), hp, tol, eo)
        disk = pd.concat([meta, pd.DataFrame(x, columns=names)], axis=1)
        disk = disk[disk.group_id.isin(part.group_id)].reset_index(drop=True)
        a = built["mmap"].sort_values(["group_id", "cand_key"]).reset_index(drop=True)
        d = disk.sort_values(["group_id", "cand_key"]).reset_index(drop=True)
        ok = _same(built["mmap"], built["ram"], names) and _same(a, d, names)
        return ok, f"{len(a)} pair rows x {len(names)} features: mapped == in-memory == on disk"
    check("features from the memory-mapped library equal the in-memory library and the stored chunk", mmap_equal)

    def label_blind():
        moved = pool.copy()
        flags = moved.is_true.to_numpy().copy()
        for idx in moved.groupby("molecule_id").indices.values():
            flags[idx] = np.roll(flags[idx], 1)
        moved["is_true"] = flags
        moved["same_formula"] = ~moved.same_formula
        other, _ = feat.compute_groups(groups, spectra, moved, load_store(store, mmap=True), hp, tol, eo)
        return _same(built["mmap"], other, names), "truth flag moved to another candidate, same exclusion map: identical features"
    check("no feature column is computed from the label", label_blind)

    def official():
        pred = load_pred(paths, "full-xgb")
        seeds = seed_columns(pred)
        # src_smiles is the string whose metric key is cand_key: it is what a submission would carry
        m = meta.merge(pred, on=["group_id", "cand_key"]).merge(
            pools[["molecule_id", "cand_key", "src_smiles"]].rename(columns={"src_smiles": "smiles"}),
            on=["molecule_id", "cand_key"])
        m["score"] = m[seeds].mean(axis=1)
        take = m.group_id.drop_duplicates().head(40)
        m = m[m.group_id.isin(take)].sort_values(["group_id", "score", "cand_key"], ascending=[True, False, True], kind="stable")
        top = m[m.groupby("group_id").cumcount() < 25]
        submission = top.groupby("group_id").smiles.agg(";".join).to_dict()
        truth = mols.set_index("molecule_id").smiles
        solution = {g: truth[g.split("|")[0]] for g in submission}
        mrr_official, _ = score_submission(solution, submission)
        rank = m.groupby("group_id").cumcount() + 1
        rr = (1.0 / rank[m.is_true.to_numpy()]).where(rank[m.is_true.to_numpy()] <= 25, 0.0)
        mine = float(rr.mean())
        return abs(mrr_official - mine) < 1e-9, (f"{len(submission)} groups: scorer on SMILES strings {mrr_official:.6f}, "
                                                 f"harness on keys {mine:.6f}")
    check("MRR@25 from SMILES through the notebook-style scorer equals the harness's own", official)

    def dev_apart():
        pg = pd.read_parquet(paths.work / "eval" / "full-xgb" / "per_group.parquet")
        summary = pd.read_csv(paths.work / "eval" / "full-xgb" / "summary.csv", keep_default_na=False)
        dev = pg.stratum.map(is_dev_stratum)
        n_all = summary[summary.stratum == "all"].set_index("regime").n_molecules.astype(int)
        clean_ok = all(int(n_all[r]) == int(((pg.regime == r) & ~dev).sum()) for r in n_all.index)
        dev_rows = summary[summary.stratum.map(is_dev_stratum)]
        noted = (dev_rows.stratum_note != "").all() and (summary[~summary.stratum.map(is_dev_stratum)].stratum_note == "").all()
        scored = set(pg[dev].molecule_id) == set(mols[mols.dev_sample & (mols.fold >= 1)].molecule_id)
        ablation = pd.read_csv(paths.work / "ablate" / "xgb" / "add_one_quick.csv")
        worded = not ablation[ablation.stratum.map(is_dev_stratum)].verdict.str.contains("helps").any()
        return bool(dev.any() and clean_ok and noted and scored and worded and len(dev_rows)), (
            f"{int(dev.sum())} development-sample groups scored, in strata {sorted(set(pg[dev].stratum))} only; "
            f"'all' counts {n_all.to_dict()} clean groups; {len(dev_rows)} flagged summary rows carry the reason; "
            "no flagged ablation row says 'helps'")
    if dev_mode == "score_flagged":
        check("development-sample molecules are scored apart and never pooled into the clean strata", dev_apart)

    def final_same():
        a = pd.read_parquet(paths.work / "models" / "full-xgb" / "pred_final.parquet")
        b = pd.read_parquet(paths.work / "models" / "full-xgb-devtrainonly" / "pred_final.parquet")
        same_rows = a[["group_id", "cand_key"]].equals(b[["group_id", "cand_key"]])
        cols = seed_columns(a)
        diff = float(np.abs(a[cols].to_numpy() - b[cols].to_numpy()).max()) if same_rows else float("nan")
        clean = meta[~meta.stratum.map(is_dev_stratum)]
        holdout_clean = not meta[(meta.fold == 0)].stratum.map(is_dev_stratum).any() and len(a) == int((clean.fold == 0).sum())
        cmp_file = paths.work / "eval" / "compare__full-xgb-devtrainonly__vs__full-xgb.csv"
        note = ""
        if cmp_file.exists():
            c = pd.read_csv(cmp_file)
            row = c[(c.regime == "class2") & (c.stratum == "all")].iloc[0]
            note = (f"; cross-validated clean numbers differ between the modes, as expected: train-only minus scored "
                    f"{row.delta:+.4f} [{row.ci_lo:+.4f}, {row.ci_hi:+.4f}] on class2/all in this toy (n={int(row.n_molecules)})")
        return bool(same_rows and diff <= 1e-6 and holdout_clean), (
            f"{len(a):,} holdout rows, largest score difference {diff:.2e}{note}")
    if dev_mode == "score_flagged":
        check("final-holdout scores are the same whether the development sample is scored or only trained on", final_same)

    def resumed():
        info = util.read_json(paths.work / "features" / "stage.json")
        return "this_run" not in info, "the second features run found every chunk on disk and built nothing"
    check("the features stage resumes without redoing finished chunks", resumed)

    def report_exists():
        f = paths.work / "report" / "report.html"
        return f.exists() and f.stat().st_size > 5000, f"{f} ({f.stat().st_size:,} bytes)"
    check("the report was written", report_exists)
    return out


def run(real_cfg, work: Path, fresh: bool = False, keep_going: bool = False, toy: dict | None = None) -> int:
    t_all = time.time()
    overrides = yaml.safe_load(cfgmod.SMOKE_YAML.read_text(encoding="utf-8"))
    scfg = dict(overrides.pop("smoke"), **(toy or {}))
    real = cfgmod.Paths(real_cfg)
    raw, run_dir = work / "raw", work / "run"
    if fresh and work.exists():
        import shutil
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    if not (raw / "train.parquet").exists() or not (raw / "toy.json").exists():
        build_toy_raw(real_cfg, raw, scfg, int(real_cfg["seed"]))
    overrides = cfgmod.deep_merge(overrides, {
        "smoke_source_raw": str(real.raw),
        "paths": {"work": str(run_dir), "raw": str(raw), "pubchem": str(real.pubchem), "coconut": str(real.coconut),
                  "cand_db": str(work / "cand_db"), "dev_sample_labels": str(raw / "dev_sample_labels.parquet")}})
    cfg_path = work / "smoke_config.yaml"
    cfg_path.write_text(yaml.safe_dump(overrides, sort_keys=False), encoding="utf-8")
    only = ["--dev-sample", "train_only", "--name", "full-xgb-devtrainonly"]     # the same table, development sample train-only
    steps = [("doctor", ["--quick"]), ("keys", []), ("split", []), ("pools", []), ("library", []), ("features", []),
             ("features", []), ("train", []), ("train", ["--model", "lgb"]), ("train", ["--model", "hgb"]),
             ("train", ["--final"]), ("train", only), ("train", only + ["--final"]),
             ("evaluate", []), ("evaluate", ["--final", "--exp", "full-xgb"]),
             ("ablate", ["--plan", "--quick"]), ("ablate", ["--quick"]), ("report", [])]
    timings, failed = [], []
    for stage, extra in steps:
        cmd = [sys.executable, "-m", "experiments", stage, "--config", str(cfg_path), *extra]
        util.log(f"smoke: >>> python -m experiments {stage} {' '.join(extra)}")
        t0 = time.time()
        code = subprocess.run(cmd, cwd=str(cfgmod.REPO_ROOT)).returncode
        timings.append({"stage": " ".join([stage, *extra]), "seconds": round(time.time() - t0, 1), "exit_code": code})
        if code != 0:
            failed.append(stage)
            util.log(f"smoke: stage '{stage}' exited with code {code}")
            if not (keep_going or stage == "doctor"):
                break
    checks = []
    if not [f for f in failed if f != "doctor"]:
        checks = check_run(cfgmod.load(cfg_path))
    ok = not [f for f in failed if f != "doctor"] and all(c[1] for c in checks) and bool(checks)
    util.log("smoke: stage timings")
    for t in timings:
        util.log(f"    {t['stage']:38s} {util.fmt_seconds(t['seconds']):>8s}  exit {t['exit_code']}")
    for name, passed, detail in checks:
        util.log(f"    {'PASS' if passed else 'FAIL'}  {name}")
    if "doctor" in failed:
        util.log("smoke: doctor reported a FAIL (see its lines above); the other stages still ran")
    util.write_json(work / "smoke_summary.json", {"ok": ok, "timings": timings, "seconds": round(time.time() - t_all, 1),
                                                  "checks": [{"check": c[0], "passed": c[1], "detail": c[2]} for c in checks],
                                                  "failed_stages": failed, "env": util.basic_env()})
    util.log(f"smoke: {'ALL PASSED' if ok else 'FAILED'} in {util.fmt_seconds(time.time() - t_all)}; outputs under {work}")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m experiments smoke", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="your run config: only its paths to the real data are used")
    ap.add_argument("--work", default=None, help="directory for the toy run (default: data/experiments/smoke)")
    ap.add_argument("--fresh", action="store_true", help="delete the toy directory first")
    ap.add_argument("--keep-going", action="store_true", help="run later stages even after one fails")
    ap.add_argument("--toy", nargs="*", default=[], metavar="KEY=NUMBER",
                    help="override entries of the smoke: section of smoke.yaml, e.g. n_background=20000 for a larger "
                         "reference library when timing (use another --work directory)")
    args = ap.parse_args(argv)
    cfg = cfgmod.load(args.config)
    toy = {k: (float(v) if "." in v else int(v)) for k, v in (item.split("=", 1) for item in args.toy)}
    work = Path(args.work) if args.work else cfgmod.REPO_ROOT / "data" / "experiments" / "smoke"
    return run(cfg, work if work.is_absolute() else cfgmod.REPO_ROOT / work, args.fresh, args.keep_going, toy)
