"""Part 1(a): does every stage of a finished run hold what its stage.json says it holds?

    python -I experiments/analysis/integrity.py --work <run>/experiments/main --zip <experiments.zip> --out <dir>

Checks, without extracting anything the run does not already have on disk:

- sizes: every file in the archive, totals per stage; each .npy header (read from the archive stream)
  against the member's size, so a truncated array is caught even when it was never extracted;
- stage claims: row and group counts in keys, split, pools, library, features, train, ablate against
  the files they describe;
- feature table: columns equal to the ledger's 426 ranker features in build order, float32, one truth
  per group, groups contiguous, regimes as claimed;
- predictions: for every model, every cross-validation row scored by every seed it claims, parts on
  disk matching the rows of their fold, and the stored per-molecule table and ablation deltas
  recomputed from the predictions;
- versions: data hashes against data-manifest.json, the stored config against this branch's
  default.yaml, the model signatures and ablation feature lists against this branch's code.
"""
from __future__ import annotations

import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.analysis.common import REPO, Timer, load_meta, parser, write_json  # noqa: E402


def npy_header(stream):
    from numpy.lib import format as fmt
    major, minor = fmt.read_magic(stream)
    read = fmt.read_array_header_1_0 if major == 1 else fmt.read_array_header_2_0
    shape, fortran, dtype = read(stream)
    return shape, dtype, stream.tell()


def zip_checks(zpath: Path) -> dict:
    z = zipfile.ZipFile(zpath)
    infos = [i for i in z.infolist() if not i.is_dir()]
    by_stage = defaultdict(lambda: [0, 0])
    npy_bad, npy_n = [], 0
    for i in infos:
        parts = i.filename.split("/")
        key = "/".join(parts[:3]) if parts[1] in ("main", "smoke") else "/".join(parts[:3])
        by_stage[key][0] += 1
        by_stage[key][1] += i.file_size
        if i.filename.endswith(".npy"):
            npy_n += 1
            with z.open(i) as f:
                shape, dtype, hlen = npy_header(f)
            want = hlen + int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
            if want != i.file_size:
                npy_bad.append({"file": i.filename, "size": i.file_size, "header_says": want, "shape": shape, "dtype": str(dtype)})
    crc_note = "CRC not re-read here (the extraction step reads and checks every extracted member)"
    lib_store = sum(i.file_size for i in infos if "/main/library/store/" in i.filename)
    return {"files": len(infos), "bytes": sum(i.file_size for i in infos),
            "by_stage": {k: {"files": v[0], "bytes": v[1]} for k, v in sorted(by_stage.items())},
            "npy_checked": npy_n, "npy_size_mismatches": npy_bad, "library_store_bytes_in_zip": lib_store,
            "note": crc_note}


def check(results: list, name: str, ok: bool, claimed=None, found=None, note: str = "") -> None:
    results.append({"check": name, "ok": bool(ok), "claimed": claimed, "found": found, "note": note})
    print(f"  {'OK ' if ok else 'BAD'} {name}: claimed {claimed!r}, found {found!r}{' (' + note + ')' if note else ''}", flush=True)


def main() -> int:
    ap = parser(__doc__)
    ap.add_argument("--zip", required=True)
    args = ap.parse_args()
    work, out, log = Path(args.work), Path(args.out), Timer()
    res: list = []
    stage = {s: json.loads((work / s / "stage.json").read_text()) for s in
             ("keys", "split", "pools", "library", "features", "train", "eval", "ablate", "report")}

    log("archive: sizes and .npy headers (streamed, nothing extracted)")
    zc = zip_checks(Path(args.zip))
    check(res, "archive .npy headers agree with member sizes", not zc["npy_size_mismatches"], zc["npy_checked"],
          len(zc["npy_size_mismatches"]))
    check(res, "library/store bytes", stage["library"]["store_bytes"] == zc["library_store_bytes_in_zip"],
          stage["library"]["store_bytes"], zc["library_store_bytes_in_zip"])

    log("versions")
    manifest = json.loads((REPO / "data-manifest.json").read_text())
    env = json.loads((work / "env.json").read_text())
    for f, rec in env["data"].items():
        want = (manifest["files"].get(f) or {}).get("sha256")
        if want:
            check(res, f"data {f} sha256 vs data-manifest.json", rec["sha256"] == want, want[:16], rec["sha256"][:16])
    check(res, "code version recorded", bool(env.get("git", {}).get("commit")), "a git commit", env.get("git"),
          "the laptop copy was not a git checkout; versions below are checked through hashes instead")
    from experiments import config as cfgmod
    branch_cfg = cfgmod.load(None)
    hashes = {s: st.get("config_hash") for s, st in stage.items()}
    check(res, "config_hash of this branch's default.yaml equals every stage's", set(hashes.values()) == {cfgmod.config_hash(branch_cfg)},
          sorted(set(hashes.values())), cfgmod.config_hash(branch_cfg),
          "stage.json stores only the hash; equality means the run used default.yaml unchanged (workers passed on the command line)")

    log("keys, split, pools, library")
    tk = pd.read_parquet(work / "keys" / "train_keys.parquet", columns=["metric_key"])
    check(res, "keys: SMILES keyed", len(tk) == stage["keys"]["n_smiles"], stage["keys"]["n_smiles"], len(tk))
    check(res, "keys: distinct metric keys", tk.metric_key.nunique() == stage["keys"]["n_metric_keys"],
          stage["keys"]["n_metric_keys"], int(tk.metric_key.nunique()))
    mols = pd.read_parquet(work / "split" / "molecules.parquet")
    q = pd.read_parquet(work / "split" / "query_rows.parquet")
    check(res, "split: molecules", len(mols) == stage["split"]["molecules"], stage["split"]["molecules"], len(mols))
    check(res, "split: query spectra", len(q) == stage["split"]["spectra"], stage["split"]["spectra"], len(q))
    check(res, "split: one fold per metric key", mols.groupby("metric_key").fold.nunique().max() == 1, 1,
          int(mols.groupby("metric_key").fold.nunique().max()))
    check(res, "split: metric keys unique across molecules", mols.metric_key.is_unique, True, bool(mols.metric_key.is_unique))
    got = {s: {str(k): int(v) for k, v in g.fold.value_counts().sort_index().items()} for s, g in mols.groupby("stratum")}
    claim = {s: {k: v for k, v in d.items() if v} for s, d in stage["split"]["by_stratum_and_fold"].items()}
    check(res, "split: molecules by stratum and fold", got == claim, claim, got)
    sp = q.groupby("molecule_id").size()
    check(res, "split: every molecule has spectra", set(sp.index) == set(mols.molecule_id), len(mols), len(sp))
    pools = pd.read_parquet(work / "pools" / "pools.parquet", columns=["molecule_id", "cand_key", "tier", "is_true"])
    ps = pd.read_parquet(work / "pools" / "pool_stats.parquet")
    check(res, "pools: candidate rows", len(pools) == stage["pools"]["pairs"], stage["pools"]["pairs"], len(pools))
    check(res, "pools: one truth per pool", (pools.groupby("molecule_id").is_true.sum() == 1).all(), True,
          bool((pools.groupby("molecule_id").is_true.sum() == 1).all()))
    check(res, "pools: no duplicate key in a pool", not pools.duplicated(["molecule_id", "cand_key"]).any(), True,
          not bool(pools.duplicated(["molecule_id", "cand_key"]).any()))
    dec = pools[~pools.is_true].tier.value_counts().to_dict()
    check(res, "pools: decoys by tier", dec == stage["pools"]["decoys_by_tier"], stage["pools"]["decoys_by_tier"], dec)
    check(res, "pools: pool_stats rows", len(ps) == stage["pools"]["molecules"], stage["pools"]["molecules"], len(ps))
    check(res, "pools: truth in window for every molecule", bool(ps.truth_in_window.all()), 1.0, float(ps.truth_in_window.mean()))
    lib = stage["library"]
    check(res, "library: rows equal train.parquet rows", lib["n_rows"] == manifest["files"]["train.parquet"]["rows"],
          manifest["files"]["train.parquet"]["rows"], lib["n_rows"])
    check(res, "library: rows by source add up", sum(lib["rows_by_source"].values()) == lib["n_rows"], lib["n_rows"],
          sum(lib["rows_by_source"].values()))
    check(res, "library: structures equal distinct metric keys", lib["n_struct"] == stage["keys"]["n_metric_keys"],
          stage["keys"]["n_metric_keys"], lib["n_struct"])

    log("feature table (metadata columns of 476 chunks)")
    import pyarrow.parquet as pq
    from experiments.features import META, feature_names
    files = sorted((work / "features" / "chunks").glob("part-*.parquet"))
    fmeta = json.loads((work / "features" / "meta.json").read_text())
    check(res, "features: chunk files", len(files) == stage["features"]["chunks"], stage["features"]["chunks"], len(files))
    names = feature_names()
    bad_cols, bad_types = [], []
    for f in files:
        sch = pq.ParquetFile(f).schema_arrow
        if sch.names != META + names:
            bad_cols.append(f.name)
        if any(str(sch.field(n).type) != "float" for n in names):
            bad_types.append(f.name)
    check(res, "features: columns are META + this branch's 426 ranker features, in order", not bad_cols, 0, len(bad_cols))
    check(res, "features: stored feature_names equal this branch's", fmeta.get("feature_names") == names, len(names),
          len(fmeta.get("feature_names") or []))
    check(res, "features: every feature column float32", not bad_types, 0, len(bad_types))
    meta = load_meta(work, out)
    check(res, "features: pair rows", len(meta) == stage["features"]["pairs"], stage["features"]["pairs"], len(meta))
    g = meta.groupby("group_id", sort=False)
    check(res, "features: groups", g.ngroups == stage["features"]["groups"], stage["features"]["groups"], g.ngroups)
    byreg = meta.drop_duplicates("group_id").regime.value_counts().to_dict()
    check(res, "features: groups by regime", byreg == stage["features"]["groups_by_regime"], stage["features"]["groups_by_regime"], byreg)
    check(res, "features: one truth per group", bool((g.is_true.sum() == 1).all()), True, bool((g.is_true.sum() == 1).all()))
    codes = pd.factorize(meta.group_id)[0]
    contiguous = (np.diff(codes) >= 0).all() and len(np.unique(codes[np.r_[True, np.diff(codes) != 0]])) == codes.max() + 1
    check(res, "features: rows of a group contiguous", bool(contiguous), True, bool(contiguous))
    c2 = meta[meta.regime == "class2"]
    pkey = pools.molecule_id + "|" + pools.cand_key
    check(res, "features: class2 rows are exactly the pools", set(c2.molecule_id + "|" + c2.cand_key) == set(pkey),
          len(pools), len(c2))
    check(res, "features: class2 truth never has a visible reference spectrum",
          int(c2[c2.is_true].has_ref.sum()) == 0, 0, int(c2[c2.is_true].has_ref.sum()))
    c1 = meta[meta.regime == "class1_strict"]
    check(res, "features: class1_strict truth always has a visible reference spectrum",
          bool(c1[c1.is_true].has_ref.all()), 1.0, float(c1[c1.is_true].has_ref.mean()))

    log("predictions of every model")
    cv = meta.fold.to_numpy() >= 1
    n_cv_rows = int(cv.sum())
    cv_groups = meta[cv].group_id.nunique()
    cv_mols = meta[cv].molecule_id.nunique()
    hold_mols = meta[meta.fold == 0].molecule_id.nunique()
    check(res, "out-of-fold coverage: molecules scored + holdout = all molecules", cv_mols + hold_mols == len(mols),
          len(mols), {"scored_out_of_fold": cv_mols, "final_holdout_not_scored_by_design": hold_mols})
    from experiments import sets
    from experiments.ablate import build_plan
    from experiments.train import signature
    plan = build_plan(branch_cfg, "xgb", ["add_one", "leave_one_out", "cumulative", "views"], ["families", "cross"])
    planned = {}
    for p in plan.values():
        planned.update(p["experiments"])
    model_dirs = sorted(d for d in (work / "models").iterdir() if d.is_dir())
    check(res, "models: experiments on disk equal the ablation plan", {d.name for d in model_dirs} == set(planned),
          len(planned), len(model_dirs), "plan rebuilt with this branch's sets.py and default.yaml")
    fold_rows = {k: int((meta.fold == k).sum()) for k in range(1, 6)}
    stub = type("D", (), {"plan_id": stage["features"]["plan_id"]})()
    model_rows = []
    for d in model_dirs:
        info = json.loads((d / "info.json").read_text())
        feats, views = planned.get(d.name, (None, None))
        pred = pd.read_parquet(d / "pred.parquet")
        seeds = sorted(int(c[1:]) for c in pred.columns if re.fullmatch(r"s\d+", c))
        parts = sorted((d / "parts").glob("cv_f*_s*.npy"))
        bad_parts = []
        for p in parts:
            m = re.fullmatch(r"cv_f(\d+)_s(\d+)\.npy", p.name)
            arr = np.load(p, mmap_mode="r")
            if arr.shape != (fold_rows[int(m.group(1))],) or not np.isfinite(arr).all():
                bad_parts.append(p.name)
        n_nan = int(pred[[f"s{s}" for s in seeds]].isna().sum().sum())
        sig_ok = None
        if feats is not None:
            from experiments.train import view_columns
            vc, vu = view_columns(feats, views)
            cols = list(feats) + [f"{c}__{v}" for c in vc for v in vu]
            sig_ok = signature(branch_cfg, "xgb", cols, views, stub, "score_flagged") == info.get("signature")
        fits = pd.DataFrame(info["fits"].values())
        model_rows.append({
            "model": d.name, "n_features": len(info["features"]), "features_match_plan": feats is not None and sorted(info["features"]) == sorted(feats),
            "signature_matches_branch_code": sig_ok, "seeds": "|".join(map(str, seeds)), "n_parts": len(parts),
            "parts_expected": 5 * len(seeds), "bad_parts": len(bad_parts), "pred_rows": len(pred), "cv_rows": n_cv_rows,
            "nan_scores": n_nan, "fits_in_info": len(fits), "median_best_iter": float(fits.best_iter.median()),
            "min_best_iter": int(fits.best_iter.min()), "max_best_iter": int(fits.best_iter.max()),
            "fits_at_round_cap": int((fits.best_iter >= int(info["params"].get("rounds", 2000)) - 1).sum()),
            "devices": "|".join(sorted(fits.device.unique())), "train_seconds": float(fits.seconds.sum()),
            "es_mrr_median": float(fits.es_mrr.median())})
    mt = pd.DataFrame(model_rows)
    mt.to_csv(out / "integrity_models.csv", index=False)
    check(res, "models: features equal the plan for every experiment", bool(mt.features_match_plan.all()), len(mt),
          int(mt.features_match_plan.sum()))
    check(res, "models: signature recomputed with this branch's code", bool(mt.signature_matches_branch_code.all()), len(mt),
          int(mt.signature_matches_branch_code.fillna(False).sum()),
          "same xgb params, columns, weights, plan id and development-sample mode")
    check(res, "models: every part on disk, shaped like its fold, finite", bool((mt.n_parts == mt.parts_expected).all() and (mt.bad_parts == 0).all()),
          int(mt.parts_expected.sum()), int(mt.n_parts.sum()))
    check(res, "models: every cross-validation row scored, no NaN", bool((mt.pred_rows == n_cv_rows).all() and (mt.nan_scores == 0).all()),
          n_cv_rows, sorted(set(mt.pred_rows)))
    check(res, "models: fits recorded in info.json", int(mt.fits_in_info.sum()) == int(mt.n_parts.sum()),
          int(mt.n_parts.sum()), int(mt.fits_in_info.sum()))
    check(res, "ablate: fits", int(mt[mt.model != "full-xgb"].n_parts.sum()) + 15 == stage["ablate"]["counts"]["total_fits"],
          stage["ablate"]["counts"]["total_fits"], int(mt[mt.model != "full-xgb"].n_parts.sum()) + 15,
          "the 660 planned fits count the full model's three ablation seeds; the full model holds 25 fits")
    check(res, "models: no fit stopped at the 2,000-round cap", int(mt.fits_at_round_cap.sum()) == 0, 0, int(mt.fits_at_round_cap.sum()))
    devs = sorted(set("|".join(mt.devices).split("|")))
    check(res, "models: every fit trained on the GPU", all(d.startswith("cuda") for d in devs), "cuda", devs)

    log("stored evaluation and ablation tables recomputed from the predictions")
    from experiments.evaluate import compare, per_group
    from experiments.ablate import PROTOCOLS
    ecfg = branch_cfg["evaluate"]
    pg_store = pd.read_parquet(work / "eval" / "full-xgb" / "per_group.parquet").set_index("group_id")
    pg_new = per_group(meta, pd.read_parquet(work / "models" / "full-xgb" / "pred.parquet"), 25).set_index("group_id")
    diff = float(np.nanmax(np.abs(pg_store.rr - pg_new.rr.reindex(pg_store.index))))
    check(res, "eval: per-molecule RR of full-xgb recomputed", diff < 1e-9 and len(pg_store) == cv_groups, cv_groups,
          {"groups": len(pg_store), "max_abs_diff": diff})
    cache: dict = {}

    def pg(name):
        if name not in cache:
            p = pd.read_parquet(work / "models" / name / "pred.parquet")
            p = p[["group_id", "cand_key", "fold"] + [f"s{s}" for s in stage["ablate"]["seeds"]]]
            cache[name] = per_group(meta, p, 25)
        return cache[name]

    worst = 0.0
    n_cmp = 0
    for protocol in PROTOCOLS:
        stored = pd.read_csv(work / "ablate" / "xgb" / f"{protocol}.csv")
        for label, _, a, b in plan[protocol]["comparisons"]:
            t = compare(pg(a), pg(b), ecfg, int(branch_cfg["seed"]))
            s = stored[stored.set == label].set_index(["regime", "stratum"])
            t = t.set_index(["regime", "stratum"])
            worst = max(worst, float(np.nanmax(np.abs(s.delta - t.delta.reindex(s.index)))))
            n_cmp += 1
    check(res, "ablate: every stored delta recomputed from the predictions", worst < 1e-9, n_cmp, {"max_abs_diff": worst})

    summary = {"checks": res, "n_ok": sum(r["ok"] for r in res), "n_bad": sum(not r["ok"] for r in res), "zip": zc,
               "versions": {"train.parquet_sha256": env["data"]["train.parquet"]["sha256"], "config_hash": stage["train"]["config_hash"],
                            "split_id": stage["split"]["split_id"], "feature_plan_id": stage["features"]["plan_id"],
                            "git_commit": env.get("git", {}).get("commit"), "dependencies": env.get("versions"),
                            "gpu": env.get("gpu", {}).get("name"), "processor": env.get("processor")},
               "runtimes_s": {s: st.get("runtime_s") for s, st in stage.items()},
               "finished_utc": {s: st.get("finished_utc") for s, st in stage.items()}}
    write_json(out / "integrity.json", summary)
    log(f"integrity: {summary['n_ok']} checks OK, {summary['n_bad']} not OK; tables in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
