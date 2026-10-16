"""Does a replacement group beat the family it replaces? For the training laptop.

    python -I experiments/analysis/swap_test.py --work data\\experiments\\main --out data\\experiments\\main\\swap
        --extra f1_qa_v2=data\\experiments\\main\\extra\\f1_qa_v2 [--extra f2_qc_v2=...]
        [--large data\\experiments\\largepool --large-extra f1_qa_v2=data\\experiments\\largepool\\extra\\f1_qa_v2 ...]
        [--seeds 11 23 37] [--plan] [--cpu] [--config FILE]

Each `--extra name=dir` holds one parquet part per feature chunk (`part-XXXXXX.parquet`, the same names
as <work>/features/chunks), with columns group_id, cand_key and the new features, rows in chunk
order. The replaced family is read from the name: f1_qa_v2 replaces family f1_qa, f2_qc_v2 replaces
f2_qc. Rows are shuffled inside groups before training (experiments/ANALYSIS.md, "Why the add-one
models did not train"), so every comparison here is on the fixed harness.

Experiments (cross-fitted exactly as `train`: score fold k, stop early on the clean molecules of the
next fold, train on the rest; 3 seeds x 5 folds each; base = the 12 mass and isotope features):

    base, base + OLD, base + NEW                    for each new group
    full, full - OLD, full - OLD + NEW              for each new group
    full - F1 - F2, full - F1 - F2 + all new        when both F1 and F2 replacements are given
    full + all new                                  does the new work add next to everything

With --large, every fit also scores the larger-pool run's rows of the molecules in its scored fold
(that run copies this run's split, so molecules and folds are the same; see large_pool_prep.py).

Comparisons are paired over molecules, with 10,000 bootstrap resamples, a seed-aware interval and
Holm correction across all comparisons inside one (regime, panel). Panels: np (the 45 clean natural
products: decides), all (clean molecules), np_dev (tuned-on, flagged). The owner's stopping rule is
read out per new group in swap_verdict.csv: NEW beats OLD on np in add-one (base + NEW vs base + OLD)
and in remove-one (full - OLD + NEW vs full), and holds up in the larger-pool re-score.

Resumable: every (experiment, fold, seed) writes its scores as it finishes; a rerun trains only what
is missing. Estimated on the laptop (RTX 5070 Ti): 13 experiments x 15 fits; the run's full-width
fits took a median 50 s on the GPU and its narrow fits a few seconds, so about 2 to 2.5 hours for both
groups, 1.2 to 1.5 hours for one; peak memory about 10 GB (the feature matrix with the new columns,
one experiment's column subset, the binned matrices); disk under 300 MB. `--plan` prints the counts.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.analysis.common import Timer, Work, write_json  # noqa: E402

CLEAN = ("np", "e180_xref", "e180")
REPLACES = {"f1_qa_v2": "f1_qa", "f2_qc_v2": "f2_qc"}


def parse_extras(items) -> dict:
    out = {}
    for it in items or []:
        name, _, d = it.partition("=")
        if not d:
            raise SystemExit(f"--extra wants name=dir, got {it!r}")
        out[name] = Path(d)
    return out


def load_table(work: Path, extras: dict, seed: int, row_order: str):
    """(Data with the 426 features and every extra column, names per extra) for one work directory."""
    import pyarrow.parquet as pq
    from experiments.features import load_features
    from experiments.train import make_data, shuffle_within_groups
    meta, x0, names = load_features(Work(work))
    chunks = sorted((work / "features" / "chunks").glob("part-*.parquet"))
    extra_names, parts = {}, {}
    for name, d in extras.items():
        files = sorted(Path(d).glob("part-*.parquet"))
        if [f.name for f in files] != [f.name for f in chunks]:
            missing = sorted({f.name for f in chunks} - {f.name for f in files})
            raise SystemExit(f"{name}: {len(files)} parts in {d} for {len(chunks)} chunks (missing e.g. {missing[:3]})")
        cols = [c for c in pq.ParquetFile(files[0]).schema_arrow.names if c not in ("group_id", "cand_key")]
        clash = set(cols) & (set(names) | {c for v in extra_names.values() for c in v})
        if clash:
            raise SystemExit(f"{name}: column names already used: {sorted(clash)[:5]}")
        extra_names[name], parts[name] = cols, files
    total = len(names) + sum(len(v) for v in extra_names.values())
    x = np.empty((len(meta), total), dtype=np.float32)
    x[:, :len(names)] = x0
    del x0
    at = len(names)
    for name, files in parts.items():
        cols = extra_names[name]
        row = 0
        for f in files:
            t = pq.read_table(f, columns=["group_id", "cand_key"] + cols)
            n = t.num_rows
            gid = t.column("group_id").to_numpy(zero_copy_only=False)
            ck = t.column("cand_key").to_numpy(zero_copy_only=False)
            if not ((gid == meta.group_id.to_numpy()[row:row + n]).all() and (ck == meta.cand_key.to_numpy()[row:row + n]).all()):
                raise SystemExit(f"{name}: {f.name} rows do not match the feature chunk's (group_id, cand_key) order")
            for j, c in enumerate(cols):
                x[row:row + n, at + j] = t.column(c).to_numpy(zero_copy_only=False).astype(np.float32)
            row += n
        if row != len(meta):
            raise SystemExit(f"{name}: {row} rows for {len(meta)} feature rows")
        at += len(cols)
    all_names = names + [c for v in extra_names.values() for c in v]
    if row_order == "shuffled":
        meta, x = shuffle_within_groups(meta, x, seed)
    data = make_data(meta, x, all_names, "swap")
    data.row_order = row_order
    return data, names, extra_names


def experiments_for(extra_names: dict, base: list, fam: dict, full: list) -> dict:
    exps = {"base": base, "full": full}
    new_all = []
    for name, cols in extra_names.items():
        old = REPLACES.get(name)
        if old is None:
            raise SystemExit(f"{name}: unknown replacement; expected one of {sorted(REPLACES)}")
        exps[f"base+{old}"] = base + fam[old]
        exps[f"base+{name}"] = base + cols
        exps[f"full-{old}"] = [f for f in full if f not in set(fam[old])]
        exps[f"full-{old}+{name}"] = exps[f"full-{old}"] + cols
        new_all += cols
    if {"f1_qa_v2", "f2_qc_v2"} <= set(extra_names):
        rest = [f for f in full if f not in set(fam["f1_qa"]) | set(fam["f2_qc"])]
        exps["full-f1_qa-f2_qc"] = rest
        exps["full-f1_qa-f2_qc+new"] = rest + new_all
    exps["full+new"] = full + new_all
    return exps


def comparisons_for(extra_names: dict) -> list:
    """(label, kind, A, B): A minus B."""
    out = []
    for name in extra_names:
        old = REPLACES[name]
        out += [(f"add-one {old} (old)", "add_one", f"base+{old}", "base"),
                (f"add-one {name} (new)", "add_one", f"base+{name}", "base"),
                (f"add-one {name} vs {old}", "head_to_head", f"base+{name}", f"base+{old}"),
                (f"remove-one {old} (old)", "remove_one", "full", f"full-{old}"),
                (f"remove-one {name} (new, in place of {old})", "remove_one", f"full-{old}+{name}", f"full-{old}"),
                (f"swap: full-{old}+{name} vs full", "head_to_head", f"full-{old}+{name}", "full")]
    if {"f1_qa_v2", "f2_qc_v2"} <= set(extra_names):
        out += [("joint: both new in place of F1+F2, vs neither", "joint", "full-f1_qa-f2_qc+new", "full-f1_qa-f2_qc"),
                ("joint swap: both new in place of F1+F2, vs full", "head_to_head", "full-f1_qa-f2_qc+new", "full"),
                ("remove-one F1+F2 (old, jointly)", "joint", "full", "full-f1_qa-f2_qc")]
    out.append(("full + all new vs full", "add_on_top", "full+new", "full"))
    return out


def fit_all(data, large, large_fold_rows: dict, exps: dict, cfg, seeds, out: Path, device: str, threads: int, log) -> None:
    from experiments import rankers
    from experiments.split import base_stratum
    from experiments.train import cv_folds, dev_mode_of, es_fold_of, fold_rows, group_sizes
    tcfg = cfg["train"]
    folds = cv_folds(data)
    y = data.meta.is_true.to_numpy(np.float32)
    regime_w = (data.groups.regime.map(dict(tcfg["regime_weight"])).fillna(1.0)
                * data.groups.stratum.map(base_stratum).map(dict(tcfg.get("stratum_weight") or {})).fillna(1.0)).to_numpy(np.float32)
    params = dict(tcfg["xgb"])
    n_done = 0
    t_start = time.time()
    total = len(exps) * len(folds) * len(seeds)
    for name, feats in exps.items():
        idx = np.array([data.col[f] for f in feats])
        d = out / "models" / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "features.json").write_text(json.dumps(feats))
        for k in folds:
            todo = [s for s in seeds if not (d / f"cv_f{k}_s{s}.npy").exists()
                    or (large is not None and not (d / f"large_f{k}_s{s}.npy").exists())]
            if not todo:
                n_done += len(seeds)
                continue
            rows = fold_rows(data, k, es_fold_of(k, folds), bool(tcfg["drop_heldout_candidates"]), dev_mode=dev_mode_of(cfg))
            xtr = data.x[np.ix_(rows["train"], idx)]
            xes = data.x[np.ix_(rows["es"], idx)]
            gtr, ges = group_sizes(data.gcode[rows["train"]]), group_sizes(data.gcode[rows["es"]])
            wtr = regime_w[data.gcode[rows["train"]][np.concatenate(([0], np.cumsum(gtr)[:-1]))]]
            predict = [data.x[np.ix_(rows["test"], idx)]]
            if large is not None:
                predict.append(large.x[np.ix_(large_fold_rows[k], idx)])
            cache: dict = {}
            for s in todo:
                fit = rankers.fit_predict("xgb", params, xtr, y[rows["train"]], gtr, wtr, xes, y[rows["es"]], ges, predict,
                                          seed=int(s), threads=threads, device=device, log=log, cache=cache)
                np.save(d / f"cv_f{k}_s{s}.npy", fit.scores[0])
                if large is not None:
                    np.save(d / f"large_f{k}_s{s}.npy", fit.scores[1])
                info = {"best_iter": fit.best_iter, "es_mrr": fit.es_metric, "seconds": fit.seconds, "device": fit.device}
                (d / f"fit_f{k}_s{s}.json").write_text(json.dumps(info))
                n_done += 1
                rate = (time.time() - t_start) / max(n_done, 1)
                warn = " WARNING: stopped within two rounds" if fit.best_iter <= 2 else ""
                log(f"{name}: fold {k} seed {s}: {fit.best_iter} rounds, {fit.seconds:.0f} s on {fit.device}{warn} "
                    f"[{n_done}/{total}, about {(total - n_done) * rate / 60:.0f} min left]")
            n_done += len(seeds) - len(todo)
            del xtr, xes, predict, cache


def assemble(data, fold_of_row: np.ndarray, d: Path, prefix: str, seeds) -> pd.DataFrame:
    cols = {}
    scored = np.zeros(len(data.meta), bool)
    for s in seeds:
        v = np.full(len(data.meta), np.nan, np.float32)
        for f in sorted(d.glob(f"{prefix}_f*_s{s}.npy")):
            k = int(f.stem.split("_f")[1].split("_s")[0])
            rows = np.flatnonzero(fold_of_row == k)
            v[rows] = np.load(f)
            scored[rows] = True
        cols[f"s{s}"] = v
    pred = data.meta.loc[scored, ["group_id", "cand_key", "fold"]].reset_index(drop=True)
    for c, v in cols.items():
        pred[c] = v[scored]
    return pred


def compare_all(pgs: dict, comps: list, seeds, rng, n_boot: int, panels) -> pd.DataFrame:
    from experiments.analysis.contrib import boot, holm, p_two_sided, seed_boot
    rows = []
    for label, kind, a, b in comps:
        if a not in pgs or b not in pgs:
            continue
        j = pgs[a].merge(pgs[b], on="group_id", suffixes=("", "__b"))
        for regime in ("class2", "class1_strict"):
            for panel in panels:
                m = (j.regime == regime) & (j.stratum.isin(CLEAN) if panel == "all" else j.stratum == panel)
                part = j[m]
                if len(part) < 2:
                    continue
                dlt = (part.rr - part["rr__b"]).to_numpy()
                means = boot(dlt, n_boot, rng)
                w = part[[f"rr_s{s}" for s in seeds]].to_numpy()
                o = part[[f"rr_s{s}__b" for s in seeds]].to_numpy()
                sm = seed_boot(w, o, 2000, rng)
                rows.append({"comparison": label, "kind": kind, "a": a, "b": b, "regime": regime, "panel": panel,
                             "n_molecules": len(part), "mrr_a": part.rr.mean(), "mrr_b": part["rr__b"].mean(),
                             "delta": dlt.mean(), "ci_lo": np.quantile(means, 0.025), "ci_hi": np.quantile(means, 0.975),
                             "p": p_two_sided(means), "seed_ci_lo": np.quantile(sm, 0.025), "seed_ci_hi": np.quantile(sm, 0.975)})
    t = pd.DataFrame(rows)
    if len(t):
        t["p_holm"] = np.nan
        for _, idx in t.groupby(["regime", "panel"]).groups.items():
            t.loc[idx, "p_holm"] = holm(t.loc[idx, "p"].to_numpy())
    return t


def verdict(t: pd.DataFrame, tl: pd.DataFrame | None, extra_names) -> pd.DataFrame:
    def read(tab, label):
        x = tab[(tab.comparison == label) & (tab.regime == "class2") & (tab.panel == "np")] if tab is not None and len(tab) else []
        return x.iloc[0] if len(x) else None

    def word(r):
        if r is None:
            return "not run"
        if r.p_holm < 0.05:
            return "beats (Holm p < 0.05)" if r.delta > 0 else "loses (Holm p < 0.05)"
        return "ahead, not significant" if r.delta > 0 else ("behind, not significant" if r.delta < 0 else "tied")

    rows = []
    for name in extra_names:
        old = REPLACES[name]
        a = read(t, f"add-one {name} vs {old}")
        r = read(t, f"swap: full-{old}+{name} vs full")
        la = read(tl, f"add-one {name} vs {old}")
        lr = read(tl, f"swap: full-{old}+{name} vs full")
        rows.append({"new_group": name, "replaces": old,
                     "add_one_np_delta": None if a is None else a.delta, "add_one_np": word(a),
                     "remove_one_np_delta": None if r is None else r.delta, "remove_one_np": word(r),
                     "large_pool_add_one_np_delta": None if la is None else la.delta, "large_pool_add_one_np": word(la),
                     "large_pool_swap_np_delta": None if lr is None else lr.delta, "large_pool_swap_np": word(lr),
                     "owner_rule_met": all(x is not None and x.delta > 0 for x in (a, r)) and (tl is None or all(
                         x is not None and x.delta > 0 for x in (la, lr))),
                     "note": "owner_rule_met reads 'beats' as a positive point estimate on np in every listed test; "
                             "the Holm columns say whether 45 molecules can confirm it"})
    return pd.DataFrame(rows)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra", action="append", required=True, help="name=dir; repeat for several groups")
    ap.add_argument("--large", default=None, help="work directory of the larger-pool run (large_pool_prep.py)")
    ap.add_argument("--large-extra", action="append", default=None, help="name=dir for the larger-pool run")
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help="default: ablate.seeds (11 23 37)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--plan", action="store_true", help="print the experiments and fit counts, train nothing")
    ap.add_argument("--boot", type=int, default=10000)
    args = ap.parse_args()
    work, out, log = Path(args.work), Path(args.out), Timer()
    out.mkdir(parents=True, exist_ok=True)
    from experiments import config as cfgmod, rankers, sets
    from experiments.evaluate import per_group
    cfg = cfgmod.load(args.config)
    seeds = [int(s) for s in (args.seeds or cfg["ablate"]["seeds"])]
    row_order = cfg["train"].get("row_order", "shuffled")
    extras = parse_extras(args.extra)
    base = sets.features_of(list(cfg["ablate"]["base"]))
    fam = {f: sets.features_of(f"family:{f}") for f in ("f1_qa", "f2_qc")}
    full = sets.features_of("all")
    import pyarrow.parquet as pq
    preview = {n: [c for c in pq.ParquetFile(sorted(Path(d).glob("part-*.parquet"))[0]).schema_arrow.names
                   if c not in ("group_id", "cand_key")] for n, d in extras.items()}
    exps = experiments_for(preview, base, fam, full)
    comps = comparisons_for(preview)
    n_fits = len(exps) * 5 * len(seeds)
    log(f"swap test: {len(exps)} experiments x 5 folds x {len(seeds)} seeds = {n_fits} fits; new groups "
        + ", ".join(f"{n} ({len(c)} columns)" for n, c in preview.items()))
    for n, f in exps.items():
        log(f"    {n:28s} {len(f):4d} columns")
    if args.plan:
        return 0
    threads = args.threads or cfgmod.train_threads(cfg)
    device, _ = rankers.resolve_device("xgb", threads, want_gpu=not args.cpu, log=log)
    data, _, extra_names = load_table(work, extras, int(cfg["seed"]), row_order)
    log(f"main table: {len(data.meta):,} rows, {data.x.shape[1]} columns ({data.x.nbytes / 2 ** 30:.1f} GB)")
    large, large_rows, fold_large = None, {}, None
    if args.large:
        lex = parse_extras(args.large_extra)
        if set(lex) != set(extras):
            raise SystemExit("--large-extra must name the same groups as --extra")
        large, _, lnames = load_table(Path(args.large), lex, int(cfg["seed"]), row_order)
        if lnames != extra_names:
            raise SystemExit("the larger-pool extras have other columns than the main ones")
        fold_of_mol = data.meta.drop_duplicates("molecule_id").set_index("molecule_id").fold
        fold_large = large.meta.molecule_id.map(fold_of_mol).fillna(-9).astype(int).to_numpy()
        for k in sorted(set(data.groups.fold[data.groups.fold >= 1])):
            large_rows[int(k)] = np.flatnonzero(fold_large == k)
        log(f"larger pools: {len(large.meta):,} rows, {large.meta.molecule_id.nunique()} molecules, "
            f"{(fold_large < 1).sum()} rows without a cross-validation fold (not scored)")
    fit_all(data, large, large_rows, exps, cfg, seeds, out, device, threads, log)
    log("scoring")
    rng = np.random.default_rng(20261017)
    fold_main = data.meta.fold.to_numpy()
    pgs, pgl = {}, {}
    for name in exps:
        d = out / "models" / name
        pgs[name] = per_group(data.meta, assemble(data, fold_main, d, "cv", seeds), 25)
        if large is not None:
            pgl[name] = per_group(large.meta, assemble(large, fold_large, d, "large", seeds), 25)
    t = compare_all(pgs, comps, seeds, rng, args.boot, ("np", "all", "np_dev"))
    t.to_csv(out / "swap_results.csv", index=False)
    tl = None
    if large is not None:
        tl = compare_all(pgl, comps, seeds, rng, args.boot, ("np", "np_dev"))
        tl.to_csv(out / "swap_results_large_pools.csv", index=False)
    v = verdict(t, tl, extra_names)
    v.to_csv(out / "swap_verdict.csv", index=False)
    fits = []
    for name in exps:
        for f in (out / "models" / name).glob("fit_*.json"):
            fits.append({"experiment": name, "fit": f.stem, **json.loads(f.read_text())})
    fits = pd.DataFrame(fits)
    fits.to_csv(out / "swap_fits.csv", index=False)
    write_json(out / "swap_run.json", {"seeds": seeds, "device": device, "row_order": row_order, "experiments": {k: len(v) for k, v in exps.items()},
                                       "untrained_fits": int((fits.best_iter <= 2).sum()) if len(fits) else 0,
                                       "large_pools": bool(large is not None)})
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 300)
    show = t[(t.regime == "class2")][["comparison", "panel", "n_molecules", "mrr_a", "mrr_b", "delta", "ci_lo", "ci_hi", "p_holm"]]
    print(show.round(4).to_string(index=False))
    if tl is not None and len(tl):
        print(tl[tl.regime == "class2"][["comparison", "panel", "n_molecules", "delta", "ci_lo", "ci_hi", "p_holm"]].round(4).to_string(index=False))
    print(v.to_string(index=False))
    log(f"done; {int((fits.best_iter <= 2).sum()) if len(fits) else 0} fits stopped within two rounds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
