"""Stage 7: cross-fitted ranker training. Every score comes from a model that never saw that molecule.

    python -m experiments train [--config FILE] [--model xgb|lgb|hgb] [--feature-set SET] [--name NAME]
                                [--seeds 11,23,37] [--cpu] [--final] [--fresh]

Protocol for cross-validation fold k (folds 1..K of the split; fold -1 is always trained on, fold 0 never):

    scored          every (molecule, regime) group of fold k, with its whole pool
    early stopping  fold k+1 (wrapping to 1): MRR@25 on molecules that are neither trained on nor scored
    trained on      the other K-2 folds and the train-only development sample

so the number of trees is never chosen on the molecules that are scored. With
train.drop_heldout_candidates, a training row is removed when its candidate is the true structure of
a molecule held out of that fit (scored, stopped on, or in the holdout): the model never sees a
held-out structure, not even labelled as a decoy. Groups are (molecule, regime); a molecule built in
both regimes contributes two groups to the same fold. Each seed is a separate model.

The development sample (strata np_dev and e180_dev; split.dev_sample, or --dev-sample here):

    train_only      every fit trains on all of it; it is never stopped on and never scored.
    score_flagged   its molecules sit in folds 1..K. The fit for fold k scores the fold's clean molecules
                    and, separately, its development-sample molecules. It still stops early on the CLEAN
                    molecules of fold k+1 only; the development-sample molecules of fold k+1 are trained on,
                    exactly as train_only would. So the only difference for a clean number is that its
                    model has not trained on the development-sample molecules of fold k (one K-th of
                    them, and the decoy rows whose candidate is one of their structures): less training
                    data, never more information. Clean numbers therefore differ a little between
                    the two modes; `train --dev-sample train_only --name NAME` on the same feature table
                    trains the train_only models, and `evaluate --compare` then measures the difference.
                    The final-holdout fits are identical in both modes: they train on the whole
                    development sample, stop on clean molecules and score a holdout that holds none of it.

Know what the training population is: of about 12,700 default molecules, 245 are natural products
(200 of them in the development sample) and the rest are Enveda-180 screening compounds.
Candidate-level features (cs_) let a ranker learn what a typical TRUE structure looks like, and here
that is Enveda-180 chemistry, which the hidden test is not. Read the np rows of every table, and use
train.stratum_weight (a weight per group by query stratum) to test how much that matters.

`--final` scores the holdout (fold 0): for each seed and each early-stopping fold a model is trained
on the remaining cross-validation folds, and the K models' scores are averaged per seed. Every use is
appended to <work>/holdout_log.json. Do it once, after every choice is frozen.

The primary model is XGBoost on the GPU. Before training the stage trains a tiny model on the card
and, if the installed build or driver cannot use it, says so and uses all CPU cores instead. It also
checks that the binned training matrix fits train.gpu_memory_budget_gb: about 0.9 kB per row at 426
columns (10.6 M rows in 9 GB) and 3.1 kB per row at 1,287 columns with all within-molecule views
(3.1 M rows). These are estimates from the documented layout (rankers.ellpack_gb), not measurements;
the default plan trains on about 1 M rows per fold. A fit over the budget runs on the CPU and says so.
The binned matrices of a fold are built once and shared by its seeds. `--model lgb` and
`--model hgb` are the cross-checks.

train.relative_views adds within-molecule views (features.common.relative.relativize: z-score,
percentile, gap to the best) of the candidate-level and pair-level features in the chosen set. They
are computed on whole pools before any training row is dropped.

Output: <work>/models/<name>/pred.parquet (group_id, cand_key, fold and one score column per seed),
info.json (settings, features, per-fit best iteration, early-stopping MRR, seconds, device), and
resumable parts. A rerun trains only the missing (fold, seed) fits.
"""
from __future__ import annotations

import argparse
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import config as cfgmod
from experiments import rankers, sets, util
from experiments.features import load_features
from experiments.split import DEV_MODES, base_stratum, is_dev_stratum

VIEWS = ("z", "pct", "gap")


@dataclass
class Data:
    meta: pd.DataFrame            # one row per pair row; rows of a group are contiguous
    x: np.ndarray                 # float32 [rows, features]
    names: list
    gcode: np.ndarray             # group number of each row, in order of first appearance
    groups: pd.DataFrame          # one row per group: group_id, molecule_id, regime, stratum, fold, role, start, size
    plan_id: str = ""
    col: dict = field(default_factory=dict)
    row_order: str = "stored"

    def __post_init__(self):
        self.col = {n: i for i, n in enumerate(self.names)}


def make_data(meta: pd.DataFrame, x: np.ndarray, names, plan_id: str = "") -> Data:
    if "cand_dev" not in meta.columns:               # tables without a development sample
        meta = meta.assign(cand_dev=False)
    codes, uniques = pd.factorize(meta.group_id.to_numpy(), sort=False)
    change = np.flatnonzero(np.diff(codes)) + 1
    starts = np.concatenate(([0], change))
    if len(starts) != len(uniques):
        raise ValueError("rows of a (molecule, regime) group are not contiguous in the feature table")
    first = meta.iloc[starts]
    groups = pd.DataFrame({"group_id": first.group_id.to_numpy(), "molecule_id": first.molecule_id.to_numpy(),
                           "regime": first.regime.to_numpy(), "stratum": first.stratum.to_numpy(),
                           "fold": first.fold.to_numpy(np.int64), "role": first.role.to_numpy(), "start": starts,
                           "size": np.diff(np.concatenate((starts, [len(codes)]))),
                           "dev": first.stratum.map(is_dev_stratum).to_numpy(bool)})
    n_true = np.bincount(codes, meta.is_true.to_numpy(bool), len(uniques))
    if not (n_true == 1).all():
        raise ValueError("every group needs exactly one true candidate")
    return Data(meta.reset_index(drop=True), x, list(names), codes, groups, plan_id)


ROW_ORDERS = ("shuffled", "stored")


def shuffle_within_groups(meta: pd.DataFrame, x: np.ndarray, seed: int, block: int = 32):
    """Rows put in a random order inside each (molecule, regime) group; groups keep their order.

    The pools stage writes the truth first in every group. Rankers break score ties by row order, so
    with the stored order an early-stopping metric credits a barely trained model whose scores tie
    with a hit it did not earn (measured on the 2026-10-15 run: the 12-feature base model read 0.88
    on early stopping against 0.12 out of fold, and stopped after one round). The matrix is permuted
    in column blocks to keep the extra memory small.
    """
    codes = pd.factorize(meta.group_id.to_numpy(), sort=False)[0]
    rng = np.random.default_rng(util.stable_seed(seed, "row_order"))
    order = np.lexsort((rng.random(len(meta)), codes))
    for b in range(0, x.shape[1], block):
        x[:, b:b + block] = x[order, b:b + block]
    return meta.iloc[order].reset_index(drop=True), x


def load_data(paths, names=None, row_order: str = "shuffled", seed: int = 0) -> Data:
    t0 = time.time()
    if row_order not in ROW_ORDERS:
        raise ValueError(f"train.row_order must be one of {ROW_ORDERS}")
    meta, x, names = load_features(paths, names)
    if row_order == "shuffled":
        meta, x = shuffle_within_groups(meta, x, seed)
    plan = util.read_json(paths.work / "features" / "plan.json", {}) or {}
    data = make_data(meta, x, names, plan.get("plan_id", ""))
    data.row_order = row_order
    util.log(f"train: {len(meta):,} pair rows, {len(data.groups):,} groups, {x.shape[1]} features loaded in "
             f"{util.fmt_seconds(time.time() - t0)} ({x.nbytes / 2 ** 30:.2f} GB), rows {row_order} inside groups")
    return data


def cv_folds(data: Data) -> list:
    return sorted(int(f) for f in data.groups.fold.unique() if f >= 1)


def es_fold_of(k: int, folds: list) -> int:
    """The early-stopping fold paired with scored fold k: the next cross-validation fold, wrapping."""
    return folds[(folds.index(k) + 1) % len(folds)]


def group_sizes(codes: np.ndarray) -> np.ndarray:
    if len(codes) == 0:
        return np.zeros(0, np.int64)
    change = np.flatnonzero(np.diff(codes)) + 1
    return np.diff(np.concatenate(([0], change, [len(codes)])))


def effective_fold(data: Data, dev_mode: str) -> np.ndarray:
    """The fold each row is treated as: development-sample rows count as fold -1 under train_only."""
    fold = data.meta.fold.to_numpy(np.int64)
    if dev_mode == "train_only":
        return np.where(data.meta.stratum.map(is_dev_stratum).to_numpy(bool), -1, fold)
    return fold


def fold_rows(data: Data, k: int, es: int, drop_heldout: bool, final: bool = False,
              dev_mode: str = "score_flagged") -> dict:
    """Row indices for one fit. Cross-validation: score fold k. Final: score fold 0, early-stop on fold es.

    Early stopping reads the clean molecules of fold `es` only. Development-sample molecules of that
    fold are trained on, since nothing is decided on them; those of the scored fold are scored under
    'score_flagged' and trained on under 'train_only'. A candidate counts as held out when it is the
    true structure of a clean molecule in the scored fold, the stopping fold or the holdout, or of a
    development-sample molecule that this fit scores.
    """
    if dev_mode not in DEV_MODES:
        raise ValueError(f"dev_mode must be one of {DEV_MODES}")
    fold = effective_fold(data, dev_mode)
    dev = data.meta.stratum.map(is_dev_stratum).to_numpy(bool)
    cand_fold = data.meta.cand_fold.to_numpy(np.int64)
    cand_dev = data.meta.cand_dev.to_numpy(bool)
    is_true = data.meta.is_true.to_numpy(bool)
    scored = 0 if final else k
    stop = (fold == es) & ~dev
    train = (fold != 0) & (fold != scored) & ~stop
    if drop_heldout:
        held_clean = ~cand_dev & np.isin(cand_fold, sorted({scored, es, 0}))
        held_dev = cand_dev & (cand_fold == scored) & (dev_mode == "score_flagged")
        train &= is_true | ~(held_clean | held_dev)
    return {"train": np.flatnonzero(train), "es": np.flatnonzero(stop), "test": np.flatnonzero(fold == scored),
            "held_folds": sorted({scored, es, 0})}


def view_columns(features, views) -> tuple[list, list]:
    """(features that get views: the candidate- and pair-level ones, views in canonical order)."""
    level = sets.level_of()
    return [f for f in features if level.get(f) in ("candidate", "pair")], [v for v in VIEWS if v in views]


def add_views(data: Data, features, views, out=None, offset: int = 0, block: int = 24):
    """Within-group views (features.common.relative.relativize) of the candidate- and pair-level features.

    Written into out[:, offset:] when a buffer is given (so the full matrix is allocated once), else
    returned as float32 [rows, len(cols) * len(views)]. Column order: feature by feature, views inside.
    """
    from features.common.relative import relativize
    cols, views = view_columns(features, views)
    if out is None:
        out, offset = np.empty((len(data.meta), len(cols) * len(views)), dtype=np.float32), 0
    gid = data.meta.group_id.to_numpy()
    for b in range(0, len(cols), block):
        part = cols[b:b + block]
        frame = pd.DataFrame({c: data.x[:, data.col[c]] for c in part})
        frame["group_id"] = gid
        rel = relativize(frame, part, group="group_id")
        for j, c in enumerate(part):
            for v_i, v in enumerate(views):
                out[:, offset + (b + j) * len(views) + v_i] = rel[f"{c}__{v}"].to_numpy()
    return out, [f"{c}__{v}" for c in cols for v in views]


def build_matrix(data: Data, features, views=()):
    """(matrix, column names) for a feature list; no copy when it is the whole table without views."""
    features = list(features)
    missing = [f for f in features if f not in data.col]
    if missing:
        raise KeyError(f"features not in the table: {missing[:5]}")
    if features == data.names and not views:
        return data.x, features
    idx = [data.col[f] for f in features]
    if not views:
        return data.x[:, idx], features
    cols, used = view_columns(features, views)
    x = np.empty((len(data.meta), len(features) + len(cols) * len(used)), dtype=np.float32)
    x[:, :len(features)] = data.x[:, idx]
    _, extra_names = add_views(data, features, views, out=x, offset=len(features))
    return x, features + extra_names


def signature(cfg, model: str, columns, views, data: Data, dev_mode: str = "score_flagged") -> str:
    t = cfg["train"]
    parts = [model, sorted(dict(t[model]).items()), list(columns), list(views),
             sorted(dict(t["regime_weight"]).items()), sorted(dict(t.get("stratum_weight") or {}).items()),
             bool(t["drop_heldout_candidates"]), data.plan_id, dev_mode]
    order = getattr(data, "row_order", "stored")
    if order != "stored":                 # fits made on the stored order keep the signature they were saved with
        parts.append(f"row_order={order}")
    return util.stable_hash(*parts, n=12)


def dev_mode_of(cfg, override=None) -> str:
    mode = override or cfg["split"].get("dev_sample", "score_flagged")
    if mode not in DEV_MODES:
        raise ValueError(f"split.dev_sample must be one of {DEV_MODES}")
    return mode


def run_experiment(data: Data, cfg, name: str, features, model: str, seeds, out_root: Path, folds=None, views=(),
                   final: bool = False, device: str = "cpu", threads: int = 1, fresh: bool = False, label: str = "",
                   dev_mode: str | None = None) -> dict:
    """Train the missing (fold, seed) fits of one experiment and assemble its predictions. Returns info."""
    t0 = time.time()
    tcfg = cfg["train"]
    dev_mode = dev_mode_of(cfg, dev_mode)
    out = Path(out_root) / name
    if fresh and out.exists():
        shutil.rmtree(out)
    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    features = list(features)
    v_cols, v_used = view_columns(features, views)
    columns = features + [f"{c}__{v}" for c in v_cols for v in v_used]
    x = None                                           # built on first need: a resumed experiment may need nothing
    sig = signature(cfg, model, columns, views, data, dev_mode)
    info = util.read_json(out / "info.json") or {}
    if info and info.get("signature") != sig:
        raise RuntimeError(f"{out} holds an experiment with other settings, features or development-sample mode; "
                           "pass --fresh or use another name")
    all_folds = cv_folds(data)
    if len(all_folds) < 3:
        raise RuntimeError("cross-fitting needs at least three cross-validation folds (train, early stopping, scored)")
    folds = [int(f) for f in (folds or all_folds)]
    y = data.meta.is_true.to_numpy(np.float32)
    # a development stratum takes the weight of the clean stratum it corresponds to (np_dev: np)
    regime_w = (data.groups.regime.map(dict(tcfg["regime_weight"])).fillna(1.0)
                * data.groups.stratum.map(base_stratum).map(dict(tcfg.get("stratum_weight") or {})).fillna(1.0)
                ).to_numpy(np.float32)
    mparams = dict(tcfg[model])
    budget = float(tcfg["gpu_memory_budget_gb"])
    tag = "final" if final else "cv"
    fits = dict(info.get("fits", {}))
    runtime = dict(info.get("runtime_s", {}))
    n_fit = 0
    for k in folds:
        todo = [s for s in seeds if not (parts / f"{tag}_f{k}_s{s}.npy").exists()]
        if not todo:
            continue
        es = k if final else es_fold_of(k, all_folds)
        rows = fold_rows(data, k, es, bool(tcfg["drop_heldout_candidates"]), final, dev_mode)
        if not len(rows["test"]) or not len(rows["es"]) or not len(rows["train"]):
            raise RuntimeError(f"{name}: fold {k} has no rows to train, stop or score on")
        if x is None:
            x, built = build_matrix(data, features, views)
            if built != columns:
                raise RuntimeError("the matrix columns differ from the experiment's signature")
        xtr, xes, xte = x[rows["train"]], x[rows["es"]], x[rows["test"]]
        binned: dict = {}                              # this fold's binned matrices, shared by its seeds
        gtr, ges = group_sizes(data.gcode[rows["train"]]), group_sizes(data.gcode[rows["es"]])
        wtr = regime_w[data.gcode[rows["train"]][np.concatenate(([0], np.cumsum(gtr)[:-1]))]]
        dev = device
        if model == "xgb" and dev != "cpu":
            need = rankers.ellpack_gb(len(rows["train"]), x.shape[1], int(mparams["max_bin"]))
            if need > budget:
                util.log(f"{name}: binned training data needs about {need:.1f} GB, over the {budget:.1f} GB budget "
                         f"({len(rows['train']):,} rows x {x.shape[1]:,} columns); this fit runs on the CPU. "
                         f"Lower train.xgb.max_bin, drop the views or raise train.gpu_memory_budget_gb to change that.")
                dev = "cpu"
        for s in todo:
            fit = rankers.fit_predict(model, mparams, xtr, y[rows["train"]], gtr, wtr, xes, y[rows["es"]], ges, [xte],
                                      seed=int(s), threads=threads, device=dev, log=util.log, cache=binned)
            np.save(parts / f"{tag}_f{k}_s{s}.npy", fit.scores[0])
            fits[f"{tag}_f{k}_s{s}"] = {"fold": k, "es_fold": es, "seed": int(s), "best_iter": fit.best_iter,
                                        "es_mrr": round(fit.es_metric, 5), "seconds": round(fit.seconds, 2),
                                        "device": fit.device, "note": fit.note, "train_rows": int(len(rows["train"])),
                                        "train_groups": int(len(gtr)), "scored_rows": int(len(rows["test"]))}
            n_fit += 1
            util.log(f"{label or name}: {'final, es fold' if final else 'fold'} {k} seed {s}: {fit.best_iter} rounds, "
                     f"early-stopping MRR@25 {fit.es_metric:.4f}, {fit.seconds:.1f} s on {fit.device}"
                     + (f" ({fit.note})" if fit.note else ""))
            if fit.best_iter <= 2:
                util.log(f"{label or name}: WARNING fold {k} seed {s} stopped after {fit.best_iter} rounds: the model is barely "
                         "trained and comparisons that use it do not measure its features (experiments/ANALYSIS.md)")
            info = {"name": name, "signature": sig, "model": model, "params": mparams, "features": list(features),
                    "n_columns": len(columns), "views": list(views), "fits": fits, "plan_id": data.plan_id,
                    "regime_weight": dict(tcfg["regime_weight"]), "stratum_weight": dict(tcfg.get("stratum_weight") or {}),
                    "drop_heldout_candidates": bool(tcfg["drop_heldout_candidates"]), "runtime_s": runtime,
                    "dev_sample": dev_mode}
            util.write_json(out / "info.json", info)
    pred = assemble(data, parts, tag, final, dev_mode)
    util.write_parquet(pred, out / ("pred_final.parquet" if final else "pred.parquet"))
    info = util.read_json(out / "info.json") or {"name": name, "signature": sig, "model": model, "fits": fits}
    runtime[tag] = round(runtime.get(tag, 0.0) + time.time() - t0, 1)
    info["runtime_s"] = runtime
    info["fits_trained_this_run"] = n_fit
    util.write_json(out / "info.json", info)
    return info


def assemble(data: Data, parts: Path, tag: str, final: bool, dev_mode: str = "score_flagged") -> pd.DataFrame:
    """Scores per row and seed from every part on disk. Cross-validation: each row from its fold's model.
    Final: the mean over the models that differ in their early-stopping fold."""
    import re
    fold = effective_fold(data, dev_mode)
    found = sorted((int(m.group(2)), int(m.group(1)), f) for f in parts.glob(f"{tag}_f*_s*.npy")
                   for m in [re.fullmatch(rf"{tag}_f(\d+)_s(\d+)\.npy", f.name)] if m)
    cols = {}
    scored = np.zeros(len(fold), dtype=bool)
    for s in sorted({seed for seed, _, _ in found}):
        acc = np.zeros(len(fold), dtype=np.float64)
        cnt = np.zeros(len(fold), dtype=np.int64)
        for seed, k, f in found:
            if seed != s:
                continue
            rows = np.flatnonzero(fold == (0 if final else k))
            acc[rows] += np.load(f)
            cnt[rows] += 1
        cols[f"s{s}"] = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan).astype(np.float32)
        scored |= cnt > 0
    out = data.meta.loc[scored, ["group_id", "cand_key", "fold"]].reset_index(drop=True)
    for name, v in cols.items():
        out[name] = v[scored]
    return out


def log_holdout_use(paths, name: str, model: str) -> int:
    path = paths.work / "holdout_log.json"
    entries = util.read_json(path, []) or []
    entries.append({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "experiment": name, "model": model})
    util.write_json(path, entries)
    return len(entries)


def parse_seeds(text, default) -> list:
    return [int(s) for s in str(text).split(",") if s.strip()] if text else [int(s) for s in default]


def run(cfg, model=None, feature_set=None, name=None, seeds=None, final=False, cpu=False, fresh=False,
        dev_sample=None) -> dict:
    t0 = time.time()
    paths = cfgmod.Paths(cfg)
    tcfg = cfg["train"]
    dev_mode = dev_mode_of(cfg, dev_sample)
    model = model or tcfg["model"]
    feature_set = feature_set or tcfg["feature_set"]
    seeds = parse_seeds(seeds, tcfg["seeds"])
    if model == "hgb" and len(seeds) > 1:
        util.log("train: HistGradientBoosting has no row or column sampling here, so every seed gives the same model; "
                 f"training seed {seeds[0]} only")
        seeds = seeds[:1]
    views = list(tcfg.get("relative_views") or [])
    name = name or (f"full-{model}" if feature_set == "all" else f"{sets.slug(feature_set)}-{model}") + ("-views" if views else "")
    threads = cfgmod.train_threads(cfg)
    device, probe = rankers.resolve_device(model, threads, want_gpu=not cpu, log=util.log)
    data = load_data(paths, row_order=tcfg.get("row_order", "shuffled"), seed=int(cfg["seed"]))
    feats = sets.features_of(feature_set)
    dev_groups = data.groups[data.groups.dev]
    scored_dev = int((dev_groups.fold >= 1).sum()) if dev_mode == "score_flagged" else 0
    util.log(f"train: development sample: {len(dev_groups)} groups, mode {dev_mode}: "
             + (f"{scored_dev} scored out of fold and reported as np_dev / e180_dev, never pooled; early stopping reads "
                "clean molecules only" if scored_dev else "trained on by every fit, never scored")
             + ("" if scored_dev or dev_mode == "train_only" or not len(dev_groups) else
                " (the split on disk keeps it train-only: rerun split and features --fresh to score it)"))
    if final:
        n = log_holdout_use(paths, name, model)
        util.log(f"train: scoring the FINAL HOLDOUT for '{name}' (use number {n} of the holdout in this work directory)")
    info = run_experiment(data, cfg, name, feats, model, seeds, paths.stage("models"), views=views, final=final,
                          device=device, threads=threads, fresh=fresh, dev_mode=dev_mode)
    fits = pd.DataFrame(info["fits"].values())
    util.log(f"train: '{name}' has {len(fits)} fits; median {fits.best_iter.median():.0f} rounds, "
             f"median {fits.seconds.median():.1f} s per fit, devices {sorted(fits.device.unique())}")
    util.write_stage(paths, "train", cfg, t0, experiment=name, model=model, feature_set=feature_set, seeds=seeds,
                     final=final, device=device, gpu_probe=probe, threads=threads, n_features=len(feats),
                     dev_sample=dev_mode)
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m experiments train", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="YAML merged over experiments/default.yaml")
    ap.add_argument("--model", choices=rankers.MODELS, default=None, help="default: train.model (xgb)")
    ap.add_argument("--feature-set", default=None, help="a set name (default: train.feature_set = all)")
    ap.add_argument("--name", default=None, help="experiment name (default: full-<model>)")
    ap.add_argument("--seeds", default=None, help="comma-separated seeds (default: train.seeds)")
    ap.add_argument("--final", action="store_true", help="score the final holdout (fold 0); logged every time")
    ap.add_argument("--cpu", action="store_true", help="do not try the GPU")
    ap.add_argument("--fresh", action="store_true", help="discard this experiment's earlier fits")
    ap.add_argument("--dev-sample", choices=DEV_MODES, default=None,
                    help="how to use the development sample (default: split.dev_sample). train_only on a table built "
                         "with score_flagged trains the train_only models without rebuilding anything; give it its own --name")
    args = ap.parse_args(argv)
    run(cfgmod.load(args.config), args.model, args.feature_set, args.name, args.seeds, args.final, args.cpu, args.fresh,
        args.dev_sample)
    return 0
