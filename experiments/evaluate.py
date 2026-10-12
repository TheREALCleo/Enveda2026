"""Stage 8: molecule-level MRR@25 with the official key, by regime and query source, with intervals.

    python -m experiments evaluate [--config FILE] [--exp NAME ...] [--compare A B] [--final]

Without --exp it evaluates every experiment under <work>/models whose name starts with "full-" and
compares each cross-check model with the primary one, paired over molecules.

What is reported, for each regime (class2, class1_strict) and each query stratum (np = natural-product
examples, e180_xref = Enveda-180 structures that also have public spectra elsewhere, e180 = the rest,
all), always from out-of-fold scores:

    mrr25             mean reciprocal rank at 25 inside the candidate pool, mean over seeds. Ties get the
                      expected value over random orderings (a formula-only model ties all isomers).
    seed_sd           standard deviation of the per-seed means: what retraining alone moves
    ci_lo, ci_hi      bootstrap interval over molecules of the seed-averaged score
    hit1, hit25       share of molecules with the truth first / within 25
    mrr25_isomer      the same rank computed among same-formula candidates only (isomer discrimination)
    (by_scaffold.csv has mrr25 split by whether the molecule's Murcko scaffold was seen by its model)
    mrr25_window_est  ESTIMATE of MRR@25 against the whole mass window: each sampled decoy ahead of the
                      truth counts for the number of window structures it stands for (pools.ht_weight).
                      Pools are samples, so mrr25 is easier than a full PubChem window; this column says
                      by how much. It is an extrapolation, not a measurement.
    retrieval, mrr25_retrieval_adjusted   share of molecules whose truth lies inside the mass window
                      of its spectra, and mrr25 with the others counted as 0 (the truth is always put
                      in the pool, which a real retrieval step would not do for them)

Class blend: s1 * MRR(class1_strict) + (1 - s1 - s3) * MRR(class2) for assumed class-1 shares s1 of
10, 25 and 40 percent, on molecules that have both regimes. Class-3 molecules (in no database) score
zero here by construction: a ranker over database candidates cannot reach them, so s3 only scales
the result down.

Comparisons are paired: the same molecules, the same seeds, a bootstrap over molecules of the
per-molecule difference. A verdict needs the interval to exclude zero, the difference to reach
evaluate.noise_floor (0.005: discussion.md puts retraining noise there and one of 400 test molecules
at 0.0025) and to exceed twice its own seed-to-seed spread. Anything else is reported as unclear or
flat, never as a gain. With a single seed the spread is unknown and the verdict says "likely ... (one
seed)". Panels under evaluate.min_molecules get no verdict.

Development-sample strata. With split.dev_sample = score_flagged the 400 development-sample molecules
are scored out of fold too, and appear in every table as the strata `np_dev` and `e180_dev`, after the
clean ones. They are never part of `np`, `e180`, `e180_xref` or `all`. The feature families chose their
matching settings and pruned their features using diagnostics on these molecules, though no model was
ever fitted to them. So a gain seen only on a `_dev` stratum is an upper bound, while no gain even
there is good evidence that a set does not help. Their verdicts are worded differently and never
read as a confirmed gain: "gain on tuned-on molecules: upper bound", "no gain even on tuned-on
molecules", "worse even on tuned-on molecules", "unclear (tuned-on molecules)". Every CSV carries a
`stratum_note` column with this reason on those rows, and every printed table is followed by it.

Every evaluation appends a row to <work>/experiments.csv: data version, split, seeds, dependencies,
runtime, device and MRR@25 per panel (AGENTS.md, "Working here").
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import config as cfgmod
from experiments import util
from experiments.features import load_features
from experiments.metric import group_rr
from experiments.split import DEV_REASON, DEV_STRATA, is_dev_stratum

STRATA = ("np", "e180_xref", "e180")          # the clean strata; "all" pools these and nothing else
REGIMES = ("class2", "class1_strict")
DEV_NOTE = "tuned-on " + DEV_REASON


def stratum_note(stratum) -> str:
    """The reason a row must be read differently; empty for clean strata."""
    return DEV_NOTE if is_dev_stratum(stratum) else ""


def dev_wording(text: str) -> str:
    """A verdict reworded for a development-sample stratum: it can never read as a confirmed gain."""
    if text.startswith("too few") or text == "not computed":
        return text
    one = " (one seed)" if "(one seed)" in text else ""
    if "helps" in text:
        return "gain on tuned-on molecules: upper bound" + one
    if "hurts" in text:
        return "worse even on tuned-on molecules" + one
    if text == "flat":
        return "no gain even on tuned-on molecules"
    return "unclear (tuned-on molecules)"


def legend(table: pd.DataFrame) -> str:
    """One line to print under a table that has development-sample rows; empty otherwise."""
    if table is None or not len(table) or "stratum" not in table.columns or not table.stratum.map(is_dev_stratum).any():
        return ""
    return "    np_dev, e180_dev: " + DEV_REASON + "."


def seed_columns(pred: pd.DataFrame) -> list:
    return [c for c in pred.columns if c.startswith("s") and c[1:].isdigit()]


def per_group(meta: pd.DataFrame, pred: pd.DataFrame, k: int = 25) -> pd.DataFrame:
    """One row per scored (molecule, regime) group: reciprocal ranks per seed and their mean."""
    seeds = seed_columns(pred)
    m = meta.merge(pred.drop(columns=["fold"], errors="ignore"), on=["group_id", "cand_key"], how="inner")
    if m.duplicated(["group_id", "cand_key"]).any():
        raise ValueError("duplicate (group, candidate) rows in the predictions")
    first = m.drop_duplicates("group_id").set_index("group_id")
    out = first[["molecule_id", "regime", "stratum", "fold", "role", "source_lib", "pool_size", "truth_in_window"]].copy()
    out["n_same_formula_decoys"] = m.groupby("group_id").same_formula.sum().reindex(out.index).to_numpy() - 1
    iso = m[m.same_formula | m.is_true]
    cols = {"rr": [], "hit1": [], "hit25": [], "rr_isomer": [], "rr_window": []}
    for s in seeds:
        ok = m[s].notna().groupby(m.group_id).all().reindex(out.index).to_numpy()
        g = group_rr(m.group_id.to_numpy(), m[s].to_numpy(), m.is_true.to_numpy(), weight=m.ht_weight.to_numpy(), k=k)
        g = g.reindex(out.index)
        gi = group_rr(iso.group_id.to_numpy(), iso[s].to_numpy(), iso.is_true.to_numpy(), k=k).reindex(out.index)
        nan = np.where(ok, 1.0, np.nan)
        out[f"rr_{s}"] = g.rr.to_numpy() * nan
        cols["rr"].append(out[f"rr_{s}"].to_numpy())
        cols["hit1"].append(np.where(g.n_above.to_numpy() == 0, 1.0 / (g.n_tied.to_numpy() + 1), 0.0) * nan)
        cols["hit25"].append((g.rr.to_numpy() > 0).astype(float) * nan)
        cols["rr_isomer"].append(gi.rr.to_numpy() * nan)
        cols["rr_window"].append(g.rr_window.to_numpy() * nan)
    for name, parts in cols.items():
        out[name] = np.nanmean(np.vstack(parts), axis=0) if parts else np.nan
    out.attrs["seeds"] = seeds
    return out.reset_index()


def bootstrap_mean(values: np.ndarray, n_boot: int, seed: int, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval of the mean, resampling rows (molecules) with replacement."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    step = max(1, int(2e7 // v.size))
    for i in range(0, n_boot, step):
        idx = rng.integers(0, v.size, size=(min(step, n_boot - i), v.size))
        means[i:i + idx.shape[0]] = v[idx].mean(axis=1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def panels(pg: pd.DataFrame):
    """(regime, stratum, mask) for every panel with at least one molecule.

    `all` pools the clean strata only. Development-sample molecules appear in their own strata, after
    the clean ones, and in no other panel.
    """
    stratum_col = pg.stratum.to_numpy()
    dev = pg.stratum.map(is_dev_stratum).to_numpy(bool)
    for regime in REGIMES:
        r = pg.regime.to_numpy() == regime
        for stratum in STRATA + ("all",) + DEV_STRATA:
            mask = r & ~dev if stratum == "all" else r & (stratum_col == stratum)
            if mask.any():
                yield regime, stratum, mask


def summarize(pg: pd.DataFrame, ecfg, seed: int = 0) -> pd.DataFrame:
    seeds = [c for c in pg.columns if c.startswith("rr_s")]
    rows = []
    for regime, stratum, mask in panels(pg):
        part = pg[mask]
        per_seed = [float(np.nanmean(part[c])) for c in seeds]
        lo, hi = bootstrap_mean(part.rr.to_numpy(), int(ecfg["bootstrap"]), util.stable_seed(seed, regime, stratum) % 2 ** 32,
                                float(ecfg["ci"]))
        in_win = part.truth_in_window.to_numpy(bool)
        rows.append({
            "regime": regime, "stratum": stratum, "n_molecules": int(len(part)), "mrr25": float(np.nanmean(part.rr)),
            "seed_sd": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else float("nan"), "ci_lo": lo, "ci_hi": hi,
            "hit1": float(np.nanmean(part.hit1)), "hit25": float(np.nanmean(part.hit25)),
            "mrr25_isomer": float(np.nanmean(part.rr_isomer)), "mrr25_window_est": float(np.nanmean(part.rr_window)),
            "retrieval": float(in_win.mean()), "mrr25_retrieval_adjusted": float(np.nanmean(part.rr.to_numpy() * in_win)),
            "median_pool": float(part.pool_size.median()),
            "median_same_formula_decoys": float(part.n_same_formula_decoys.median()), "n_seeds": len(seeds),
            "stratum_note": stratum_note(stratum)})
    return pd.DataFrame(rows)


def verdict(delta: float, lo: float, hi: float, n: int, seed_sd: float, ecfg) -> str:
    """Plain reading of a paired difference; see the module docstring for the rule."""
    floor, min_n = float(ecfg["noise_floor"]), int(ecfg["min_molecules"])
    if n < min_n:
        return f"too few molecules (n={n})"
    if not np.isfinite(delta) or not np.isfinite(lo):
        return "not computed"
    one_seed = not np.isfinite(seed_sd)                  # a single seed: retraining noise was not measured
    beyond_seeds = one_seed or abs(delta) > 2 * seed_sd
    if lo > 0 and delta >= floor and beyond_seeds:
        return "likely helps (one seed)" if one_seed else "helps"
    if hi < 0 and delta <= -floor and beyond_seeds:
        return "likely hurts (one seed)" if one_seed else "hurts"
    if lo > -floor and hi < floor:
        return "flat"
    return "unclear"


def compare(pg_a: pd.DataFrame, pg_b: pd.DataFrame, ecfg, seed: int = 0) -> pd.DataFrame:
    """A minus B per panel, paired over the groups both have. Positive delta: A is better."""
    j = pg_a.merge(pg_b, on="group_id", suffixes=("", "__b"))
    seeds = [c for c in pg_a.columns if c.startswith("rr_s") and f"{c}__b" in j.columns]
    rows = []
    for regime, stratum, mask in panels(j):
        part = j[mask]
        d = part.rr.to_numpy() - part["rr__b"].to_numpy()
        per_seed = [float(np.nanmean(part[c] - part[f"{c}__b"])) for c in seeds]
        sd = float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else float("nan")
        lo, hi = bootstrap_mean(d, int(ecfg["bootstrap"]), util.stable_seed(seed, "cmp", regime, stratum) % 2 ** 32,
                                float(ecfg["ci"]))
        delta = float(np.nanmean(d)) if len(d) else float("nan")
        said = verdict(delta, lo, hi, len(part), sd, ecfg)
        rows.append({"regime": regime, "stratum": stratum, "n_molecules": int(len(part)),
                     "mrr25_a": float(np.nanmean(part.rr)), "mrr25_b": float(np.nanmean(part["rr__b"])), "delta": delta,
                     "ci_lo": lo, "ci_hi": hi, "seed_sd": sd, "n_seeds": len(seeds),
                     "delta_isomer": float(np.nanmean(part.rr_isomer - part["rr_isomer__b"])),
                     "delta_window_est": float(np.nanmean(part.rr_window - part["rr_window__b"])),
                     "test_molecules_equiv": delta / 0.0025 if np.isfinite(delta) else float("nan"),
                     "verdict": dev_wording(said) if is_dev_stratum(stratum) else said,
                     "stratum_note": stratum_note(stratum)})
    return pd.DataFrame(rows)


def blend(pg: pd.DataFrame, ecfg, seed: int = 0) -> pd.DataFrame:
    """Blended MRR@25 at assumed class shares, on molecules scored in both regimes.

    "all with both regimes" pools the clean strata only; development-sample strata come last, apart.
    """
    wide = pg.pivot_table(index=["molecule_id", "stratum"], columns="regime", values="rr").dropna().reset_index()
    if not {"class2", "class1_strict"} <= set(wide.columns):
        return pd.DataFrame()
    dev = wide.stratum.map(is_dev_stratum)
    present = set(wide.stratum)
    order = [s for s in STRATA if s in present] + (["all with both regimes"] if (~dev).any() else []) \
        + [s for s in DEV_STRATA if s in present]
    rows = []
    for stratum in order:
        part = wide[~dev] if stratum == "all with both regimes" else wide[wide.stratum == stratum]
        c1, c2 = part.class1_strict.to_numpy(), part.class2.to_numpy()
        for s1 in ecfg["class1_shares"]:
            for s3 in ecfg["class3_shares"]:
                s2 = 1.0 - float(s1) - float(s3)
                if s2 < 0:
                    continue
                per_mol = float(s1) * c1 + s2 * c2
                lo, hi = bootstrap_mean(per_mol, int(ecfg["bootstrap"]), util.stable_seed(seed, "blend", stratum, s1, s3) % 2 ** 32,
                                        float(ecfg["ci"]))
                rows.append({"stratum": stratum, "n_molecules": int(len(part)), "class1_share": float(s1),
                             "class3_share": float(s3), "class2_share": round(s2, 4), "mrr25_class1_strict": float(c1.mean()),
                             "mrr25_class2": float(c2.mean()), "blended_mrr25": float(per_mol.mean()), "ci_lo": lo, "ci_hi": hi,
                             "stratum_note": stratum_note(stratum)})
    return pd.DataFrame(rows)


def by_scaffold(pg: pd.DataFrame, mols: pd.DataFrame, ecfg, seed: int = 0) -> pd.DataFrame:
    """MRR@25 split by whether the molecule's Murcko scaffold was available to its model.

    seen_in_training_queries: another query structure with this scaffold was in a fold the model trained
    or stopped on. in_library: another structure of train.parquet has it (so analog features can find
    relatives). Acyclic molecules have no scaffold and are listed apart.
    """
    flags = mols.set_index("molecule_id")[["scaffold", "scaffold_shared_train", "scaffold_n_library"]]
    j = pg.join(flags, on="molecule_id")
    kind = np.where(j.scaffold.fillna("") == "", "acyclic",
                    np.where(j.scaffold_shared_train, "seen in training queries",
                             np.where(j.scaffold_n_library > 0, "new to the ranker, in the library", "new everywhere")))
    rows = []
    dev = j.stratum.map(is_dev_stratum).to_numpy(bool)
    for regime in REGIMES:
        for stratum in STRATA + ("all",) + DEV_STRATA:
            for k in ("seen in training queries", "new to the ranker, in the library", "new everywhere", "acyclic"):
                mask = (j.regime.to_numpy() == regime) & (kind == k)
                mask &= ~dev if stratum == "all" else j.stratum.to_numpy() == stratum
                if not mask.any():
                    continue
                part = j[mask]
                lo, hi = bootstrap_mean(part.rr.to_numpy(), int(ecfg["bootstrap"]),
                                        util.stable_seed(seed, "scaf", regime, stratum, k) % 2 ** 32, float(ecfg["ci"]))
                rows.append({"regime": regime, "stratum": stratum, "scaffold": k, "n_molecules": int(len(part)),
                             "mrr25": float(np.nanmean(part.rr)), "ci_lo": lo, "ci_hi": hi,
                             "mrr25_isomer": float(np.nanmean(part.rr_isomer)), "stratum_note": stratum_note(stratum)})
    return pd.DataFrame(rows)


def load_pred(paths, name: str, final: bool = False) -> pd.DataFrame:
    f = paths.work / "models" / name / ("pred_final.parquet" if final else "pred.parquet")
    if not f.exists():
        raise FileNotFoundError(f"{f} is missing: train '{name}' first" + (" with --final" if final else ""))
    return pd.read_parquet(f)


def fmt(df: pd.DataFrame, digits: int = 4) -> str:
    if df is None or df.empty:
        return "    (nothing to show)"
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_rows", 400):
        return "    " + df.to_string(index=False, float_format=lambda v: f"{v:.{digits}f}").replace("\n", "\n    ")


def data_version(paths) -> str:
    env = util.env_record(paths)
    sha = ((env.get("data") or {}).get("train.parquet") or {}).get("sha256")
    return f"train.parquet sha256 {sha[:16]}" if sha else "unknown (run `python -m experiments doctor`)"


def record_experiment(paths, cfg, name: str, info: dict, summary: pd.DataFrame, final: bool) -> None:
    """Append one row to <work>/experiments.csv (replacing an earlier row of the same experiment and kind)."""
    env = util.env_record(paths)
    split = util.read_json(paths.work / "split" / "summary.json", {}) or {}
    fits = pd.DataFrame(list((info.get("fits") or {}).values()))
    row = {"recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "experiment": name,
           "scored_on": "final holdout" if final else "cross-validation folds (out of fold)",
           "model": info.get("model"), "n_features": len(info.get("features") or []), "n_columns": info.get("n_columns"),
           "views": "|".join(info.get("views") or []), "seeds": "|".join(str(s) for s in sorted(fits.seed.unique())) if len(fits) else "",
           "data_version": data_version(paths), "split_id": split.get("split_id"), "split_group_by": split.get("group_by"),
           "n_folds": split.get("n_folds"), "feature_plan": info.get("plan_id"),
           "dependencies": util.dependencies_string(env), "machine": f"{env.get('processor', '')} / {env.get('ram_gb', '?')} GB",
           "device": "|".join(sorted(fits.device.unique())) if len(fits) else "",
           "train_runtime_s": sum((info.get("runtime_s") or {}).values()),
           "median_rounds": float(fits.best_iter.median()) if len(fits) else float("nan")}
    for r in summary.itertuples():
        row[f"mrr25_{r.regime}_{r.stratum}"] = round(r.mrr25, 5)
        row[f"n_{r.regime}_{r.stratum}"] = r.n_molecules
    row["dev_sample"] = info.get("dev_sample", "")
    row["dev_strata_note"] = ("columns ending in np_dev or e180_dev: " + DEV_NOTE
                              if summary.stratum.map(is_dev_stratum).any() else "")
    path = paths.work / "experiments.csv"
    table = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if len(table):
        table = table[~((table.experiment == name) & (table.scored_on == row["scored_on"]))]
    pd.concat([table, pd.DataFrame([row])], ignore_index=True).to_csv(path, index=False)


def evaluate_experiment(paths, cfg, meta: pd.DataFrame, name: str, final: bool = False, quiet: bool = False):
    """Tables for one experiment, written under <work>/eval/<name>/ and returned as (per-group, summary, blend)."""
    ecfg = cfg["evaluate"]
    pred = load_pred(paths, name, final)
    pg = per_group(meta, pred, int(ecfg["k"]))
    summary = summarize(pg, ecfg, int(cfg["seed"]))
    blended = blend(pg, ecfg, int(cfg["seed"]))
    out = paths.stage("eval") / (name + ("__final" if final else ""))
    out.mkdir(parents=True, exist_ok=True)
    util.write_parquet(pg, out / "per_group.parquet")
    summary.to_csv(out / "summary.csv", index=False)
    if len(blended):
        blended.to_csv(out / "blend.csv", index=False)
    mols_path = paths.work / "split" / "molecules.parquet"
    if mols_path.exists():
        by_scaffold(pg, pd.read_parquet(mols_path), ecfg, int(cfg["seed"])).to_csv(out / "by_scaffold.csv", index=False)
    info = util.read_json(paths.work / "models" / name / "info.json", {}) or {}
    record_experiment(paths, cfg, name, info, summary, final)
    if not quiet:
        where = "FINAL HOLDOUT (fold 0)" if final else "out-of-fold, cross-validation folds"
        util.log(f"evaluate: {name} [{info.get('model')}, {len(info.get('features') or [])} features], {where}")
        print(fmt(summary[["regime", "stratum", "n_molecules", "mrr25", "seed_sd", "ci_lo", "ci_hi", "hit1", "hit25",
                           "mrr25_isomer", "mrr25_window_est", "retrieval", "median_pool"]]), flush=True)
        if legend(summary):
            print(legend(summary), flush=True)
    return pg, summary, blended


def run(cfg, exps=None, compare_pair=None, final: bool = False) -> dict:
    t0 = time.time()
    paths = cfgmod.Paths(cfg)
    ecfg = cfg["evaluate"]
    meta, _, _ = load_features(paths, need_x=False)
    models = paths.work / "models"
    if not exps:
        exps = sorted(p.name for p in models.glob("full-*") if (p / ("pred_final.parquet" if final else "pred.parquet")).exists())
    if not exps and not compare_pair:
        raise FileNotFoundError(f"no experiment to evaluate under {models}; run `python -m experiments train` first")
    results = {}
    for name in list(exps) + [n for n in (compare_pair or []) if n not in exps]:
        results[name] = evaluate_experiment(paths, cfg, meta, name, final)
    out = paths.stage("eval")
    pairs = [tuple(compare_pair)] if compare_pair else []
    if not compare_pair:
        primary = next((n for n in exps if n.endswith("-xgb") or "-xgb-" in n), exps[0])
        pairs = [(n, primary) for n in exps if n != primary]
    for a, b in pairs:
        table = compare(results[a][0], results[b][0], ecfg, int(cfg["seed"]))
        table.insert(0, "a", a)
        table.insert(1, "b", b)
        table.to_csv(out / f"compare__{a}__vs__{b}{'__final' if final else ''}.csv", index=False)
        util.log(f"evaluate: {a} minus {b}, paired over molecules")
        print(fmt(table[["regime", "stratum", "n_molecules", "mrr25_a", "mrr25_b", "delta", "ci_lo", "ci_hi", "seed_sd",
                         "verdict"]]), flush=True)
        if legend(table):
            print(legend(table), flush=True)
    for name in exps:
        blended = results[name][2]
        if len(blended):
            util.log(f"evaluate: {name}, blended MRR@25 at assumed class shares (class 3 scores 0 by construction; "
                     "natural products and all molecules with both regimes shown, every stratum is in blend.csv)")
            shown = blended[blended.stratum.isin(["np", "all with both regimes", "np_dev"])]
            print(fmt(shown[["stratum", "n_molecules", "class1_share", "class3_share", "mrr25_class1_strict", "mrr25_class2",
                             "blended_mrr25", "ci_lo", "ci_hi"]]), flush=True)
            if legend(shown):
                print(legend(shown), flush=True)
    util.write_stage(paths, "eval", cfg, t0, experiments=list(results), final=final,
                     compared=[list(p) for p in pairs])
    return {n: r[1] for n, r in results.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m experiments evaluate", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="YAML merged over experiments/default.yaml")
    ap.add_argument("--exp", nargs="*", default=None, help="experiment names under <work>/models (default: full-*)")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), default=None, help="paired comparison A minus B")
    ap.add_argument("--final", action="store_true", help="evaluate the final-holdout predictions (train --final)")
    args = ap.parse_args(argv)
    run(cfgmod.load(args.config), args.exp, args.compare, args.final)
    return 0
