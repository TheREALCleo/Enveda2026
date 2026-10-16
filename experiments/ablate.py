"""Stage 9: test the features in sets.

    python -m experiments ablate --list-sets
    python -m experiments ablate --plan  [--quick] [--model lgb] [--sets families cross groups]
    python -m experiments ablate         [--quick] [--model lgb] [--protocols add_one leave_one_out ...]

Sets come from features/LEDGER.csv (experiments/sets.py): the six families, the 44 groups inside
them, and cross-cutting sets (the seven priors, everything that needs the library, formula-level
against structure-level features, the interface-derived agreement features, the three levels).

Protocols; each trains (experiments) x (scored folds) x (seeds) models with the cross-fitting of
`train`, and every comparison is paired over molecules with a bootstrap interval:

    add_one         the small base (ablate.base: mass and isotope features) against base + set.
                    Says what a set can do on its own. 1 + S experiments.
    leave_one_out   the full model against the full model without the set. Says what a set adds that
                    nothing else supplies; a set can be strong in add_one and flat here. 1 + S experiments.
    cumulative      ten steps from cheap to expensive (sets.cumulative_steps), each compared with the
                    step before. Says where to stop paying. 10 experiments.
    views           the full model against the full model plus within-molecule views. 2 experiments.

With the defaults (families and cross-cutting sets: S = 16, 3 seeds, 5 folds) that is 17 + 17 + 9 + 1 = 44
experiments (the full model is shared between protocols) and 660 fits. `--sets families cross groups`
adds the 44 groups: 130 experiments, 1,950 fits. `--plan` prints the exact counts for your arguments
and times short fits on this machine and device to project the total; run it first. Estimated ahead
of any measurement on the laptop: 20 to 60 s per fit on the GPU at 1.5 M rows, so 4 to 11 hours for
the default plan. `--quick` (ablate.quick: one seed, families only, two scored folds) is 24
experiments and 48 fits, and is meant as a first look.

Everything is resumable: a rerun trains only missing (experiment, fold, seed) fits, and experiments
are shared between protocols and with `train` (the full model is trained once).

A built-in negative control: families f1_qa and f2_qc are molecule-level, the same for every
candidate of a molecule, so in add_one they cannot move a ranking by themselves. A clear gain there
would mean a leak or a bug, not a discovery.

Tables: <work>/ablate/<model>/<protocol>.csv, one row per set, regime and query stratum: MRR@25 with
and without, the difference, its interval, the seed-to-seed spread, the same difference among
same-formula candidates and against the extrapolated window, how many of 400 test molecules it is
worth, and a verdict (helps / hurts / flat / unclear / too few molecules; rule in evaluate.py).
With S sets and 8 panels a 95% interval will exclude zero by chance in a few rows: read a lone
"helps" among "unclear" neighbours as a lead, and check it with `--model lgb`.

Rows for the strata np_dev and e180_dev (split.dev_sample = score_flagged) are the development-sample
molecules, scored out of fold but tuned on by the feature families. A gain there is an upper bound
and is worded so; "no gain even on tuned-on molecules" is the strong statement those rows can make.
They are never part of the np, e180, e180_xref or all rows.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from experiments import config as cfgmod
from experiments import rankers, sets, util
from experiments.evaluate import compare, fmt, legend, load_pred, per_group
from experiments.train import cv_folds, dev_mode_of, load_data, run_experiment

PROTOCOLS = ("add_one", "leave_one_out", "cumulative", "views")
ALL_VIEWS = ["z", "pct", "gap"]


def caveat(features) -> str:
    notes = []
    if any(f.startswith("pm_ev_") for f in features):
        notes.append("pm_ev weights were measured on carriers that include the natural-product structures")
    if any(f.startswith("pm_pool_") or f == "cf_exp_idf" for f in features):
        notes.append("pool-relative columns: values depend on the pool policy")
    if any(f in sets.PRIORS_EXPECTED for f in features):
        notes.append("contains priors")
    return "; ".join(notes)


def build_plan(cfg, model: str, protocols, set_kinds) -> dict:
    """protocol -> {'experiments': {name: (features, views)}, 'comparisons': [(label, set features, with, without)]}"""
    all_feats = sets.features_of("all")
    chosen = [s for s in sets.select(set_kinds) if s != "all"]
    base = sets.features_of(list(cfg["ablate"]["base"]))
    full_name = f"full-{model}"
    plan = {}
    if "add_one" in protocols:
        exps = {f"ab-base-{model}": (base, [])}
        cmps = []
        for s in chosen:
            feats = sets.features_of(s)
            union = [f for f in all_feats if f in set(base) | set(feats)]
            if len(union) == len(base):
                continue
            name = f"ab-base_plus_{sets.slug(s)}-{model}"
            exps[name] = (union, [])
            cmps.append((s, feats, name, f"ab-base-{model}"))
        plan["add_one"] = {"experiments": exps, "comparisons": cmps}
    if "leave_one_out" in protocols:
        exps = {full_name: (all_feats, [])}
        cmps = []
        for s in chosen:
            feats = set(sets.features_of(s))
            rest = [f for f in all_feats if f not in feats]
            if not rest or len(rest) == len(all_feats):
                continue
            name = f"ab-full_minus_{sets.slug(s)}-{model}"
            exps[name] = (rest, [])
            cmps.append((s, sorted(feats), full_name, name))
        plan["leave_one_out"] = {"experiments": exps, "comparisons": cmps}
    if "cumulative" in protocols:
        exps, cmps, acc, prev = {}, [], [], None
        steps = sets.cumulative_steps()
        for i, (label, feats) in enumerate(steps, 1):
            acc = acc + feats
            ordered = [f for f in all_feats if f in set(acc)]
            name = full_name if i == len(steps) else f"ab-cum_{i:02d}-{model}"
            exps[name] = (ordered, [])
            if prev is not None:
                cmps.append((label, feats, name, prev))
            prev = name
        plan["cumulative"] = {"experiments": exps, "comparisons": cmps, "steps": [s[0] for s in steps]}
    if "views" in protocols:
        plan["views"] = {"experiments": {full_name: (all_feats, []), f"full-{model}-views": (all_feats, ALL_VIEWS)},
                         "comparisons": [("within-molecule views (z, pct, gap)", [], f"full-{model}-views", full_name)]}
    return plan


def count_fits(plan: dict, n_folds: int, n_seeds: int) -> dict:
    seen, out = set(), {}
    for protocol, p in plan.items():
        new = [n for n in p["experiments"] if n not in seen]
        seen |= set(new)
        out[protocol] = {"experiments": len(p["experiments"]), "new_experiments": len(new),
                         "fits": len(new) * n_folds * n_seeds, "comparisons": len(p["comparisons"])}
    out["total_fits"] = sum(v["fits"] for v in out.values())
    return out


def time_probe(data, cfg, model: str, device: str, threads: int, plan: dict) -> dict:
    """Seconds per boosting round for a narrow and a wide matrix, measured with two short fits."""
    from experiments.train import build_matrix, es_fold_of, fold_rows, group_sizes
    folds = cv_folds(data)
    k = folds[0]
    rows = fold_rows(data, k, es_fold_of(k, folds), bool(cfg["train"]["drop_heldout_candidates"]),
                     dev_mode=dev_mode_of(cfg))
    y = data.meta.is_true.to_numpy(np.float32)
    gtr, ges = group_sizes(data.gcode[rows["train"]]), group_sizes(data.gcode[rows["es"]])
    key = "max_iter" if model == "hgb" else "rounds"
    out = {}
    for label, feats in (("narrow", sets.features_of(list(cfg["ablate"]["base"]))), ("wide", sets.features_of("all"))):
        x, _ = build_matrix(data, feats)
        per = {}
        for n in (20, 60):
            params = dict(cfg["train"][model], **{key: n, "early_stopping": 10 ** 6, "check_every": n})
            t0 = time.time()
            rankers.fit_predict(model, params, x[rows["train"]], y[rows["train"]], gtr, None, x[rows["es"]], y[rows["es"]],
                                ges, [], seed=1, threads=threads, device=device, log=lambda *_: None)
            per[n] = time.time() - t0
        per_round = max((per[60] - per[20]) / 40.0, 1e-4)
        out[label] = {"columns": len(feats), "seconds_per_round": per_round, "fixed_seconds": max(per[20] - 20 * per_round, 0.0)}
    return out


def project_time(plan: dict, probe: dict, n_folds: int, n_seeds: int, rounds: float) -> float:
    """Total training seconds for the experiments of a plan, interpolating the probe linearly in columns."""
    n, w = probe["narrow"], probe["wide"]
    span = max(w["columns"] - n["columns"], 1)
    seen, total = set(), 0.0
    for p in plan.values():
        for name, (feats, views) in p["experiments"].items():
            if name in seen:
                continue
            seen.add(name)
            cols = len(feats) * (1 + len(views)) if views else len(feats)
            frac = (cols - n["columns"]) / span
            per_round = n["seconds_per_round"] + frac * (w["seconds_per_round"] - n["seconds_per_round"])
            fixed = n["fixed_seconds"] + frac * (w["fixed_seconds"] - n["fixed_seconds"])
            total += n_folds * n_seeds * (max(fixed, 0.0) + rounds * max(per_round, 1e-4))
    return total


def run(cfg, model=None, protocols=None, set_kinds=None, quick=False, plan_only=False, cpu=False) -> dict:
    t0 = time.time()
    paths = cfgmod.Paths(cfg)
    acfg = cfg["ablate"]
    model = model or cfg["train"]["model"]
    protocols = [p for p in (protocols or acfg["protocols"]) if p in PROTOCOLS]
    q = acfg["quick"] if quick else {}
    seeds = [int(s) for s in (q.get("seeds") or acfg["seeds"])]
    if model == "hgb":
        seeds = seeds[:1]            # deterministic model: more seeds would repeat the same fit
    set_kinds = set_kinds or q.get("sets") or acfg["sets"]
    threads = cfgmod.train_threads(cfg)
    device, probe_gpu = rankers.resolve_device(model, threads, want_gpu=not cpu, log=util.log)
    data = load_data(paths, row_order=cfg["train"].get("row_order", "shuffled"), seed=int(cfg["seed"]))
    all_folds = cv_folds(data)
    folds = [int(f) for f in q.get("folds", all_folds) if int(f) in all_folds] if quick else all_folds
    plan = build_plan(cfg, model, protocols, set_kinds)
    counts = count_fits(plan, len(folds), len(seeds))
    out = paths.stage("ablate") / model
    out.mkdir(parents=True, exist_ok=True)
    util.log(f"ablate: model {model} on {device}, seeds {seeds}, scored folds {folds}"
             + (" (QUICK: a first look, not the full protocol)" if quick else ""))
    for protocol in protocols:
        c = counts[protocol]
        util.log(f"    {protocol:14s} {c['experiments']:3d} experiments ({c['new_experiments']} not shared with an earlier "
                 f"protocol), {c['fits']:4d} fits, {c['comparisons']} comparisons")
    util.log(f"    total {counts['total_fits']} fits")
    if plan_only:
        probe = time_probe(data, cfg, model, device, threads, plan)
        full_info = util.read_json(paths.work / "models" / f"full-{model}" / "info.json", {}) or {}
        fits = [f["best_iter"] for f in (full_info.get("fits") or {}).values()]
        stop = 0 if model == "hgb" else int(cfg["train"][model]["early_stopping"])
        rounds = (float(np.median(fits)) + stop) if fits else float(cfg["train"][model].get("rounds", cfg["train"][model].get("max_iter", 500))) / 4
        total = project_time(plan, probe, len(folds), len(seeds), rounds)
        util.log(f"ablate --plan: measured on this machine ({device}): narrow matrix {probe['narrow']['columns']} columns "
                 f"{probe['narrow']['seconds_per_round'] * 1e3:.0f} ms per round, wide {probe['wide']['columns']} columns "
                 f"{probe['wide']['seconds_per_round'] * 1e3:.0f} ms per round; assuming {rounds:.0f} rounds per fit "
                 f"({'from the trained full model' if fits else 'a guess: train the full model first for a real figure'})")
        util.log(f"ablate --plan: projected training time {util.fmt_seconds(total)} for {counts['total_fits']} fits "
                 f"(fits already on disk are not retrained)")
        util.write_json(out / f"plan{'_quick' if quick else ''}.json",
                        {"counts": counts, "probe": probe, "assumed_rounds": rounds, "projected_seconds": total,
                         "device": device, "seeds": seeds, "folds": folds})
        return {"counts": counts, "projected_seconds": total}

    models_dir = paths.stage("models")
    todo = {}
    for p in plan.values():
        todo.update(p["experiments"])
    for i, (name, (feats, views)) in enumerate(todo.items(), 1):
        run_experiment(data, cfg, name, feats, model, seeds, models_dir, folds=folds, views=views, device=device,
                       threads=threads, label=f"ablate [{i}/{len(todo)}] {name}")
    util.log(f"ablate: training done in {util.fmt_seconds(time.time() - t0)}; scoring")

    ecfg = cfg["evaluate"]
    cache = {}

    def groups_of(name):
        if name not in cache:
            pred = load_pred(paths, name)
            keep = ["group_id", "cand_key"] + [f"s{s}" for s in seeds if f"s{s}" in pred.columns]
            pred = pred[pred.fold.isin(folds)][keep]
            cache[name] = per_group(data.meta, pred, int(ecfg["k"]))
        return cache[name]

    tables = {}
    for protocol in protocols:
        rows = []
        for label, feats, with_name, without_name in plan[protocol]["comparisons"]:
            table = compare(groups_of(with_name), groups_of(without_name), ecfg, int(cfg["seed"]))
            table.insert(0, "protocol", protocol)
            table.insert(1, "set", label)
            table.insert(2, "n_features_in_set", len(feats))
            table = table.rename(columns={"mrr25_a": "mrr25_with", "mrr25_b": "mrr25_without"})
            table["with"], table["without"], table["caveat"] = with_name, without_name, caveat(feats)
            rows.append(table)
        result = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
        result["model"], result["seeds"], result["scored_folds"] = model, "|".join(map(str, seeds)), "|".join(map(str, folds))
        result["quick"] = bool(quick)
        result.to_csv(out / f"{protocol}{'_quick' if quick else ''}.csv", index=False)
        tables[protocol] = result
        direction = {"add_one": "delta = MRR@25(base + set) - MRR@25(base)",
                     "leave_one_out": "delta = MRR@25(full) - MRR@25(full without set): what only this set supplies",
                     "cumulative": "delta = MRR@25(this step) - MRR@25(previous step)",
                     "views": "delta = MRR@25(full + views) - MRR@25(full)"}[protocol]
        util.log(f"ablate: {protocol}: {direction}")
        if len(result):
            print(fmt(result[["set", "n_features_in_set", "regime", "stratum", "n_molecules", "mrr25_with", "mrr25_without",
                              "delta", "ci_lo", "ci_hi", "seed_sd", "verdict"]]), flush=True)
            if legend(result):
                print(legend(result), flush=True)
    util.write_stage(paths, "ablate", cfg, t0, model=model, device=device, gpu_probe=probe_gpu, protocols=protocols,
                     seeds=seeds, folds=folds, quick=bool(quick), counts=counts, set_kinds=list(set_kinds),
                     dev_sample=dev_mode_of(cfg))
    return tables


def list_sets() -> None:
    all_sets = sets.all_sets()
    print(f"{len(all_sets)} sets from {sets.LEDGER.name} ({len(all_sets['all'])} ranker features):")
    for name, feats in all_sets.items():
        print(f"  {name:36s} {len(feats):4d}  {', '.join(feats[:3])}{', ...' if len(feats) > 3 else ''}")
    print("cumulative order (cheap to expensive):")
    for label, feats in sets.cumulative_steps():
        print(f"  {label:52s} {len(feats):4d}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m experiments ablate", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="YAML merged over experiments/default.yaml")
    ap.add_argument("--model", choices=rankers.MODELS, default=None, help="default: train.model (xgb)")
    ap.add_argument("--protocols", nargs="*", choices=PROTOCOLS, default=None)
    ap.add_argument("--sets", nargs="*", default=None, help="families, cross, groups, all, or set names (default: ablate.sets)")
    ap.add_argument("--quick", action="store_true", help="ablate.quick: one seed, families, two scored folds")
    ap.add_argument("--plan", action="store_true", help="count the fits, time two short ones, project the total; train nothing else")
    ap.add_argument("--list-sets", action="store_true", help="print every feature set and exit")
    ap.add_argument("--cpu", action="store_true", help="do not try the GPU")
    args = ap.parse_args(argv)
    if args.list_sets:
        list_sets()
        return 0
    run(cfgmod.load(args.config), args.model, args.protocols, args.sets, args.quick, args.plan, args.cpu)
    return 0
