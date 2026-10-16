"""SHAP and SHAP interaction values for the full model of a finished run. For the training laptop.

    python -I experiments/analysis/laptop_shap.py --work data\\experiments\\main --out data\\experiments\\main\\shap
        [--device cuda] [--seed 11] [--folds 1 2 3 4 5] [--interaction-rows 30000] [--batch 1500]

The run saved scores, not boosters, so the script first retrains the full model's fits for one seed
(426 features, the stored row order and every setting of experiments/rankers.py, as the run did),
saves each booster, and checks that its out-of-fold scores reproduce the stored parts
(models/full-xgb/parts/cv_f<k>_s<seed>.npy). Reproduction is reported, not assumed; if it fails the
SHAP tables describe a model of the same recipe, and reproduction.json says so.

Then, on every scored row of each fold (its own model):

    shap_features.csv       per feature and stratum x regime: mean |SHAP|; mean within-pool standard
                            deviation of SHAP (what can reorder a pool: zero for a molecule-level
                            feature unless it acts through interactions); mean SHAP(truth) - SHAP(best
                            decoy) (which features push the truth above its strongest competitor)
    shap_families.csv       the same summed per family

and, on --interaction-rows rows (every natural-product row first, then random Enveda-180 rows):

    shap_interactions_family.csv   family x family mean |interaction| (off-diagonal = acting in combination)
    shap_interactions_pairs.csv    for every molecule-level feature (F1, F2) its 15 strongest partners,
                                   with the within-pool spread of the interaction (pair-level effect)

Resumable: boosters, per-fold SHAP summaries and interaction batches are written as they finish and a
rerun skips them. Estimated on the laptop (RTX 5070 Ti, 32 GB): five fits about 5 min (the run's
median was 50 s per fit), SHAP for 1.4 M rows 2 to 5 min, interactions for 30,000 rows 10 to 40 min;
peak memory about 9 GB (the 2.8 GB feature matrix, its fold slices, one SHAP block); disk under 200 MB.
These are estimates; the script prints its rates.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.analysis.common import FAMILIES, Timer, Work, family_of, write_json  # noqa: E402

NP = ("np", "np_dev")


def train_fold(data, cfg, k: int, seed: int, device: str, threads: int, model_path: Path):
    import xgboost as xgb
    from experiments.rankers import _qid
    from experiments.train import cv_folds, es_fold_of, fold_rows, group_sizes
    folds = cv_folds(data)
    rows = fold_rows(data, k, es_fold_of(k, folds), bool(cfg["train"]["drop_heldout_candidates"]), dev_mode="score_flagged")
    if model_path.exists():
        bst = xgb.Booster()
        bst.load_model(str(model_path))
        return bst, rows
    p = dict(cfg["train"]["xgb"])
    params = {"objective": p["objective"], "eval_metric": "map@25-", "tree_method": "hist", "device": device,
              "eta": float(p["eta"]), "max_depth": int(p["max_depth"]), "min_child_weight": float(p["min_child_weight"]),
              "subsample": float(p["subsample"]), "colsample_bytree": float(p["colsample_bytree"]),
              "lambda": float(p["reg_lambda"]), "max_bin": int(p["max_bin"]),
              "lambdarank_pair_method": p["lambdarank_pair_method"],
              "lambdarank_num_pair_per_sample": int(p["lambdarank_num_pair_per_sample"]),
              "seed": int(seed), "nthread": int(threads), "verbosity": 0}
    y = data.meta.is_true.to_numpy(np.float32)
    gtr, ges = group_sizes(data.gcode[rows["train"]]), group_sizes(data.gcode[rows["es"]])
    dtr = xgb.QuantileDMatrix(data.x[rows["train"]], label=y[rows["train"]], qid=_qid(gtr), weight=np.ones(len(gtr), np.float32),
                              max_bin=int(p["max_bin"]), nthread=threads)
    des = xgb.QuantileDMatrix(data.x[rows["es"]], label=y[rows["es"]], qid=_qid(ges), ref=dtr, max_bin=int(p["max_bin"]), nthread=threads)
    bst = xgb.train(params, dtr, int(p["rounds"]), evals=[(des, "es")], early_stopping_rounds=int(p["early_stopping"]), verbose_eval=False)
    best = int(bst.best_iteration)
    bst = bst[: best + 1]                                  # keep the trees the run scored with
    model_path.parent.mkdir(parents=True, exist_ok=True)
    bst.save_model(str(model_path))
    return bst, rows


def group_stats(meta: pd.DataFrame, phi: np.ndarray, names: list, score: np.ndarray) -> pd.DataFrame:
    """Per (regime, stratum) and feature: mean |phi|, mean within-group sd of phi, mean phi(truth) - phi(best decoy)."""
    codes, _ = pd.factorize(meta.group_id)
    n_g = codes.max() + 1
    cnt = np.bincount(codes, minlength=n_g).astype(float)
    is_true = meta.is_true.to_numpy()
    s = np.where(is_true, -np.inf, score)
    best = np.full(n_g, -1)
    order = np.lexsort((-s, codes))
    first = np.r_[True, codes[order][1:] != codes[order][:-1]]
    best[codes[order][first]] = order[first]
    truth = np.full(n_g, -1)
    truth[codes[is_true]] = np.flatnonzero(is_true)
    gfirst = np.r_[True, codes[1:] != codes[:-1]]
    g_reg = meta.regime.to_numpy()[gfirst]
    g_str = meta.stratum.to_numpy()[gfirst]
    rows = []
    for j, n in enumerate(names):
        v = phi[:, j].astype(np.float64)
        mean_g = np.bincount(codes, v, n_g) / cnt
        sd_g = np.sqrt(np.maximum(np.bincount(codes, v * v, n_g) / cnt - mean_g ** 2, 0))
        gap = v[truth] - v[best]
        absv = np.bincount(codes, np.abs(v), n_g) / cnt
        rows.append(pd.DataFrame({"feature": n, "regime": g_reg, "stratum": g_str, "abs": absv, "within_sd": sd_g, "truth_minus_top": gap}))
    t = pd.concat(rows, ignore_index=True)
    return t.groupby(["feature", "regime", "stratum"]).agg(n_groups=("abs", "size"), mean_abs_shap=("abs", "mean"),
                                                           within_pool_sd=("within_sd", "mean"),
                                                           truth_minus_top_decoy=("truth_minus_top", "mean")).reset_index()


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=None, help="the YAML the run used on top of default.yaml (none for the full run)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=0, help="0 = physical cores")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--stored-parts", default=None, help="the run's full-xgb parts folder (default <work>/models/full-xgb/parts)")
    ap.add_argument("--folds", type=int, nargs="*", default=None)
    ap.add_argument("--interaction-rows", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=1500)
    args = ap.parse_args()
    work, out, log = Path(args.work), Path(args.out), Timer()
    out.mkdir(parents=True, exist_ok=True)
    import xgboost as xgb
    from experiments import config as cfgmod
    from experiments.train import cv_folds, load_data
    from experiments.util import stable_hash
    cfg = cfgmod.load(args.config)
    threads = args.threads or cfgmod.train_threads(cfg)
    data = load_data(Work(work), row_order="stored")           # the run's order, to reproduce its models
    names = list(data.names)
    folds = args.folds or cv_folds(data)
    repro, summaries, inter_pool = {}, [], []
    for k in folds:
        t0 = time.time()
        bst, rows = train_fold(data, cfg, k, args.seed, args.device, threads, out / "models" / f"full_f{k}_s{args.seed}.ubj")
        bst.set_param({"device": args.device})
        te = rows["test"]
        dte = xgb.DMatrix(data.x[te], nthread=threads)
        score = bst.predict(dte).astype(np.float32)
        stored = Path(args.stored_parts or work / "models" / "full-xgb" / "parts") / f"cv_f{k}_s{args.seed}.npy"
        if stored.exists():
            ref = np.load(stored, mmap_mode="r")
            repro[f"fold{k}"] = {"max_abs_diff": float(np.max(np.abs(score - ref))),
                                 "spearman": float(pd.Series(score).corr(pd.Series(np.asarray(ref)), method="spearman")),
                                 "trees": int(bst.num_boosted_rounds())}
        log(f"fold {k}: model ready in {time.time() - t0:.0f} s; reproduction {repro.get(f'fold{k}')}")
        part = out / f"shap_fold{k}.parquet"
        if not part.exists():
            phis = []
            for b in range(0, len(te), 200_000):
                d = xgb.DMatrix(data.x[te[b:b + 200_000]], nthread=threads)
                phis.append(bst.predict(d, pred_contribs=True)[:, :-1].astype(np.float32))
            phi = np.vstack(phis)
            group_stats(data.meta.iloc[te].reset_index(drop=True), phi, names, score).to_parquet(part, index=False)
            log(f"fold {k}: SHAP for {len(te):,} rows")
        summaries.append(pd.read_parquet(part))
        m = data.meta.iloc[te]
        inter_pool.append(pd.DataFrame({"row": te, "fold": k, "np": m.stratum.isin(NP).to_numpy(), "group_id": m.group_id.to_numpy()}))
    write_json(out / "reproduction.json", {"seed": args.seed, "folds": repro,
                                           "note": "max_abs_diff 0 means the booster reproduces the run's scores exactly"})
    s = pd.concat(summaries, ignore_index=True)
    feat = s.groupby(["feature", "regime", "stratum"]).apply(
        lambda g: pd.Series({"n_groups": g.n_groups.sum(),
                             **{c: np.average(g[c], weights=g.n_groups) for c in ("mean_abs_shap", "within_pool_sd", "truth_minus_top_decoy")}}),
        include_groups=False).reset_index()
    feat["family"] = feat.feature.map(family_of)
    feat.to_csv(out / "shap_features.csv", index=False)
    fam = feat.groupby(["family", "regime", "stratum"])[["mean_abs_shap", "within_pool_sd", "truth_minus_top_decoy"]].sum().reset_index()
    fam.to_csv(out / "shap_families.csv", index=False)
    log("SHAP summaries written")

    pool = pd.concat(inter_pool, ignore_index=True)
    rng = np.random.default_rng(20261017)
    np_groups = pool[pool.np]
    rest = pool[~pool.np]
    n_rest = max(0, args.interaction_rows - len(np_groups))
    keep_g = rng.choice(rest.group_id.unique(), size=min(rest.group_id.nunique(), max(1, n_rest // 110)), replace=False)
    chosen = pd.concat([np_groups, rest[rest.group_id.isin(keep_g)]]).head(args.interaction_rows)
    fam_idx = {f: [i for i, n in enumerate(names) if family_of(n) == f] for f in FAMILIES}
    mol_feats = [i for i, n in enumerate(names) if family_of(n) in ("f1_qa", "f2_qc")]
    acc_fam = np.zeros((len(FAMILIES), len(FAMILIES)))
    acc_pair = np.zeros((len(mol_feats), len(names)))
    acc_pair_within = np.zeros((len(mol_feats), len(names)))
    n_rows, n_groups_seen = 0, 0
    for k, part in chosen.groupby("fold"):
        bst, _ = train_fold(data, cfg, k, args.seed, args.device, threads, out / "models" / f"full_f{k}_s{args.seed}.ubj")
        bst.set_param({"device": args.device})
        for gid_block in np.array_split(part.group_id.unique(), max(1, len(part) // args.batch)):
            blk = part[part.group_id.isin(gid_block)]
            cache = out / "interactions" / f"f{k}_{stable_hash(*sorted(gid_block))}.npz"
            if cache.exists():
                z = np.load(cache)
                fam_m, pair_m, within_m, nr, ng = z["fam"], z["pair"], z["within"], int(z["n_rows"]), int(z["n_groups"])
            else:
                t0 = time.time()
                phi = bst.predict(xgb.DMatrix(data.x[blk.row.to_numpy()], nthread=threads), pred_interactions=True)[:, :-1, :-1]
                a = np.abs(phi)
                fam_m = np.array([[a[:, fam_idx[f1]][:, :, fam_idx[f2]].sum(axis=(1, 2)).mean() for f2 in FAMILIES] for f1 in FAMILIES])
                pair_m = a[:, mol_feats, :].mean(axis=0)
                codes = pd.factorize(blk.group_id.to_numpy())[0]
                within = np.zeros((len(mol_feats), len(names)))
                for g in np.unique(codes):
                    sl = phi[codes == g][:, mol_feats, :]
                    within += sl.std(axis=0)
                within_m = within / max(1, len(np.unique(codes)))
                nr, ng = len(blk), len(np.unique(codes))
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.savez(cache, fam=fam_m, pair=pair_m, within=within_m, n_rows=nr, n_groups=ng)
                log(f"interactions: fold {k}, {nr} rows in {time.time() - t0:.0f} s")
            acc_fam += fam_m * nr
            acc_pair += pair_m * nr
            acc_pair_within += within_m * ng
            n_rows += nr
            n_groups_seen += ng
    acc_fam /= max(n_rows, 1)
    pd.DataFrame(acc_fam, index=FAMILIES, columns=FAMILIES).to_csv(out / "shap_interactions_family.csv")
    pair = acc_pair / max(n_rows, 1)
    within = acc_pair_within / max(n_groups_seen, 1)
    rows = []
    for a_i, i in enumerate(mol_feats):
        order = np.argsort(-pair[a_i])
        order = [j for j in order if j != i][:15]
        for j in order:
            rows.append({"feature": names[i], "partner": names[j], "partner_family": family_of(names[j]),
                         "mean_abs_interaction": pair[a_i, j], "within_pool_sd": within[a_i, j], "self_main_effect": pair[a_i, i]})
    pd.DataFrame(rows).to_csv(out / "shap_interactions_pairs.csv", index=False)
    write_json(out / "shap_run.json", {"rows_with_interactions": n_rows, "groups_with_interactions": n_groups_seen,
                                       "natural_product_rows": int(chosen.np.sum()), "device": args.device, "threads": threads})
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
