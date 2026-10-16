"""Part 1(b): what the evaluation pools look like, and how far a ranker gets without any spectrum.

    python -I experiments/analysis/conditions.py --work <run>/experiments/main --out <dir> [--rounds 300] [--skip-rankers]

Tables (CSV under --out, summary in conditions.json):

- pool_composition.csv  candidates per pool by source tier, per query stratum (class2 pools; the
                        class1_strict pool of a molecule holds the same candidates), and window sizes
- reference_spectra.csv share of truths and of decoys (by tier) with a visible reference spectrum,
                        per regime and stratum
- coconut.csv           COCONUT membership of truths and decoys per stratum. Membership is read from
                        the run's COCONUT index (proxy = hash of the first InChIKey block as COCONUT
                        stores it), matched against each candidate's metric key and, for training
                        structures, the InChIKey blocks stored in train.parquet. A COCONUT-tier
                        decoy is a member by construction; how many of those the key match finds is
                        the method's recall, reported.
- rules.csv             MRR@25 of fixed spectrum-free rules (ties averaged, as the metric module does)
- full_model_ahead.csv  for the full model's out-of-fold scores, which decoys sit above the truth:
                        by tier, COCONUT membership and reference spectra
- leak_rankers.csv      LightGBM lambdarank, cross-fitted on the harness folds, on spectrum-free
                        columns only: the seven priors; COCONUT membership and library presence; both.
                        Rows are shuffled inside each group first, so ties cannot favour the truth
                        (it is row 0 of every group in the feature table).

Nothing here trains on a GPU; the rankers use 11 columns or fewer and take minutes on 4 cores.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.analysis.common import Timer, load_columns, load_meta, parser, write_json  # noqa: E402

STRATA = ["np", "np_dev", "e180_xref", "e180", "e180_dev"]
PRIORS = ["cs_prior_formula_logn", "cs_prior_max_tanimoto", "cs_prior_ringsys_logn", "cs_prior_scaffold_logn",
          "pm_pool_formula_share", "pl_ref_n_spectra", "pl_ref_n_sources"]


def coconut_membership(work: Path, pools: pd.DataFrame) -> tuple[np.ndarray, dict]:
    from experiments.candidates import hash_strings
    proxy = np.unique(np.asarray(np.load(work.parent / "cand_db" / "coconut" / "proxy.npy", mmap_mode="r")))
    structs = pd.read_parquet(work / "split" / "structures.parquet", columns=["metric_key", "stored_keys"])
    stored = structs.set_index("metric_key").stored_keys
    by_key = np.isin(hash_strings(pools.cand_key.to_numpy(object)), proxy)
    st = pools.cand_key.map(stored).fillna("")
    exploded = st.str.split("|").explode()
    exploded = exploded[exploded.str.len() > 0]
    hit = pd.Series(np.isin(hash_strings(exploded.to_numpy(object)), proxy), index=exploded.index)
    by_stored = hit.groupby(level=0).any().reindex(pools.index, fill_value=False).to_numpy()
    tier_c = pools.tier.eq("coconut").to_numpy()
    member = by_key | by_stored | tier_c
    info = {"coconut_index_distinct_proxies": int(proxy.size),
            "recall_on_coconut_tier_by_key_match": float((by_key | by_stored)[tier_c].mean()),
            "members_found_only_through_stored_inchikey": int((by_stored & ~by_key).sum())}
    return member, info


def rr_table(meta: pd.DataFrame, score: np.ndarray, label: str) -> pd.DataFrame:
    from experiments.metric import group_rr
    g = group_rr(meta.group_id.to_numpy(), score, meta.is_true.to_numpy(), k=25)
    first = meta.drop_duplicates("group_id").set_index("group_id")
    t = first[["regime", "stratum", "fold"]].join(g[["rr"]])
    t = t[t.fold >= 0]
    rows = []
    for (regime, stratum), part in t.groupby(["regime", "stratum"]):
        rows.append({"rule": label, "regime": regime, "stratum": stratum, "n_molecules": len(part), "mrr25": part.rr.mean()})
    for regime, part in t[t.stratum.isin(["np", "e180", "e180_xref"])].groupby("regime"):
        rows.append({"rule": label, "regime": regime, "stratum": "all", "n_molecules": len(part), "mrr25": part.rr.mean()})
    return pd.DataFrame(rows)


def leak_rankers(meta: pd.DataFrame, cols: dict, rounds: int, log) -> pd.DataFrame:
    import lightgbm as lgb
    from experiments.evaluate import per_group, summarize
    from experiments.train import es_fold_of, fold_rows, group_sizes, make_data
    rng = np.random.default_rng(20261017)
    codes = pd.factorize(meta.group_id)[0]
    order = np.lexsort((rng.random(len(meta)), codes))          # shuffle inside groups, groups stay contiguous
    m = meta.iloc[order].reset_index(drop=True)
    sets = {"priors (7)": PRIORS, "COCONUT + library presence (3)": ["in_coconut", "has_ref", "n_ref_visible"],
            "priors + COCONUT + library presence (10)": PRIORS + ["in_coconut", "has_ref", "n_ref_visible"]}
    out = []
    for label, names in sets.items():
        x = np.column_stack([cols[n][order] for n in names]).astype(np.float32)
        data = make_data(m, x, names)
        folds = sorted(int(f) for f in data.groups.fold.unique() if f >= 1)
        score = np.full(len(m), np.nan, np.float32)
        y = m.is_true.to_numpy(np.float32)
        for k in folds:
            r = fold_rows(data, k, es_fold_of(k, folds), True)
            tr, es, te = r["train"], r["es"], r["test"]
            model = lgb.LGBMRanker(objective="lambdarank", n_estimators=rounds, learning_rate=0.05, num_leaves=31,
                                   min_child_samples=40, lambdarank_truncation_level=25, n_jobs=4, verbose=-1,
                                   random_state=11)
            model.fit(x[tr], y[tr], group=group_sizes(data.gcode[tr]), eval_set=[(x[es], y[es])],
                      eval_group=[group_sizes(data.gcode[es])], eval_at=[25],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
            score[te] = model.predict(x[te], num_iteration=model.best_iteration_)
            log(f"  {label}: fold {k} done ({model.best_iteration_} rounds)")
        pred = m[["group_id", "cand_key", "fold"]].assign(s11=score)[m.fold.to_numpy() >= 1]
        pg = per_group(m, pred, 25)
        s = summarize(pg, {"bootstrap": 1000, "ci": 0.95}, 0)
        s.insert(0, "ranker", label)
        out.append(s[["ranker", "regime", "stratum", "n_molecules", "mrr25", "ci_lo", "ci_hi", "hit1", "mrr25_window_est"]])
    return pd.concat(out, ignore_index=True)


def main() -> int:
    ap = parser(__doc__)
    ap.add_argument("--rounds", type=int, default=300)
    ap.add_argument("--skip-rankers", action="store_true")
    args = ap.parse_args()
    work, out, log = Path(args.work), Path(args.out), Timer()
    out.mkdir(parents=True, exist_ok=True)
    meta = load_meta(work, out)
    pools = pd.read_parquet(work / "pools" / "pools.parquet", columns=["molecule_id", "cand_key", "tier", "is_true", "in_train"])
    ps = pd.read_parquet(work / "pools" / "pool_stats.parquet")
    log("COCONUT membership")
    member, cinfo = coconut_membership(work, pools)
    pools["in_coconut"] = member
    key = pools.set_index(["molecule_id", "cand_key"]).in_coconut
    meta["in_coconut"] = key.reindex(pd.MultiIndex.from_arrays([meta.molecule_id, meta.cand_key])).to_numpy(bool)
    strat = meta.drop_duplicates("molecule_id").set_index("molecule_id").stratum
    summary = {"coconut_membership_method": cinfo}

    log("pool composition")
    c2 = meta[meta.regime == "class2"]
    comp = []
    for s in STRATA:
        part = c2[c2.stratum == s]
        n_mol = part.molecule_id.nunique()
        dec = part[~part.is_true]
        row = {"stratum": s, "n_molecules": n_mol, "median_pool": part.groupby("molecule_id").size().median()}
        for t in ("train", "coconut", "pubchem"):
            row[f"mean_{t}_decoys"] = (dec.tier == t).sum() / n_mol
        mids = part.molecule_id.unique()
        w = ps.set_index("molecule_id").loc[mids]
        for c in ("w_train", "w_coconut", "w_pubchem", "w_pubchem_same_formula"):
            row[f"median_{c}"] = float(w[c].median())
        row["mean_same_formula_decoys"] = dec.same_formula.sum() / n_mol
        comp.append(row)
    comp = pd.DataFrame(comp)
    comp.to_csv(out / "pool_composition.csv", index=False)

    log("reference spectra")
    ref = []
    for (regime, s), part in meta.groupby(["regime", "stratum"]):
        tr, dec = part[part.is_true], part[~part.is_true]
        row = {"regime": regime, "stratum": s, "n_groups": len(tr), "truth_has_ref": tr.has_ref.mean(),
               "decoy_has_ref": dec.has_ref.mean(), "truth_median_n_ref": tr.n_ref_visible.median(),
               "decoy_with_ref_median_n_ref": dec[dec.has_ref].n_ref_visible.median()}
        for t in ("train", "coconut", "pubchem"):
            row[f"decoy_has_ref_{t}"] = dec[dec.tier == t].has_ref.mean()
        ref.append(row)
    ref = pd.DataFrame(ref)
    ref.to_csv(out / "reference_spectra.csv", index=False)

    log("COCONUT")
    coc = []
    for s in STRATA:
        part = c2[c2.stratum == s]
        tr, dec = part[part.is_true], part[~part.is_true]
        n_mol = part.molecule_id.nunique()
        row = {"stratum": s, "truth_in_coconut": tr.in_coconut.mean(), "decoy_in_coconut": dec.in_coconut.mean(),
               "mean_coconut_members_per_pool_incl_truth": part.in_coconut.sum() / n_mol,
               "mean_coconut_members_without_ref_per_pool": (part.in_coconut & ~part.has_ref).sum() / n_mol}
        for t in ("train", "coconut", "pubchem"):
            row[f"decoy_in_coconut_{t}"] = dec[dec.tier == t].in_coconut.mean()
        coc.append(row)
    coc = pd.DataFrame(coc)
    coc.to_csv(out / "coconut.csv", index=False)

    log("spectrum-free rules")
    hr = meta.has_ref.to_numpy(float)
    ic = meta.in_coconut.to_numpy(float)
    it = meta.in_train.to_numpy(float)
    rules = pd.concat([
        rr_table(meta, np.zeros(len(meta)), "random order (all tied)"),
        rr_table(meta, -hr, "no visible reference spectrum first"),
        rr_table(meta, ic, "COCONUT members first"),
        rr_table(meta, ic - 2 * hr, "COCONUT members without reference spectrum first"),
        rr_table(meta, it - 2 * hr, "training structure without visible spectrum first (evaluation artefact)"),
    ], ignore_index=True)
    rules.to_csv(out / "rules.csv", index=False)

    log("what the full model puts above the truth")
    pred = pd.read_parquet(work / "models" / "full-xgb" / "pred.parquet")
    sc = [c for c in pred.columns if c.startswith("s") and c[1:].isdigit()]
    pred["score"] = pred[sc].mean(axis=1)
    j = meta.merge(pred[["group_id", "cand_key", "score"]], on=["group_id", "cand_key"])
    tscore = j[j.is_true].set_index("group_id").score
    j["ahead"] = (~j.is_true) & (j.score > j.group_id.map(tscore))
    ahead = []
    for (regime, s), part in j.groupby(["regime", "stratum"]):
        dec = part[~part.is_true]
        n_mol = part.group_id.nunique()
        row = {"regime": regime, "stratum": s, "n_molecules": n_mol, "mean_decoys_ahead": dec.ahead.sum() / n_mol}
        for t in ("train", "coconut", "pubchem"):
            d = dec[dec.tier == t]
            row[f"p_ahead_{t}"] = d.ahead.mean()
        row["p_ahead_in_coconut"] = dec[dec.in_coconut].ahead.mean()
        row["p_ahead_not_coconut"] = dec[~dec.in_coconut].ahead.mean()
        row["p_ahead_has_ref"] = dec[dec.has_ref].ahead.mean()
        row["p_ahead_no_ref"] = dec[~dec.has_ref].ahead.mean()
        row["share_of_ahead_in_coconut"] = dec[dec.ahead].in_coconut.mean() if dec.ahead.any() else np.nan
        ahead.append(row)
    ahead = pd.DataFrame(ahead)
    ahead.to_csv(out / "full_model_ahead.csv", index=False)

    if not args.skip_rankers:
        log("spectrum-free LightGBM rankers")
        x = load_columns(work, PRIORS)
        cols = {n: x[:, i] for i, n in enumerate(PRIORS)}
        cols.update(in_coconut=meta.in_coconut.to_numpy(np.float32), has_ref=meta.has_ref.to_numpy(np.float32),
                    n_ref_visible=meta.n_ref_visible.to_numpy(np.float32))
        lr = leak_rankers(meta, cols, args.rounds, log)
        lr.to_csv(out / "leak_rankers.csv", index=False)
    write_json(out / "conditions.json", summary)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    for name, t in [("composition", comp), ("reference spectra", ref), ("COCONUT", coc), ("rules", rules), ("ahead", ahead)]:
        print(f"\n== {name}\n{t.round(4).to_string(index=False)}")
    if not args.skip_rankers:
        print(f"\n== leak rankers\n{lr.round(4).to_string(index=False)}")
    print(summary)
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
