"""Cross-fitting, the three rankers behind one interface, and the evaluation arithmetic."""
import numpy as np
import pandas as pd
import pytest

from experiments import config as cfgmod
from experiments import evaluate as ev
from experiments import rankers, sets, train

FEATS = ["cf_exp_int_d1", "pm_mass_abs_z", "cs_sk_n_rings", "qa_cmp_n_spectra", "pl_ref_n_spectra"]    # real ledger names


def _data(n_mol=150, pool=12, seed=0, signal=1.6):
    """Synthetic pair rows: one informative pair feature, noise elsewhere, some NaN, folds -1..3, two regimes."""
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(n_mol):
        fold = [-1, 0, 1, 2, 3][m % 5]
        stratum = ["np", "e180_xref", "e180"][m % 3]
        for regime in (["class2", "class1_strict"] if stratum != "e180" else ["class2"]):
            truth = int(rng.integers(pool))
            for c in range(pool):
                rows.append(dict(molecule_id=f"m{m:03d}", regime=regime, group_id=f"m{m:03d}|{regime}", cand_key=f"m{m:03d}c{c:02d}",
                                 is_true=c == truth, same_formula=c % 2 == 0 or c == truth, source_lib="enveda-180",
                                 stratum=stratum, fold=fold, role="cv", cand_fold=-9, tier="pubchem", in_train=False,
                                 has_ref=False, n_ref_visible=0.0, pool_size=pool, ht_weight=1.0 + 20.0 * (c % 3 == 0),
                                 truth_in_window=m % 10 != 0))
    meta = pd.DataFrame(rows)
    x = rng.normal(size=(len(meta), len(FEATS))).astype(np.float32)
    x[:, 0] += signal * meta.is_true.to_numpy()
    x[:, 3] = np.repeat(rng.normal(size=meta.group_id.nunique()), pool)      # a molecule-level column
    x[rng.random(x.shape) < 0.05] = np.nan
    return train.make_data(meta, x, FEATS, plan_id="synthetic")


@pytest.fixture(scope="module")
def data():
    return _data()


@pytest.fixture(scope="module")
def cfg():
    return cfgmod.load(overrides={
        "train": {"xgb": {"rounds": 60, "early_stopping": 15, "max_depth": 3, "eta": 0.2, "max_bin": 32, "min_child_weight": 1.0},
                  "lgb": {"rounds": 60, "early_stopping": 15, "num_leaves": 7, "min_data_in_leaf": 5, "learning_rate": 0.2},
                  "hgb": {"max_iter": 40, "check_every": 10, "min_samples_leaf": 5, "learning_rate": 0.2}},
        "evaluate": {"bootstrap": 400, "min_molecules": 10}})


def test_data_needs_contiguous_groups_with_one_truth(data):
    assert len(data.groups) == data.meta.group_id.nunique()
    shuffled = data.meta.sample(frac=1.0, random_state=1)
    with pytest.raises(ValueError, match="contiguous"):
        train.make_data(shuffled, data.x, FEATS)
    two = data.meta.copy()
    two.loc[1, "is_true"] = True
    two.loc[0, "is_true"] = True
    with pytest.raises(ValueError, match="exactly one"):
        train.make_data(two, data.x, FEATS)


def test_fold_rows_never_mix_training_stopping_and_scoring(data):
    folds = train.cv_folds(data)
    assert folds == [1, 2, 3] and [train.es_fold_of(k, folds) for k in folds] == [2, 3, 1]
    fold = data.meta.fold.to_numpy()
    for k in folds:
        es = train.es_fold_of(k, folds)
        r = train.fold_rows(data, k, es, True)
        assert set(fold[r["test"]]) == {k} and set(fold[r["es"]]) == {es}
        assert set(fold[r["train"]]) == set([-1] + folds) - {k, es}
        assert 0 not in set(fold[r["train"]]) | set(fold[r["es"]]) | set(fold[r["test"]])      # the holdout is untouched
        mol = data.meta.molecule_id.to_numpy()
        assert not set(mol[r["train"]]) & set(mol[r["test"]]) and not set(mol[r["train"]]) & set(mol[r["es"]])
        assert len(r["test"]) == int((fold == k).sum())                                        # whole pools are scored
    final = train.fold_rows(data, 2, 2, True, final=True)
    assert set(fold[final["test"]]) == {0} and set(fold[final["es"]]) == {2}
    assert set(fold[final["train"]]) == {-1, 1, 3}


def test_training_rows_whose_candidate_is_a_heldout_truth_are_dropped():
    data = _data(n_mol=40)
    meta = data.meta.copy()
    train_decoys = np.flatnonzero((meta.fold == 3) & ~meta.is_true)[:30]
    meta.loc[train_decoys[:10], "cand_fold"] = 1           # truth of a scored molecule
    meta.loc[train_decoys[10:20], "cand_fold"] = 0         # truth of a holdout molecule
    meta.loc[train_decoys[20:30], "cand_fold"] = 3         # truth of another training molecule: stays
    meta.loc[meta.is_true, "cand_fold"] = meta.loc[meta.is_true, "fold"]
    d2 = train.make_data(meta, data.x, FEATS)
    kept = set(train.fold_rows(d2, 1, 2, True)["train"])
    assert not kept & set(train_decoys[:20]) and set(train_decoys[20:30]) <= kept
    assert set(np.flatnonzero((meta.fold == 3) & meta.is_true)) <= kept          # a molecule's own truth is never dropped
    assert set(train_decoys[:20]) <= set(train.fold_rows(d2, 1, 2, False)["train"])
    assert set(np.flatnonzero(meta.fold == 1)) == set(train.fold_rows(d2, 1, 2, True)["test"])   # scored pools are whole


@pytest.mark.parametrize("model", rankers.MODELS)
def test_each_ranker_learns_and_is_cross_fitted(model, data, cfg, tmp_path):
    info = train.run_experiment(data, cfg, f"t-{model}", FEATS, model, [1, 2], tmp_path, device="cpu", threads=2)
    assert info["fits_trained_this_run"] == 6 and len(info["fits"]) == 6
    pred = pd.read_parquet(tmp_path / f"t-{model}" / "pred.parquet")
    cv_rows = int((data.meta.fold >= 1).sum())
    assert len(pred) == cv_rows and pred[["s1", "s2"]].notna().all().all()
    assert set(pred.fold) == {1, 2, 3}
    pg = ev.per_group(data.meta, pred)
    assert len(pg) == int((data.groups.fold >= 1).sum())
    assert pg.rr.mean() > 0.5                                       # chance on a pool of 12 is about 0.26
    again = train.run_experiment(data, cfg, f"t-{model}", FEATS, model, [1, 2], tmp_path, device="cpu", threads=2)
    assert again["fits_trained_this_run"] == 0                      # resumed: nothing retrained
    with pytest.raises(RuntimeError, match="other settings"):
        train.run_experiment(data, cfg, f"t-{model}", FEATS[:3], model, [1], tmp_path, device="cpu", threads=2)


@pytest.mark.parametrize("model", rankers.MODELS)
def test_each_ranker_survives_a_column_that_is_nan_in_every_training_row(model, data, cfg):
    r = train.fold_rows(data, 1, 2, True)
    x = data.x.copy()
    x[r["train"], 2] = np.nan                                       # what a small fold did to HGB in the smoke run
    gtr, ges = train.group_sizes(data.gcode[r["train"]]), train.group_sizes(data.gcode[r["es"]])
    y = data.meta.is_true.to_numpy(np.float32)
    fit = rankers.fit_predict(model, dict(cfg["train"][model]), x[r["train"]], y[r["train"]], gtr, None,
                              x[r["es"]], y[r["es"]], ges, [x[r["test"]]], seed=1, threads=2)
    assert len(fit.scores[0]) == len(r["test"]) and np.isfinite(fit.scores[0]).all()


def test_final_scores_only_the_holdout_and_averages_the_models(data, cfg, tmp_path):
    train.run_experiment(data, cfg, "t-final", FEATS, "lgb", [1], tmp_path, device="cpu", threads=2, final=True)
    pred = pd.read_parquet(tmp_path / "t-final" / "pred_final.parquet")
    assert set(pred.fold) == {0} and len(pred) == int((data.meta.fold == 0).sum())
    assert len(list((tmp_path / "t-final" / "parts").glob("final_f*_s1.npy"))) == 3
    assert not (tmp_path / "t-final" / "pred.parquet").exists()


def test_views_are_computed_within_groups(data):
    x, names = train.build_matrix(data, FEATS, ["z", "pct"])
    level = sets.level_of()
    within = [f for f in FEATS if level[f] in ("candidate", "pair")]
    assert names == FEATS + [f"{f}__{v}" for f in within for v in ("z", "pct")]
    assert x.shape == (len(data.meta), len(names))
    col = names.index("cf_exp_int_d1__pct")
    g = data.meta.group_id.to_numpy() == data.meta.group_id.iloc[0]
    raw = data.x[g, 0]
    ok = np.isfinite(raw)
    assert np.allclose(x[g, col][ok], pd.Series(raw[ok]).rank(pct=True).to_numpy())
    same, same_names = train.build_matrix(data, FEATS)
    assert same is data.x and same_names == FEATS


def _pg(n=200, shift=0.0, seed=0, regimes=("class2",)):
    rng = np.random.default_rng(seed)
    rows = []
    for regime in regimes:
        for i in range(n):
            base = rng.choice([1.0, 0.5, 1 / 3, 0.1, 0.0])
            rows.append(dict(group_id=f"g{i}|{regime}", molecule_id=f"g{i}", regime=regime, stratum=["np", "e180"][i % 2],
                             fold=1, role="cv", source_lib="x", pool_size=50, truth_in_window=True, n_same_formula_decoys=5,
                             rr_s1=min(1.0, base + shift), rr_s2=min(1.0, base + shift), rr=min(1.0, base + shift),
                             hit1=float(base == 1.0), hit25=float(base > 0), rr_isomer=base, rr_window=base / 2))
    return pd.DataFrame(rows)


def test_summary_columns_and_interval(cfg):
    pg = _pg()
    s = ev.summarize(pg, cfg["evaluate"])
    row = s[(s.regime == "class2") & (s.stratum == "all")].iloc[0]
    assert row.n_molecules == 200 and row.mrr25 == pytest.approx(pg.rr.mean())
    assert row.ci_lo < row.mrr25 < row.ci_hi and row.ci_hi - row.ci_lo < 0.15
    assert set(s.stratum) == {"np", "e180", "all"} and row.mrr25_window_est == pytest.approx(pg.rr_window.mean())
    lo, hi = ev.bootstrap_mean(pg.rr.to_numpy(), 400, 7)
    assert (lo, hi) == ev.bootstrap_mean(pg.rr.to_numpy(), 400, 7)          # seeded


def test_verdicts(cfg):
    e = cfg["evaluate"]
    assert ev.verdict(0.030, 0.010, 0.050, 300, 0.004, e) == "helps"
    assert ev.verdict(-0.030, -0.050, -0.010, 300, 0.004, e) == "hurts"
    assert ev.verdict(0.001, -0.002, 0.004, 300, 0.001, e) == "flat"
    assert ev.verdict(0.003, 0.001, 0.0045, 300, 0.0005, e) == "flat"            # real but under the noise floor
    assert ev.verdict(0.020, -0.010, 0.050, 300, 0.004, e) == "unclear"          # the interval spans zero
    assert ev.verdict(0.012, 0.002, 0.022, 300, 0.008, e) == "unclear"           # within twice the seed spread
    assert ev.verdict(0.300, 0.100, 0.500, 8, 0.004, e).startswith("too few")
    assert ev.verdict(0.004, 0.001, 0.007, 300, 0.001, e) == "unclear"           # clears zero but not the floor
    assert ev.verdict(0.030, 0.010, 0.050, 300, float("nan"), e) == "likely helps (one seed)"
    assert ev.verdict(-0.030, -0.050, -0.010, 300, float("nan"), e) == "likely hurts (one seed)"


def test_paired_comparison(cfg):
    a, b = _pg(shift=0.0), _pg(shift=0.0)
    same = ev.compare(a, b, cfg["evaluate"])
    assert (same.delta == 0).all() and (same.verdict == "flat").all()
    better = _pg(shift=0.05)
    c = ev.compare(better, a, cfg["evaluate"])
    row = c[c.stratum == "all"].iloc[0]
    assert row.delta > 0.02 and row.ci_lo > 0 and row.verdict == "helps"
    assert row.test_molecules_equiv == pytest.approx(row.delta / 0.0025)
    worse = ev.compare(a, better, cfg["evaluate"])
    assert worse[worse.stratum == "all"].verdict.iloc[0] == "hurts"
    few = ev.compare(better.head(8), a.head(8), cfg["evaluate"])
    assert few.verdict.str.startswith("too few").all()


def test_class_blend_arithmetic(cfg):
    pg = _pg(regimes=("class2", "class1_strict"))
    pg.loc[pg.regime == "class1_strict", "rr"] = 0.9
    pg.loc[pg.regime == "class2", "rr"] = 0.3
    b = ev.blend(pg, cfg["evaluate"])
    row = b[(b.stratum == "all with both regimes") & (b.class1_share == 0.25) & (b.class3_share == 0.2)].iloc[0]
    assert row.blended_mrr25 == pytest.approx(0.25 * 0.9 + 0.55 * 0.3)       # class 3 contributes nothing
    none = b[(b.stratum == "all with both regimes") & (b.class1_share == 0.10) & (b.class3_share == 0.0)].iloc[0]
    assert none.blended_mrr25 == pytest.approx(0.10 * 0.9 + 0.90 * 0.3)
    assert ev.blend(_pg(), cfg["evaluate"]).empty                            # one regime: nothing to blend


def test_per_group_handles_ties_and_missing_seed_scores():
    meta = pd.DataFrame({"group_id": ["a"] * 3 + ["b"] * 3, "molecule_id": ["a"] * 3 + ["b"] * 3, "regime": "class2",
                         "stratum": "np", "fold": 1, "role": "cv", "source_lib": "x", "pool_size": 3, "truth_in_window": True,
                         "cand_key": ["a1", "a2", "a3", "b1", "b2", "b3"], "is_true": [True, False, False, False, True, False],
                         "same_formula": [True, True, False, True, True, True], "ht_weight": [1.0, 10.0, 10.0, 10.0, 1.0, 10.0]})
    pred = pd.DataFrame({"group_id": meta.group_id, "cand_key": meta.cand_key, "fold": 1,
                         "s1": [0.5, 0.5, 0.9, 0.9, 0.5, 0.1], "s2": [0.9, 0.1, 0.2, np.nan, np.nan, np.nan]})
    pg = ev.per_group(meta, pred).set_index("group_id")
    assert pg.loc["a", "rr_s1"] == pytest.approx((1 / 2 + 1 / 3) / 2)        # one ahead, tied with one
    assert pg.loc["a", "rr_s2"] == 1.0 and pg.loc["a", "rr"] == pytest.approx(((1 / 2 + 1 / 3) / 2 + 1.0) / 2)
    assert pg.loc["b", "rr_s1"] == 0.5 and np.isnan(pg.loc["b", "rr_s2"]) and pg.loc["b", "rr"] == 0.5
    assert pg.loc["a", "rr_isomer"] == pytest.approx((0.75 + 1.0) / 2)       # among same-formula candidates only
    assert pg.loc["a", "n_same_formula_decoys"] == 1


def test_gpu_arithmetic_and_probe_never_raise():
    assert rankers.ellpack_gb(1_000_000, 426, 256) == pytest.approx(1e6 * 426 * 17 / 8 / 2 ** 30)
    assert rankers.max_rows_for(9.0, 426) > 9_000_000 > rankers.max_rows_for(9.0, 1287) > 2_500_000
    probe = rankers.gpu_probe(1)
    assert isinstance(probe["ok"], bool) and (probe["ok"] or probe["reason"])
    if not probe["built_with_cuda"]:
        assert not probe["ok"] and "CUDA" in probe["reason"]
    device, _ = rankers.resolve_device("lgb", 2, log=lambda *_: None)
    assert device == "cpu"


def test_scaffold_breakdown(cfg):
    pg = _pg(n=40)
    mols = pd.DataFrame({"molecule_id": [f"g{i}" for i in range(40)], "scaffold": ["" if i < 4 else f"s{i % 5}" for i in range(40)],
                         "scaffold_shared_train": [4 <= i < 20 for i in range(40)],
                         "scaffold_n_library": [0 if i >= 30 else 3 for i in range(40)]})
    t = ev.by_scaffold(pg, mols, cfg["evaluate"])
    allrows = t[(t.regime == "class2") & (t.stratum == "all")].set_index("scaffold").n_molecules
    assert allrows.to_dict() == {"acyclic": 4, "seen in training queries": 16, "new to the ranker, in the library": 10,
                                 "new everywhere": 10}
    assert t[t.stratum == "all"].n_molecules.sum() == 40


def _truth_first(data):
    """The same synthetic table with every group's truth moved to its first row, as the pools stage writes it."""
    m = data.meta.assign(_row=np.arange(len(data.meta)))
    order = m.sort_values(["group_id", "is_true"], ascending=[True, False], kind="stable")._row.to_numpy()
    order = np.concatenate([order[m.group_id.iloc[order].to_numpy() == g] for g in pd.unique(m.group_id)])
    return m.iloc[order].drop(columns="_row").reset_index(drop=True), data.x[order].copy()


def test_shuffle_within_groups_keeps_rows_aligned_and_groups_contiguous(data):
    meta, x = _truth_first(data)
    assert meta.groupby("group_id", sort=False).head(1).is_true.all()
    tag = np.arange(len(meta), dtype=np.float32)
    x = np.column_stack([x, tag])
    m2, x2 = train.shuffle_within_groups(meta.copy(), x.copy(), seed=7)
    d2 = train.make_data(m2, x2[:, :-1], FEATS)                     # contiguous groups, one truth each
    assert (meta.cand_key.to_numpy()[x2[:, -1].astype(int)] == m2.cand_key.to_numpy()).all()
    assert list(pd.unique(m2.group_id)) == list(pd.unique(meta.group_id))
    assert m2.groupby("group_id", sort=False).head(1).is_true.mean() < 0.5
    m3, x3 = train.shuffle_within_groups(meta.copy(), x.copy(), seed=7)
    assert (x3[:, -1] == x2[:, -1]).all()                             # deterministic for a seed
    assert len(d2.groups) == meta.group_id.nunique()


def test_row_order_changes_the_signature_only_when_shuffled(data, cfg):
    cols = FEATS
    stored = train.signature(cfg, "xgb", cols, [], data)
    d = train.make_data(data.meta, data.x, FEATS, plan_id=data.plan_id)
    d.row_order = "shuffled"
    assert train.signature(cfg, "xgb", cols, [], d) != stored
    d.row_order = "stored"
    assert train.signature(cfg, "xgb", cols, [], d) == stored


def test_truth_first_order_inflates_tied_early_stopping_and_shuffling_removes_it(data, cfg):
    """A no-signal model ties its scores; with the truth first the library's MAP@25 reads ties as hits."""
    meta, x = _truth_first(data)
    x = x.copy()
    x[:, 0] = np.where(np.isnan(x[:, 0]), np.nan, 0.0)              # remove the only informative column
    x[:, 1:] = np.round(x[:, 1:])                                   # coarse noise: many ties
    stored = train.make_data(meta, x, FEATS, plan_id="synthetic")
    m2, x2 = train.shuffle_within_groups(meta.copy(), x.copy(), seed=3)
    shuffled = train.make_data(m2, x2, FEATS, plan_id="synthetic")
    p = dict(cfg["train"]["xgb"], rounds=40, early_stopping=40)
    es_metric = {}
    for name, d in (("stored", stored), ("shuffled", shuffled)):
        r = train.fold_rows(d, 1, 2, True)
        y = d.meta.is_true.to_numpy(np.float32)
        fit = rankers.fit_predict("xgb", p, d.x[r["train"]], y[r["train"]], train.group_sizes(d.gcode[r["train"]]), None,
                                  d.x[r["es"]], y[r["es"]], train.group_sizes(d.gcode[r["es"]]), [], seed=1, threads=1,
                                  device="cpu", log=lambda *_: None)
        es_metric[name] = fit.es_metric
    assert es_metric["stored"] > es_metric["shuffled"] + 0.05       # ties credited to the first row (0.42 vs 0.31 measured)
