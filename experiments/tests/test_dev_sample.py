"""split.dev_sample: the development sample scored apart (score_flagged) or only trained on (train_only).

What must hold: early stopping never reads a development-sample molecule; the clean molecules are
scored on the same pools in both modes; the final-holdout fits are identical in both modes; and a
development-sample row never enters np, e180, e180_xref or all, nor reads as a confirmed gain.
"""
import numpy as np
import pandas as pd
import pytest

from experiments import config as cfgmod
from experiments import evaluate as ev
from experiments import train
from experiments.split import DEV_REASON, DEV_STRATA, base_stratum, is_dev_stratum

FEATS = ["cf_exp_int_d1", "pm_mass_abs_z", "cs_sk_n_rings", "qa_cmp_n_spectra", "pl_ref_n_spectra"]
STRATA = ["np", "e180_xref", "e180", "np_dev", "e180_dev"]


def _meta(n_mol=200, pool=10, seed=0, dev_folds=True):
    """Pair rows for clean molecules in folds 0..3 and development-sample molecules in folds 1..3 (or -1)."""
    rng = np.random.default_rng(seed)
    mols = []
    for m in range(n_mol):
        stratum = STRATA[m % 5]
        dev = is_dev_stratum(stratum)
        fold = (1 + (m // 5) % 3) if dev else (m // 5) % 4
        mols.append(dict(mid=f"m{m:03d}", stratum=stratum, dev=dev, fold=fold if (dev_folds or not dev) else -1,
                         truth=int(rng.integers(pool))))
    rows = []
    for i, mol in enumerate(mols):
        other = mols[(i + 7) % n_mol]                       # one decoy is another molecule's true structure
        for regime in (["class2", "class1_strict"] if mol["stratum"] != "e180" else ["class2"]):
            for c in range(pool):
                is_true = c == mol["truth"]
                foreign = c == (mol["truth"] + 1) % pool
                rows.append(dict(
                    molecule_id=mol["mid"], regime=regime, group_id=f"{mol['mid']}|{regime}", cand_key=f"{mol['mid']}c{c}",
                    is_true=is_true, same_formula=True, source_lib="enveda-180", stratum=mol["stratum"], fold=mol["fold"],
                    role="cv", tier="pubchem", in_train=False, has_ref=False, n_ref_visible=0.0, pool_size=pool,
                    ht_weight=1.0, truth_in_window=True,
                    cand_fold=mol["fold"] if is_true else (other["fold"] if foreign else -9),
                    cand_dev=mol["dev"] if is_true else (other["dev"] if foreign else False)))
    meta = pd.DataFrame(rows)
    x = np.random.default_rng(seed + 1).normal(size=(len(meta), len(FEATS))).astype(np.float32)
    x[:, 0] += 1.5 * meta.is_true.to_numpy()
    return meta, x


@pytest.fixture(scope="module")
def data():
    meta, x = _meta()
    return train.make_data(meta, x, FEATS, plan_id="dev")


@pytest.fixture(scope="module")
def cfg():
    return cfgmod.load(overrides={
        "train": {"lgb": {"rounds": 40, "early_stopping": 10, "num_leaves": 7, "min_data_in_leaf": 5, "learning_rate": 0.2}},
        "evaluate": {"bootstrap": 300, "min_molecules": 10}})


def _sets(data, rows):
    return {k: set(data.meta.group_id.to_numpy()[v]) for k, v in rows.items() if k != "held_folds"}


def test_early_stopping_never_reads_the_development_sample(data):
    dev = data.meta.stratum.map(is_dev_stratum).to_numpy()
    fold = data.meta.fold.to_numpy()
    for mode in ("score_flagged", "train_only"):
        for k, es in ((1, 2), (2, 3), (3, 1)):
            for final in (False, True):
                rows = train.fold_rows(data, k, es, True, final=final, dev_mode=mode)
                assert not dev[rows["es"]].any(), (mode, k, final)
                assert set(fold[rows["es"]]) == {es}
                assert len(rows["es"]) == int(((fold == es) & ~dev).sum())       # every clean row of that fold


def test_score_flagged_scores_them_in_their_fold_and_trains_on_the_rest(data):
    dev = data.meta.stratum.map(is_dev_stratum).to_numpy()
    fold = data.meta.fold.to_numpy()
    for k, es in ((1, 2), (2, 3), (3, 1)):
        rows = train.fold_rows(data, k, es, False, dev_mode="score_flagged")
        g = _sets(data, rows)
        assert not g["train"] & g["test"] and not g["train"] & g["es"] and not g["test"] & g["es"]
        assert set(rows["test"]) == set(np.flatnonzero(fold == k))                # clean and development rows of fold k
        assert dev[rows["test"]].any() and (~dev[rows["test"]]).any()
        tr = np.zeros(len(fold), bool)
        tr[rows["train"]] = True
        assert tr[dev & (fold == es)].all()                 # development molecules of the stopping fold are trained on
        assert not tr[fold == k].any() and not tr[fold == 0].any() and not tr[~dev & (fold == es)].any()
        assert tr[~dev & ~np.isin(fold, [0, k, es])].all()


def test_train_only_trains_on_all_of_it_and_scores_none(data):
    dev = data.meta.stratum.map(is_dev_stratum).to_numpy()
    fold = data.meta.fold.to_numpy()
    for k, es in ((1, 2), (2, 3), (3, 1)):
        rows = train.fold_rows(data, k, es, False, dev_mode="train_only")
        tr = np.zeros(len(fold), bool)
        tr[rows["train"]] = True
        assert tr[dev].all() and not dev[rows["test"]].any() and not dev[rows["es"]].any()
        assert set(rows["test"]) == set(np.flatnonzero((fold == k) & ~dev))


def test_what_differs_for_a_clean_number_between_the_modes(data):
    """Same stopping rows, same scored clean pools; the flagged fit only lacks the development molecules of the
    scored fold and the decoy rows whose candidate is one of their structures."""
    meta = data.meta
    dev = meta.stratum.map(is_dev_stratum).to_numpy()
    fold, cand_fold, cand_dev = meta.fold.to_numpy(), meta.cand_fold.to_numpy(), meta.cand_dev.to_numpy()
    for k, es in ((1, 2), (2, 3), (3, 1)):
        a = train.fold_rows(data, k, es, True, dev_mode="score_flagged")
        b = train.fold_rows(data, k, es, True, dev_mode="train_only")
        assert np.array_equal(a["es"], b["es"])
        assert np.array_equal(a["test"][~dev[a["test"]]], b["test"])            # the clean pools that are scored
        assert set(a["train"]) <= set(b["train"])
        extra = np.array(sorted(set(b["train"]) - set(a["train"])))
        withheld = dev[extra] & (fold[extra] == k)
        their_structures = cand_dev[extra] & (cand_fold[extra] == k)
        assert len(extra) and (withheld | their_structures).all()
        dev_rows_of_k = set(np.flatnonzero(dev & (fold == k)))
        assert set(extra[withheld]) == dev_rows_of_k & set(b["train"])           # every such row train_only trains on
        assert not dev_rows_of_k & set(a["train"])                               # and the flagged fit trains on none


def test_train_only_on_a_flagged_table_equals_a_train_only_table():
    flagged_meta, x = _meta()
    plain_meta, _ = _meta(dev_folds=False)                  # what a split built with dev_sample: train_only stores
    flagged, plain = train.make_data(flagged_meta, x, FEATS), train.make_data(plain_meta, x, FEATS)
    assert (plain.meta[plain.meta.stratum.map(is_dev_stratum)].fold == -1).all()
    for k, es in ((1, 2), (2, 3), (3, 1)):
        for final in (False, True):
            a = train.fold_rows(flagged, k, es, True, final=final, dev_mode="train_only")
            b = train.fold_rows(plain, k, es, True, final=final, dev_mode="train_only")
            for part in ("train", "es", "test"):
                assert np.array_equal(a[part], b[part]), (k, final, part)
    assert np.array_equal(train.effective_fold(flagged, "train_only"), plain.meta.fold.to_numpy())


def test_final_holdout_fits_are_identical_in_both_modes(data, cfg, tmp_path):
    dev = data.meta.stratum.map(is_dev_stratum).to_numpy()
    for es in (1, 2, 3):
        a = train.fold_rows(data, es, es, True, final=True, dev_mode="score_flagged")
        b = train.fold_rows(data, es, es, True, final=True, dev_mode="train_only")
        for part in ("train", "es", "test"):
            assert np.array_equal(a[part], b[part])
        tr = np.zeros(len(dev), bool)
        tr[train.fold_rows(data, es, es, False, final=True, dev_mode="score_flagged")["train"]] = True
        assert tr[dev].all() and not dev[a["test"]].any()   # the whole development sample is trained on; the holdout has none
        kept = np.zeros(len(dev), bool)
        kept[a["train"]] = True                             # with held-out candidates dropped, every development molecule
        assert kept[dev & data.meta.is_true.to_numpy()].all()                    # still trains (its true row is never dropped)
    for mode in ("score_flagged", "train_only"):
        train.run_experiment(data, cfg, f"final-{mode}", FEATS, "lgb", [3], tmp_path, device="cpu", threads=1, final=True,
                             dev_mode=mode)
    a = pd.read_parquet(tmp_path / "final-score_flagged" / "pred_final.parquet")
    b = pd.read_parquet(tmp_path / "final-train_only" / "pred_final.parquet")
    assert a.equals(b) and set(a.fold) == {0}


def test_predictions_and_tables_keep_the_development_sample_apart(data, cfg, tmp_path):
    for mode in ("score_flagged", "train_only"):
        train.run_experiment(data, cfg, f"cv-{mode}", FEATS, "lgb", [3, 4], tmp_path, device="cpu", threads=1, dev_mode=mode)
    with pytest.raises(RuntimeError, match="development-sample mode"):
        train.run_experiment(data, cfg, "cv-score_flagged", FEATS, "lgb", [3], tmp_path, device="cpu", threads=1,
                             dev_mode="train_only")
    flagged = pd.read_parquet(tmp_path / "cv-score_flagged" / "pred.parquet")
    plain = pd.read_parquet(tmp_path / "cv-train_only" / "pred.parquet")
    strata = data.meta.set_index(["group_id", "cand_key"]).stratum
    is_dev = lambda p: strata.reindex(pd.MultiIndex.from_frame(p[["group_id", "cand_key"]])).map(is_dev_stratum).to_numpy()
    assert is_dev(flagged).any() and not is_dev(plain).any()
    clean_rows = set(map(tuple, flagged[~is_dev(flagged)][["group_id", "cand_key"]].to_numpy()))
    assert clean_rows == set(map(tuple, plain[["group_id", "cand_key"]].to_numpy()))     # the same clean rows are scored

    pg = ev.per_group(data.meta, flagged)
    clean = pg[~pg.stratum.map(is_dev_stratum)]
    summary = ev.summarize(pg, cfg["evaluate"]).set_index(["regime", "stratum"])
    assert summary.loc[("class2", "all"), "n_molecules"] == int((clean.regime == "class2").sum())
    assert summary.loc[("class2", "all"), "mrr25"] == pytest.approx(clean[clean.regime == "class2"].rr.mean())
    for stratum in ("np", "e180_xref", "e180"):
        part = pg[(pg.regime == "class2") & (pg.stratum == stratum)]
        assert summary.loc[("class2", stratum), "n_molecules"] == len(part) and not part.stratum.map(is_dev_stratum).any()
    for stratum in DEV_STRATA:
        assert summary.loc[("class2", stratum), "n_molecules"] == int(((pg.regime == "class2") & (pg.stratum == stratum)).sum())
        assert DEV_REASON in summary.loc[("class2", stratum), "stratum_note"]
    assert (summary.stratum_note != "").sum() == summary.index.get_level_values("stratum").isin(DEV_STRATA).sum()
    assert list(summary.loc["class2"].index) == ["np", "e180_xref", "e180", "all", "np_dev", "e180_dev"]
    # the train_only run has no development rows at all, and the clean panels cover the same molecules
    plain_summary = ev.summarize(ev.per_group(data.meta, plain), cfg["evaluate"]).set_index(["regime", "stratum"])
    assert not plain_summary.index.get_level_values("stratum").isin(DEV_STRATA).any()
    assert plain_summary.loc[("class2", "all"), "n_molecules"] == summary.loc[("class2", "all"), "n_molecules"]

    blended = ev.blend(pg, cfg["evaluate"])
    both = clean.groupby("molecule_id").regime.nunique().eq(2).sum()
    assert blended[blended.stratum == "all with both regimes"].n_molecules.iloc[0] == both
    assert "np_dev" in set(blended.stratum) and (blended[blended.stratum == "np_dev"].stratum_note != "").all()
    assert (blended[~blended.stratum.isin(DEV_STRATA)].stratum_note == "").all()


def test_a_development_stratum_never_reads_as_a_confirmed_gain(cfg):
    rows = []
    for regime in ("class2",):
        for i in range(120):
            stratum = ["np", "np_dev", "e180", "e180_dev"][i % 4]
            rows.append(dict(group_id=f"g{i}|{regime}", molecule_id=f"g{i}", regime=regime, stratum=stratum, fold=1, role="cv",
                             source_lib="x", pool_size=50, truth_in_window=True, n_same_formula_decoys=5,
                             rr_s1=0.3, rr_s2=0.3, rr=0.3, hit1=0.0, hit25=1.0, rr_isomer=0.3, rr_window=0.1))
    base = pd.DataFrame(rows)
    better = base.assign(rr=0.4 + 0.01 * (np.arange(len(base)) % 5), rr_s1=0.42, rr_s2=0.42)
    table = ev.compare(better, base, cfg["evaluate"]).set_index("stratum")
    assert table.loc["np", "verdict"] == "helps" and table.loc["all", "verdict"] == "helps"
    assert table.loc["all", "n_molecules"] == 60                                # the clean half only
    for stratum in DEV_STRATA:
        said = table.loc[stratum, "verdict"]
        assert said == "gain on tuned-on molecules: upper bound" and "helps" not in said
        assert table.loc[stratum, "stratum_note"].startswith("tuned-on development-sample molecules")
    assert (table.loc[["np", "e180", "all"], "stratum_note"] == "").all()
    same = ev.compare(base, base, cfg["evaluate"]).set_index("stratum")
    assert same.loc["np_dev", "verdict"] == "no gain even on tuned-on molecules" and same.loc["np", "verdict"] == "flat"
    worse = ev.compare(base, better, cfg["evaluate"]).set_index("stratum")
    assert worse.loc["e180_dev", "verdict"] == "worse even on tuned-on molecules"
    for text in ("helps", "likely helps (one seed)", "hurts", "flat", "unclear", "likely hurts (one seed)"):
        assert "helps" not in ev.dev_wording(text) and "tuned-on" in ev.dev_wording(text)
    assert ev.dev_wording("too few molecules (n=4)") == "too few molecules (n=4)"
    assert ev.legend(table.reset_index()).strip().startswith("np_dev, e180_dev:") and ev.legend(base.head(0)) == ""


def test_scaffold_table_and_weights_follow_the_same_rule(cfg):
    pg = pd.DataFrame({"group_id": [f"g{i}|class2" for i in range(40)], "molecule_id": [f"g{i}" for i in range(40)],
                       "regime": "class2", "stratum": ["np", "np_dev"] * 20, "rr": 0.5, "rr_isomer": 0.5})
    mols = pd.DataFrame({"molecule_id": [f"g{i}" for i in range(40)], "scaffold": "s", "scaffold_shared_train": False,
                         "scaffold_n_library": 2})
    t = ev.by_scaffold(pg, mols, cfg["evaluate"])
    assert t[t.stratum == "all"].n_molecules.sum() == 20 and t[t.stratum == "np_dev"].n_molecules.sum() == 20
    assert (t[t.stratum == "np_dev"].stratum_note != "").all() and (t[t.stratum != "np_dev"].stratum_note == "").all()
    assert base_stratum("np_dev") == "np" and base_stratum("e180_dev") == "e180" and base_stratum("e180_xref") == "e180_xref"
