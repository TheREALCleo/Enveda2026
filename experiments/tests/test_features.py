"""Feature building: the exclusion map hides what it should in both regimes, and no feature reads a label."""
import numpy as np
import pandas as pd
import pytest

from experiments import features as feat
from experiments.library import load_store, save_store
from features.common.chem import DEFAULT_TOL
from features.f5_pl.library import build_library
from features.f5_pl.tests import synth as S

OTHER = ("O=Cc1ccc(O)c(O)c1", "C7H6O3")          # an isomer with no reference spectrum anywhere
LABEL_FREE = ("qa_", "qc_", "cs_", "cf_", "pm_")


@pytest.fixture(scope="module")
def lib():
    rows = [S.lib_row(S.SAL, S.S_SAL, src="enveda-180", inst="timsTOF"),                 # the query's own spectrum
            S.lib_row(S.SAL, S.S_SAL, src="enveda-180", inst="timsTOF", ce=(40.0,)),      # an unused sibling
            S.lib_row(S.SAL, S.S_SAL, src="gnps"),                                        # public reference
            S.lib_row(S.SAL, S.S_SAL, src="riken", inst="LC-ESI-QTOF", ce=(40.0,)),
            S.lib_row(S.HB3, S.S_HB3), S.lib_row(S.HB4, S.S_HB4, src="enveda-180", inst="timsTOF"),
            S.lib_row(S.MSAL, S.S_MSAL), S.lib_row(S.TEA, S.S_TEA, src="enveda-180", inst="timsTOF")]
    return build_library(pd.DataFrame(rows))


def _inputs(truth=S.SAL, mid="q1"):
    spectra = pd.DataFrame([S.query_row(mid, "s1", S.S_SAL, S.mh(S.SAL)), S.query_row(mid, "s2", S.S_SAL, S.mh(S.SAL), ce=(40.0,))])
    structs = [S.SAL, S.HB3, S.HB4, OTHER]
    pool = pd.DataFrame({"molecule_id": mid, "cand_key": [S.key(s) for s in structs], "smiles": [s[0] for s in structs],
                         "is_true": [s is truth for s in structs], "same_formula": True, "tier": ["truth", "train", "train", "pubchem"],
                         "in_train": [True, True, True, False], "ht_weight": [1.0, 1.0, 1.0, 40.0], "cand_fold": [1, -9, -9, -9],
                         "cand_dev": False, "truth_in_window": True})
    groups = [dict(group_id=f"{mid}|{r}", molecule_id=mid, regime=r, truth_key=S.key(truth), source_lib="enveda-180",
                   stratum="e180_xref", fold=1, role="cv") for r in ("class2", "class1_strict")]
    return groups, spectra, pool


@pytest.fixture(scope="module")
def built(lib):
    groups, spectra, pool = _inputs()
    frame, timings = feat.compute_groups(groups, spectra, pool, lib, None, DEFAULT_TOL, 1.0)
    return frame, timings


def test_exclusion_sets():
    assert feat.exclusion("class2", "K", "enveda-180") == {"K"}
    assert feat.exclusion("class1_strict", "K", "enveda-180") == {("K", "enveda-180")}
    with pytest.raises(ValueError):
        feat.exclusion("class1", "K", "enveda-180")            # the unexcluded regime does not exist here
    assert feat.regimes_for(False, ["class2", "class1_strict"]) == ["class2"]
    assert feat.regimes_for(True, ["class2", "class1_strict"]) == ["class2", "class1_strict"]


def test_class2_hides_every_row_of_the_truth_and_class1_only_its_own_source(lib, built):
    frame, _ = built
    truth = frame[frame.is_true].set_index("regime")
    assert truth.loc["class2", "n_ref_visible"] == 0 and not truth.loc["class2", "has_ref"]
    assert truth.loc["class1_strict", "n_ref_visible"] == 2 and truth.loc["class1_strict", "has_ref"]   # gnps and riken
    assert np.isnan(truth.loc["class2", "pl_own_entw_max"])
    assert truth.loc["class1_strict", "pl_own_entw_max"] > 0.9
    # the library row masks themselves
    key = S.key(S.SAL)
    s = lib.key_to_struct[key]
    lo, hi = lib.struct_ptr[s], lib.struct_ptr[s + 1]
    assert not lib.visible(feat.exclusion("class2", key, "enveda-180"))[lo:hi].any()
    vis = lib.visible(feat.exclusion("class1_strict", key, "enveda-180"))[lo:hi]
    own = lib.row_src[lo:hi] == lib.source_index["enveda-180"]
    assert not vis[own].any() and vis[~own].all()
    other = np.ones(lib.n_rows, bool)
    other[lo:hi] = False
    assert lib.visible(feat.exclusion("class2", key, "enveda-180"))[other].all()     # nothing else is hidden


def test_decoys_keep_their_references_in_both_regimes(built):
    frame, _ = built
    decoys = frame[~frame.is_true].pivot(index="cand_key", columns="regime", values="n_ref_visible")
    assert (decoys.class2 == decoys.class1_strict).all()
    assert decoys.loc[S.key(OTHER)].tolist() == [0, 0]          # a candidate without spectra is not the truth


def test_label_free_families_are_identical_in_both_regime_copies(built):
    frame, _ = built
    cols = [c for c in feat.feature_names() if c.startswith(LABEL_FREE)]
    a = frame[frame.regime == "class2"].set_index("cand_key")[cols]
    b = frame[frame.regime == "class1_strict"].set_index("cand_key")[cols].reindex(a.index)
    assert np.array_equal(a.to_numpy(), b.to_numpy(), equal_nan=True)
    pl = [c for c in feat.feature_names() if c.startswith("pl_")]
    assert not np.array_equal(frame[frame.regime == "class2"][pl].to_numpy(),
                              frame[frame.regime == "class1_strict"][pl].to_numpy(), equal_nan=True)


def test_output_has_exactly_the_ledger_features_and_separate_metadata(built):
    frame, timings = built
    names = feat.feature_names()
    assert list(frame.columns) == feat.META + names and len(names) == 426
    assert not set(feat.META) & set(names)
    assert all(n.startswith(feat.FAMILY_PREFIXES) for n in names)
    assert not any(n.startswith(feat.FAMILY_PREFIXES) for n in feat.META)
    assert frame[names].dtypes.eq("float32").all()
    assert set(timings) == {"qa", "qc", "cs", "cf", "pm", "pl", "priors"}
    assert (frame.pool_size == 4).all() and frame.group_id.str.endswith(("|class2", "|class1_strict")).all()


def test_no_feature_is_computed_from_the_label(lib, built, monkeypatch):
    """Move the truth flag to another candidate, flip same_formula, change the bookkeeping columns:
    with the same exclusion map every feature value is unchanged, and build_all never receives a label."""
    import features.tools.build_features as bf
    seen = {}
    real = bf.build_all

    def spy(spectra, pairs, **kwargs):
        seen["pairs"], seen["spectra"] = list(pairs.columns), list(spectra.columns)
        return real(spectra, pairs, **kwargs)
    monkeypatch.setattr(bf, "build_all", spy)
    groups, spectra, pool = _inputs()
    moved = pool.assign(is_true=np.roll(pool.is_true.to_numpy(), 1), same_formula=False, tier="pubchem", in_train=False,
                        ht_weight=7.0, cand_fold=3, cand_dev=True)
    frame, _ = built
    other, _ = feat.compute_groups(groups, spectra, moved, lib, None, DEFAULT_TOL, 1.0)
    names = feat.feature_names()
    assert np.array_equal(frame[names].to_numpy(), other[names].to_numpy(), equal_nan=True)
    assert seen["pairs"] == ["molecule_id", "cand_key", "smiles"]
    from features.tools.build_sample import TEST_COLUMNS
    assert set(seen["spectra"]) == set(TEST_COLUMNS)


def test_checks_refuse_a_missing_or_wrong_exclusion(lib):
    groups, spectra, pool = _inputs()
    from features.tools.build_features import build_all, ranker_matrix
    pairs = pd.concat([pool.assign(molecule_id=g["group_id"]) for g in groups], ignore_index=True)
    sp = pd.concat([spectra.assign(molecule_id=g["group_id"]) for g in groups], ignore_index=True)
    key = S.key(S.SAL)
    good = {g["group_id"]: feat.exclusion(g["regime"], key, "enveda-180") for g in groups}

    def matrix_for(exclude):
        frames = build_all(sp, pairs[["molecule_id", "cand_key", "smiles"]], library=lib, exclude=exclude, priors=None,
                           electron_offset=1.0, log=lambda _m: None)
        return ranker_matrix(frames, pairs)

    feat.check_groups(groups, pairs, matrix_for(good), lib, good)                      # the real maps pass
    with pytest.raises(AssertionError, match="no exclusion map"):
        feat.check_groups(groups, pairs, matrix_for(good), lib, {})
    leaky = dict(good, **{"q1|class2": {(key, "gnps")}})                                # own-source rows left visible
    with pytest.raises(AssertionError, match="own source"):
        feat.check_groups(groups, pairs, matrix_for(leaky), lib, leaky)
    half = dict(good, **{"q1|class2": {(key, "enveda-180")}})                           # class 2 with public rows visible
    with pytest.raises(AssertionError, match="class2"):
        feat.check_groups(groups, pairs, matrix_for(half), lib, half)
    two = pairs.assign(is_true=True)
    with pytest.raises(AssertionError, match="true candidates"):
        feat.check_groups(groups, two, matrix_for(good), lib, good)
    stranger = [dict(groups[0], truth_key="NOTINLIBRARYXX")]
    with pytest.raises(AssertionError, match="not in the library"):
        feat.check_groups(stranger, pairs, matrix_for(good), lib, good)


def test_plan_gives_class1_groups_only_to_molecules_with_another_source():
    mols = pd.DataFrame({"molecule_id": ["b", "a", "c"], "has_xref": [False, True, False], "metric_key": ["K2", "K1", "K3"],
                         "source_lib": "enveda-180", "stratum": ["e180", "e180_xref", "e180"], "fold": [1, 2, -1],
                         "role": ["cv", "cv", "train_only"]})
    plan = feat.plan_groups(mols, ["class2", "class1_strict"], chunk_groups=2)
    assert plan.group_id.tolist() == ["a|class2", "a|class1_strict", "b|class2", "c|class2"]
    assert plan.chunk.tolist() == [0, 0, 1, 1]
    assert feat.plan_groups(mols, ["class2"], 10).regime.eq("class2").all()


def test_memory_mapped_store_gives_identical_features(lib, built, tmp_path):
    info = save_store(lib, tmp_path / "store")
    assert info["n_rows"] == lib.n_rows
    mapped, copied = load_store(tmp_path / "store", mmap=True), load_store(tmp_path / "store", mmap=False)
    assert isinstance(mapped.pk_mz, np.memmap) and not mapped.pk_mz.flags.writeable
    assert not isinstance(copied.pk_mz, np.memmap)
    assert ("bin", 1) in mapped._cache and "morgan_sp" in mapped._cache          # nothing left to derive per process
    groups, spectra, pool = _inputs()
    names = feat.feature_names()
    frame, _ = built
    for store in (mapped, copied):
        again, _ = feat.compute_groups(groups, spectra, pool, store, None, DEFAULT_TOL, 1.0)
        assert np.array_equal(frame[names].to_numpy(), again[names].to_numpy(), equal_nan=True)
    assert mapped.struct_key.tolist() == lib.struct_key.tolist()
