"""Leakage: a hidden structure must be indistinguishable from one the library never held."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rdkit")

from features.f5_pl import compute as C
from features.f5_pl import library as L
from features.f5_pl.tests import synth as S

OWN_ZERO_WHEN_ABSENT = {"pl_own_frac_q_compared"}       # a share of spectra: 0 without references, by definition


def _spectra():
    pmz = S.mh(S.SAL)
    neg = S.chem.ion_mz(S.chem.formula_mass(S.SAL[1]), "[M-H]-")
    return pd.DataFrame([
        S.query_row("m1", "s1", S.S_SAL, pmz, ce=(20.0,)),
        S.query_row("m1", "s2", ([65.04, 93.03, 121.03], [1.0, 0.7, 0.2]), pmz, ce=(40.0,)),
        S.query_row("m1", "s3", ([65.04, 93.03], [0.4, 1.0]), neg, adduct="[M-H]-", ce=(20.0,)),
    ])


def _rows():
    rows = S.base_library_rows()
    rows += [S.lib_row(S.SAL, ([65.04, 93.03], [0.4, 1.0]), adduct="[M-H]-", src="mona"),
             S.lib_row(S.HB3, ([65.04, 109.03], [1.0, 0.5]), adduct="[M-H]-"),
             S.lib_row(S.SAL, S.S_SAL, adduct="[2M+H]+", src="enveda-180", inst="timsTOF",
                       pmz=S.chem.ion_mz(S.chem.formula_mass(S.SAL[1]), "[2M+H]+"))]
    return rows


def _equal(a, b):
    x, y = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
    bad = ~(np.isclose(x, y, rtol=1e-5, atol=1e-6) | (np.isnan(x) & np.isnan(y)))
    return sorted({a.columns[j] for j in np.nonzero(bad)[1]})


def test_class2_exclusion_equals_a_library_without_the_truth():
    rows = _rows()
    full = L.build_library(pd.DataFrame(rows))
    stripped = L.build_library(pd.DataFrame([r for r in rows if r["normalized_smiles"] != S.SAL[0]]))
    pairs = S.pairs_for("m1", [S.SAL, S.HB3, S.HB4, S.MSAL, S.NON])
    hidden = C.compute(_spectra(), pairs, full, exclude={"m1": [S.key(S.SAL)]}, all_features=True)
    never = C.compute(_spectra(), pairs, stripped, all_features=True)
    assert _equal(hidden, never) == []
    # and the exclusion did something: without it the truth is a perfect hit
    seen = C.compute(_spectra(), pairs, full, all_features=True)
    assert seen.loc[("m1", S.key(S.SAL)), "pl_own_entw_max"] == pytest.approx(1.0, abs=1e-6)
    assert len(_equal(hidden, seen)) > 40


def test_class2_truth_features_are_missing_not_zero():
    full = L.build_library(pd.DataFrame(_rows()))
    pairs = S.pairs_for("m1", [S.SAL, S.HB3, S.HB4])
    out = C.compute(_spectra(), pairs, full, exclude={"m1": [S.key(S.SAL)]}, all_features=True)
    truth = out.loc[("m1", S.key(S.SAL))]
    own = [c for c in C.ALL_NAMES if c.startswith("pl_own_") and c not in OWN_ZERO_WHEN_ABSENT]
    assert truth[own].isna().all(), truth[own].dropna().index.tolist()
    assert truth["pl_own_frac_q_compared"] == 0
    for name in ("pl_hit_margin", "pl_hit_margin_isomer", "pl_hit_margin_mean", "pl_hit_margin_sameadd",
                 "pl_hit_margin_xinst", "pl_hit_cons_margin", "pl_hit_ref_confus", "pl_hit_open_tail",
                 "pl_ref_frac_tims", "pl_ref_has_tims", "pl_ref_median_nfrag", "pl_ref_frac_mass_ok"):
        assert np.isnan(truth[name]), name
    assert truth["pl_ref_n_spectra"] == 0 and truth["pl_ref_n_sources"] == 0 and truth["pl_ref_n_matchable"] == 0
    assert truth["pl_hit_vote_share"] == 0
    # the best competing hit is still reported for the truth: it is the best wrong hit
    assert 0 < truth["pl_hit_best_other"] < 1
    # the other candidates keep their own evidence
    assert out.loc[("m1", S.key(S.HB3)), "pl_own_entw_max"] > 0


def test_exclusion_is_by_metric_key_across_aliases_and_libraries():
    a, b = "Oc1ccccn1", "O=c1cccc[nH]1"
    if S.metric_key(a) != S.metric_key(b):
        pytest.skip("this RDKit build does not unify the pair")
    peaks = ([51.02, 78.03], [0.5, 1.0])
    rows = [S.lib_row((a, "C5H5NO"), peaks, src="gnps"), S.lib_row((b, "C5H5NO"), peaks, src="mona"),
            S.lib_row((b, "C5H5NO"), peaks, src="enveda-180", inst="timsTOF"), S.lib_row(S.TEA, S.S_TEA)]
    lib = L.build_library(pd.DataFrame(rows))
    spectra = pd.DataFrame([S.query_row("m1", "s1", peaks, S.chem.ion_mz(S.chem.formula_mass("C5H5NO"), "[M+H]+"))])
    pairs = pd.DataFrame([dict(molecule_id="m1", cand_key=S.metric_key(a), smiles=a)])
    seen = C.compute(spectra, pairs, lib, all_features=True).iloc[0]
    assert seen["pl_ref_n_spectra"] == 3 and seen["pl_ref_n_sources"] == 3 and seen["pl_own_entw_max"] == pytest.approx(1.0)
    hidden = C.compute(spectra, pairs, lib, exclude={"m1": [S.metric_key(b)]}, all_features=True).iloc[0]
    assert hidden["pl_ref_n_spectra"] == 0 and np.isnan(hidden["pl_own_entw_max"])


def test_source_level_exclusion_hides_only_that_library():
    full = L.build_library(pd.DataFrame(_rows()))
    pairs = S.pairs_for("m1", [S.SAL, S.HB3])
    key = S.key(S.SAL)
    base = C.compute(_spectra(), pairs, full, all_features=True).loc[("m1", key)]
    strict = C.compute(_spectra(), pairs, full, exclude={"m1": [(key, "enveda-180")]}, all_features=True).loc[("m1", key)]
    assert base["pl_ref_n_spectra"] == 4 and strict["pl_ref_n_spectra"] == 3
    assert base["pl_ref_has_tims"] == 1 and strict["pl_ref_has_tims"] == 0
    assert base["pl_ref_frac_monomer"] < 1 and strict["pl_ref_frac_monomer"] == 1
    assert strict["pl_own_entw_max"] == pytest.approx(1.0, abs=1e-6) and np.isnan(strict["pl_own_tims_entw_max"])
    # equal to a library that never held the enveda-180 row of the truth
    rows = [r for r in _rows() if not (r["normalized_smiles"] == S.SAL[0] and r["ingest_lib"] == "enveda-180")]
    never = C.compute(_spectra(), pairs, L.build_library(pd.DataFrame(rows)), all_features=True)
    hidden = C.compute(_spectra(), pairs, full, exclude={"m1": [(key, "enveda-180")]}, all_features=True)
    assert _equal(hidden, never) == []


def test_exclusion_is_per_molecule():
    full = L.build_library(pd.DataFrame(_rows()))
    spectra = pd.concat([_spectra(), _spectra().assign(molecule_id="m2")], ignore_index=True)
    pairs = pd.concat([S.pairs_for("m1", [S.SAL, S.HB3]), S.pairs_for("m2", [S.SAL, S.HB3])], ignore_index=True)
    out = C.compute(spectra, pairs, full, exclude={"m1": [S.key(S.SAL)]}, all_features=True)
    assert np.isnan(out.loc[("m1", S.key(S.SAL)), "pl_own_entw_max"])
    assert out.loc[("m2", S.key(S.SAL)), "pl_own_entw_max"] == pytest.approx(1.0, abs=1e-6)
