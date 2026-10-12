import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rdkit")

from features.common import chem
from features.f5_pl import compute as C
from features.f5_pl import library as L
from features.f5_pl.tests import synth as S


@pytest.fixture(scope="module")
def lib():
    return L.build_library(pd.DataFrame(S.base_library_rows()))


def _run(spectra, pairs, lib, **kw):
    return C.compute(pd.DataFrame(spectra), pairs, lib, all_features=True, **kw)


def _same(a: pd.DataFrame, b: pd.DataFrame, cols=None):
    cols = list(a.columns) if cols is None else cols
    x, y = a[cols].to_numpy(dtype=float), b[cols].to_numpy(dtype=float)
    bad = ~(np.isclose(x, y, rtol=1e-5, atol=1e-6) | (np.isnan(x) & np.isnan(y)))
    assert not bad.any(), [cols[j] for j in sorted(set(np.nonzero(bad)[1]))]


def test_interface(lib):
    spectra = [S.query_row("m1", "s1", S.S_SAL, S.mh(S.SAL))]
    pairs = S.pairs_for("m1", [S.SAL, S.HB3, S.HB4])
    out = C.compute(pd.DataFrame(spectra), pairs, lib)
    assert list(out.columns) == C.FEATURE_NAMES
    assert out.index.names == ["molecule_id", "cand_key"] and len(out) == 3
    assert (out.dtypes == "float32").all()
    assert np.isfinite(out.to_numpy()[~np.isnan(out.to_numpy())]).all()


def test_identical_reference_scores_one(lib):
    spectra = [S.query_row("m1", "s1", S.S_SAL, S.mh(S.SAL))]
    out = _run(spectra, S.pairs_for("m1", [S.SAL, S.HB3, S.HB4]), lib)
    sal, hb3, hb4 = (out.loc[("m1", S.key(x))] for x in (S.SAL, S.HB3, S.HB4))
    for name in ("pl_own_entw_max", "pl_own_ent_max", "pl_own_cos_max", "pl_own_wcos_max", "pl_own_revcos_max",
                 "pl_own_qshare_best", "pl_own_rshare_best", "pl_own_jaccard_best", "pl_own_cons_entw",
                 "pl_own_ref_top3_found", "pl_own_q_top3_found", "pl_own_sameadd_entw_max", "pl_own_xinst_entw_max"):
        assert sal[name] == pytest.approx(1.0, abs=1e-6), name
    assert sal["pl_own_nmatch_best"] == 3 and sal["pl_own_low_info"] == 3
    assert np.isnan(sal["pl_own_tims_entw_max"])                      # no timsTOF reference of salicylic acid
    assert sal["pl_ref_n_spectra"] == 2 and sal["pl_ref_n_sources"] == 2 and sal["pl_ref_has_tims"] == 0
    assert sal["pl_ref_ce_gap_min"] == 0 and sal["pl_own_ce_gap_best"] == 0
    assert sal["pl_own_n_sources_ge07"] == 2 and sal["pl_own_frac_q_compared"] == 1
    # hit group: the two isomers are the competition
    best_wrong = max(hb3["pl_own_entw_max"], hb4["pl_own_entw_max"])
    assert 0 < best_wrong < 0.9
    assert sal["pl_hit_best_other"] == pytest.approx(best_wrong) and hb3["pl_hit_best_other"] == pytest.approx(1.0)
    assert sal["pl_hit_margin"] == pytest.approx(1.0 - best_wrong)
    assert sal["pl_hit_margin_isomer"] == pytest.approx(sal["pl_hit_margin"])
    assert hb3["pl_hit_margin"] == pytest.approx(hb3["pl_own_entw_max"] - 1.0)
    assert sal["pl_hit_vote_share"] == 1 and hb3["pl_hit_vote_share"] == 0
    assert sal["pl_hit_n_close"] == 0 and hb3["pl_hit_n_close"] == 1
    assert sal["pl_hit_n_window_structs"] == 3 and sal["pl_hit_n_isomer_structs"] == 3 == hb3["pl_hit_n_isomer_structs"]
    assert sal["pl_hit_best_any"] == pytest.approx(1.0) == hb4["pl_hit_best_any"]
    assert sal["pl_hit_top_gap"] == pytest.approx(1.0 - best_wrong)
    # S_HB4 shares 65.04 and 93.03 with the query
    assert hb4["pl_own_nmatch_best"] == 2 and hb3["pl_own_nmatch_best"] == 1
    assert hb3["pl_own_m3_entw_max"] == 0                              # no pair reaches three matched peaks


def test_redundant_merged_query_does_not_vote_twice(lib):
    pmz = S.mh(S.SAL)
    low = ([65.04, 93.03, 121.03], [0.1, 0.3, 1.0])
    high = ([65.04, 93.03, 111.04], [1.0, 0.6, 0.3])
    summed = ([65.04, 93.03, 111.04, 121.03], [1.1, 0.9, 0.3, 1.0])
    singles = [S.query_row("m1", "s1", low, pmz, ce=(20.0,)), S.query_row("m1", "s2", high, pmz, ce=(40.0,))]
    merged = S.query_row("m1", "s3", summed, pmz, ce=(20.0, 40.0))
    pairs = S.pairs_for("m1", [S.SAL, S.HB3, S.HB4])
    a, b = _run(singles, pairs, lib), _run(singles + [merged], pairs, lib)
    pooled = ["pl_own_entw_mean", "pl_own_entw_qwmean", "pl_own_entw_min", "pl_own_frac_q_ge07", "pl_own_cos_mean",
              "pl_own_qshare_mean", "pl_own_rshare_mean", "pl_own_cons_entw", "pl_own_q_cons_mean",
              "pl_own_q_top3_found", "pl_hit_vote_share", "pl_hit_margin_mean", "pl_hit_cons_margin",
              "pl_ref_frac_q_same_adduct", "pl_te_frag_llr", "pl_te_loss_llr"]
    _same(a, b, pooled)
    # a merged spectrum that is NOT the sum of singles present is independent evidence and does count
    other = S.query_row("m1", "s3", summed, pmz, ce=(20.0, 60.0))
    c = _run(singles + [other], pairs, lib)
    assert not np.allclose(a["pl_own_entw_mean"], c["pl_own_entw_mean"])


def test_peak_order_does_not_matter(lib):
    rng = np.random.default_rng(1)
    rows = [S.query_row("m1", "s1", S.S_SAL, S.mh(S.SAL)), S.query_row("m1", "s2", S.S_HB4, S.mh(S.SAL), ce=(40.0,))]
    shuffled = []
    for r in rows:
        order = rng.permutation(len(r["ms2_mzs"]))
        shuffled.append(dict(r, ms2_mzs=r["ms2_mzs"][order],
                             ms2_normalized_intensities=r["ms2_normalized_intensities"][order]))
    pairs = S.pairs_for("m1", [S.SAL, S.HB3, S.HB4, S.NON])
    _same(_run(rows, pairs, lib), _run(shuffled, pairs, lib))


def test_degenerate_inputs_do_not_raise(lib):
    pmz = S.mh(S.SAL)
    spectra = [
        S.query_row("m1", "s1", ([], []), pmz),                                   # empty spectrum
        S.query_row("m1", "s2", S.S_SAL, pmz, ce=None),                           # null collision energy
        S.query_row("m1", "s3", S.S_SAL, pmz, adduct="[M+Foo]+"),                 # unknown adduct
        S.query_row("m1", "s4", S.S_SAL, pmz, mode=None),                         # null ionization mode
        S.query_row("m2", "s5", ([], []), 200.0),                                 # molecule with nothing usable
        S.query_row("m4", "s6", ([500.0], [1.0]), 139.04),                        # only a peak above the precursor
    ]
    pairs = pd.concat([
        S.pairs_for("m1", [S.SAL, S.NON]),
        pd.DataFrame([dict(molecule_id="m1", cand_key="ZZZZZZZZZZZZZZ", smiles="not a smiles"),
                      dict(molecule_id="m1", cand_key="YYYYYYYYYYYYYY", smiles=None)]),
        S.pairs_for("m2", [S.SAL]), S.pairs_for("m3", [S.SAL]),                    # m3 has no spectra at all
        S.pairs_for("m4", [S.SAL]),
    ], ignore_index=True)
    out = _run(spectra, pairs, lib)
    assert len(out) == len(pairs) and list(out.columns) == C.ALL_NAMES
    vals = out.to_numpy(dtype=float)
    assert not np.isinf(vals).any()
    sal = out.loc[("m1", S.key(S.SAL))]
    assert sal["pl_own_entw_max"] == pytest.approx(1.0, abs=1e-6)
    bad = out.loc[("m1", "ZZZZZZZZZZZZZZ")]
    assert bad["pl_ref_n_spectra"] == 0 and np.isnan(bad["pl_own_entw_max"]) and np.isnan(bad["pl_ana_prop_max"])
    assert np.isnan(bad["pl_te_frag_llr"]) and bad["pl_hit_best_other"] == pytest.approx(1.0)
    for mid in ("m2", "m3", "m4"):
        row = out.loc[(mid, S.key(S.SAL))]
        assert row["pl_ref_n_spectra"] == 2                                       # counted without any spectrum
        assert np.isnan(row["pl_own_entw_max"]) and np.isnan(row["pl_hit_best_other"])
        assert row["pl_ref_n_matchable"] == 0
    # an empty library is also legal
    empty = L.build_library(pd.DataFrame(S.base_library_rows()).iloc[:0])
    out = _run(spectra, pairs, empty)
    assert (out["pl_ref_n_spectra"] == 0).all() and out["pl_own_entw_max"].isna().all()


def test_same_adduct_and_energy_rules():
    sal = S.SAL
    na = chem.ion_mz(chem.formula_mass(sal[1]), "[M+Na]+")
    rows = [S.lib_row(sal, ([65.04, 93.03, 121.03], [0.3, 0.6, 1.0]), ce=(20.0,)),
            S.lib_row(sal, ([65.04, 93.03, 121.03], [1.0, 0.6, 0.1]), ce=(60.0,)),
            S.lib_row(sal, ([65.04, 115.02, 143.01], [1.0, 0.5, 0.5]), adduct="[M+Na]+", ce=(30.0,)),
            S.lib_row(S.HB3, S.S_HB3)]
    lib = L.build_library(pd.DataFrame(rows))
    # query at 55 eV looks like the 60 eV row; the closest-energy rule must use that row
    q = S.query_row("m1", "s1", ([65.04, 93.03, 121.03], [1.0, 0.6, 0.1]), S.mh(sal), ce=(55.0,))
    out = _run([q], S.pairs_for("m1", [sal, S.HB3]), lib).loc[("m1", S.key(sal))]
    assert out["pl_own_entw_max"] == pytest.approx(1.0, abs=1e-6)
    assert out["pl_own_ce_entw_mean"] == pytest.approx(1.0, abs=1e-6) and out["pl_own_ce_gap_closest"] == 5
    assert out["pl_ref_ce_gap_min"] == 5 and out["pl_own_ce_gap_best"] == 5
    assert out["pl_ref_n_adducts"] == 2 and out["pl_ref_frac_q_same_adduct"] == 1 and out["pl_ref_n_energies"] == 3
    # a 25 eV query that still looks like the 60 eV row: best pair is far in energy, closest-energy row scores lower
    q = S.query_row("m1", "s1", ([65.04, 93.03, 121.03], [1.0, 0.6, 0.1]), S.mh(sal), ce=(25.0,))
    out = _run([q], S.pairs_for("m1", [sal, S.HB3]), lib).loc[("m1", S.key(sal))]
    assert out["pl_own_ce_gap_best"] == 35 and out["pl_own_ce_gap_closest"] == 5
    assert out["pl_own_ce_entw_mean"] < out["pl_own_entw_max"]
    # a sodium-adduct query: the same-adduct rule only sees the sodium row
    q = S.query_row("m1", "s1", ([65.04, 115.02, 143.01], [1.0, 0.5, 0.5]), na, adduct="[M+Na]+", ce=(30.0,))
    out = _run([q], S.pairs_for("m1", [sal, S.HB3]), lib).loc[("m1", S.key(sal))]
    assert out["pl_own_sameadd_entw_max"] == pytest.approx(1.0, abs=1e-6)
    assert out["pl_own_hyb_xadd_max"] > 0                                         # 65.04 is shared with the [M+H]+ rows


def test_polarity_split_and_agreement():
    sal = S.SAL
    neg = chem.ion_mz(chem.formula_mass(sal[1]), "[M-H]-")
    neg_peaks = ([65.04, 93.03], [0.4, 1.0])
    rows = [S.lib_row(sal, S.S_SAL), S.lib_row(sal, neg_peaks, adduct="[M-H]-"),
            S.lib_row(S.HB3, S.S_HB3), S.lib_row(S.HB3, ([65.04, 109.03], [1.0, 0.5]), adduct="[M-H]-")]
    lib = L.build_library(pd.DataFrame(rows))
    spectra = [S.query_row("m1", "s1", S.S_SAL, S.mh(sal)), S.query_row("m1", "s2", neg_peaks, neg, adduct="[M-H]-")]
    out = _run(spectra, S.pairs_for("m1", [sal, S.HB3]), lib)
    a, b = out.loc[("m1", S.key(sal))], out.loc[("m1", S.key(S.HB3))]
    assert a["pl_own_pos_entw_max"] == pytest.approx(1.0, abs=1e-6) == a["pl_own_neg_entw_max"]
    assert a["pl_own_pol_min"] == pytest.approx(1.0, abs=1e-6) and a["pl_own_adduct_min"] == pytest.approx(1.0, abs=1e-6)
    assert a["pl_hit_pol_both_top"] == 1 and b["pl_hit_pol_both_top"] == 0
    assert a["pl_hit_vote_adducts"] == 1 and a["pl_own_n_adducts_ge07"] == 2
    pos_only = _run(spectra[:1], S.pairs_for("m1", [sal, S.HB3]), lib).loc[("m1", S.key(sal))]
    assert np.isnan(pos_only["pl_own_neg_entw_max"]) and np.isnan(pos_only["pl_own_pol_min"])
    assert np.isnan(pos_only["pl_hit_pol_both_top"]) and pos_only["pl_ref_n_matchable"] == 1


def test_unit_resolution_rows_are_counted_but_not_matched():
    rows = [S.lib_row(S.SAL, S.S_SAL, inst="LC-ESI-QQ"), S.lib_row(S.HB3, S.S_HB3)]
    lib = L.build_library(pd.DataFrame(rows))
    out = _run([S.query_row("m1", "s1", S.S_SAL, S.mh(S.SAL))], S.pairs_for("m1", [S.SAL, S.HB3]), lib)
    sal = out.loc[("m1", S.key(S.SAL))]
    assert sal["pl_ref_n_spectra"] == 1 and sal["pl_ref_n_matchable"] == 0 and np.isnan(sal["pl_own_entw_max"])


def test_analog_propagation_through_a_ch2_shift():
    # the library knows methyl salicylate; the molecule is its ethyl homologue (every fragment + CH2)
    filler = [S.lib_row(S.TEA, S.S_TEA), S.lib_row(S.HB3, S.S_HB3)]
    lib = L.build_library(pd.DataFrame([S.lib_row(S.MSAL, ([65.04, 92.02, 120.02, 136.05], [0.2, 0.5, 1.0, 0.4]))] + filler))
    peaks = ([65.04 + S.CH2, 92.02 + S.CH2, 120.02 + S.CH2, 136.05 + S.CH2], [0.2, 0.5, 1.0, 0.4])
    q = S.query_row("m1", "s1", peaks, S.mh(S.ESAL))
    out = _run([q], S.pairs_for("m1", [S.ESAL, S.NON]), lib)
    esal, non = out.loc[("m1", S.key(S.ESAL))], out.loc[("m1", S.key(S.NON))]
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp = lambda s: gen.GetFingerprint(Chem.MolFromSmiles(s))
    tani = DataStructs.TanimotoSimilarity(fp(S.ESAL[0]), fp(S.MSAL[0]))
    assert esal["pl_ana_top1_sim"] == pytest.approx(1.0, abs=1e-6)
    assert esal["pl_ana_shift_share_top1"] == pytest.approx(1.0, abs=1e-6)
    assert esal["pl_ana_prop_max"] == pytest.approx(tani, abs=1e-6)
    assert esal["pl_ana_tani_top1"] == pytest.approx(tani, abs=1e-6)
    assert esal["pl_ana_prop_max"] > 3 * non["pl_ana_prop_max"]
    assert np.isnan(esal["pl_ana_plain_prop_max"])                    # no neighbour under the unshifted cosine
    assert esal["pl_ana_dform_atoms_top1"] == 1 and esal["pl_ana_dform_known_w"] == 1
    assert esal["pl_ana_dform_onesided_w"] == 1 and esal["pl_ana_scaffold_w"] == 1
    assert non["pl_ana_dform_known_w"] == 0 and non["pl_ana_dform_onesided_w"] == 0
    assert esal["pl_ana_noniso_prop_max"] == pytest.approx(tani, abs=1e-6) and np.isnan(esal["pl_ana_iso_prop_max"])
    assert esal["pl_ana_contain_wmean"] > esal["pl_ana_tani_top1"]    # the homologue contains most of the neighbour


def test_analog_and_table_features_never_use_the_candidates_own_spectra(lib):
    spectra = [S.query_row("m1", "s1", S.S_SAL, S.mh(S.SAL))]
    pairs = S.pairs_for("m1", [S.SAL, S.HB3])
    out = _run(spectra, pairs, lib)
    sal, hb3 = out.loc[("m1", S.key(S.SAL))], out.loc[("m1", S.key(S.HB3))]
    assert hb3["pl_ana_top1_sim"] == pytest.approx(1.0, abs=1e-6)     # for the isomer, salicylic acid is a neighbour
    assert sal["pl_ana_top1_sim"] < 0.99                              # for itself it is removed
    # deleting the candidate's own rows from the library changes none of its pl_ana_ / pl_te_ values
    rows = [r for r in S.base_library_rows() if r["normalized_smiles"] != S.SAL[0]]
    without = _run(spectra, pairs, L.build_library(pd.DataFrame(rows))).loc[("m1", S.key(S.SAL))]
    cols = [c for c in C.ALL_NAMES if c.startswith(("pl_ana_", "pl_te_"))]
    x, y = sal[cols].to_numpy(float), without[cols].to_numpy(float)
    assert (np.isclose(x, y, atol=1e-6) | (np.isnan(x) & np.isnan(y))).all()


def test_count_tables_transfer_a_substructure():
    nitro = ["O=[N+]([O-])c1ccccc1", "Cc1ccc([N+](=O)[O-])cc1", "O=[N+]([O-])c1ccc(Cl)cc1", "CC[N+](=O)[O-]",
             "O=[N+]([O-])c1ccc(O)cc1", "O=[N+]([O-])c1cccc(C)c1", "CCC[N+](=O)[O-]", "O=[N+]([O-])c1ccncc1"]
    plain = ["c1ccccc1C", "Cc1ccc(C)cc1", "Clc1ccc(C)cc1", "CCCC", "Oc1ccc(C)cc1", "Cc1cccc(C)c1", "CCCCC", "Cc1ccncc1"]
    rows = []
    for i, smi in enumerate(nitro):
        rows.append(S.lib_row((smi, "C6H5NO2"), ([46.005, 60.0 + i], [1.0, 0.5]), pmz=200.0 + i))
    for i, smi in enumerate(plain):
        rows.append(S.lib_row((smi, "C7H8"), ([71.049, 80.0 + i], [1.0, 0.5]), pmz=200.0 + i))
    lib = L.build_library(pd.DataFrame(rows))
    q = S.query_row("m1", "s1", ([46.005, 150.0], [1.0, 0.3]), 250.0)
    cands = [("O=[N+]([O-])c1ccc(F)cc1", ""), ("Fc1ccc(C)cc1", "")]
    out = _run([q], S.pairs_for("m1", cands), lib)
    with_nitro, without = out.iloc[0], out.iloc[1]
    assert with_nitro["pl_te_frag_llr"] > 0 > without["pl_te_frag_llr"]
    assert with_nitro["pl_te_morgan_frag_llr"] > without["pl_te_morgan_frag_llr"]
    assert with_nitro["pl_te_frag_best_key"] > 0.2 and without["pl_te_frag_worst_key"] < -0.2
    assert with_nitro["pl_te_frag_cos"] > 0 > without["pl_te_frag_cos"]
    assert with_nitro["pl_te_bin_tanimoto"] > without["pl_te_bin_tanimoto"]
    assert with_nitro["pl_te_units_supported"] == 0.5                 # 46.005 has 8 structures, 150.0 none
    # worked number: the nitro key N-O (all 8 structures showing the bin have it, half of the library does)
    # P = (8 + 5 * 0.5) / (8 + 5) = 0.808, ln(0.808 / 0.5) = 0.480 for that unit; the other unit is silent
    assert with_nitro["pl_te_frag_best_key"] == pytest.approx(np.log((8 + 2.5) / 13 / 0.5) / 2, abs=1e-3)
    assert without["pl_te_frag_worst_key"] == pytest.approx(np.log((1 - (8 + 2.5) / 13) / 0.5) / 2, abs=1e-3)
