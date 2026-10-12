import numpy as np
import pandas as pd
import pytest

from features.common import chem
from features.f4_pm import compute as C
from features.f4_pm.tests import helpers as H

Q = H.QUERCETIN
SMI_Q = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"       # quercetin, C15H10O7


def run(spectra, pairs, **kw):
    kw.setdefault("calibration", H.FLAT_CAL)
    return C.compute(H.frame(spectra), H.pairs(pairs), include_dropped=True, **kw)


def one(spectra, formula, **kw):
    return run(spectra, [("m1", "K1", None, formula)], **kw).iloc[0]


# ------------------------------------------------------------------ interface
def test_columns_dtype_index():
    out = C.compute(H.frame([H.spectrum("m1", "[M+H]+", Q, H.quercetin_peaks())]),
                    H.pairs([("m1", "K1", SMI_Q, None), ("m1", "K2", "CCO", None)]), calibration=H.FLAT_CAL)
    assert list(out.columns) == C.FEATURE_NAMES
    assert set(C.RANKER_FEATURES) <= set(C.FEATURE_NAMES)
    assert (out.dtypes == "float32").all()
    assert out.index.names == ["molecule_id", "cand_key"]
    assert list(out.index) == [("m1", "K1"), ("m1", "K2")]
    assert not np.isinf(out.to_numpy()).any()


def test_formula_column_and_smiles_agree():
    sp = [H.spectrum("m1", "[M+H]+", Q, H.quercetin_peaks(), ppm=1.0)]
    a = run(sp, [("m1", "K1", SMI_Q, None)]).iloc[0]
    b = run(sp, [("m1", "K1", None, Q)]).iloc[0]
    pd.testing.assert_series_equal(a, b, check_names=False)


# ------------------------------------------------------------------ mass
def test_mass_error_and_calibration():
    cal = {"[M+H]+": {"offset_ppm": 2.0, "mad_ppm": 0.6745, "n": 300, "reliable": True}}
    r = one([H.spectrum("m1", "[M+H]+", Q, H.quercetin_peaks(), ppm=3.0)], Q, calibration=cal)
    assert r.pm_mass_ppm_raw == pytest.approx(3.0, abs=1e-3)
    assert r.pm_mass_ppm == pytest.approx(1.0, abs=1e-3)
    assert r.pm_mass_abs_z == pytest.approx(1.0, abs=2e-3)        # sigma = 1.4826 * 0.6745 = 1.0
    assert r.pm_mass_frac_within == 1.0
    assert np.isnan(r.pm_mass_abs_z_neg) and np.isnan(r.pm_mass_pol_agree)


def test_mass_pools_adducts_not_spectra():
    base = [H.spectrum("m1", "[M+H]+", Q, H.quercetin_peaks(), ppm=2.0),
            H.spectrum("m1", "[M-H]-", Q, [(151.0037, 1.0)], ppm=-2.0)]
    r = one(base, Q)
    assert r.pm_mass_ppm == pytest.approx(0.0, abs=1e-3)          # opposite errors cancel
    assert r.pm_mass_z_max == pytest.approx(2.0, abs=2e-3)        # but the worst adduct does not
    assert r.pm_mass_chi2 == pytest.approx(4.0, abs=1e-2)
    assert r.pm_mass_pol_agree == 1.0
    # five more replicate spectra of one adduct do not change the pooled error
    more = base + [H.spectrum("m1", "[M+H]+", Q, H.quercetin_peaks(), ppm=2.0, ce=(e,)) for e in (30., 40., 50., 60., 70.)]
    assert one(more, Q).pm_mass_ppm == pytest.approx(0.0, abs=1e-3)


def test_wrong_mass_is_far_and_out_of_tolerance():
    r = one([H.spectrum("m1", "[M+H]+", Q, H.quercetin_peaks())], "C16H14O6")   # +36.4 mDa
    assert r.pm_mass_abs_z > 50 and r.pm_mass_frac_within == 0.0


def test_calibration_fallbacks():
    sp = [H.spectrum("m1", "[M+K]+", Q, [(150.0, 1.0)], ppm=1.0)]
    cal = {"[M+H]+": {"offset_ppm": 2.0, "mad_ppm": 0.6745, "n": 300, "reliable": True},
           "[M+K]+": {"offset_ppm": 9.0, "mad_ppm": 0.1, "n": 3, "reliable": False}}
    assert one(sp, Q, calibration=cal).pm_mass_ppm == pytest.approx(-1.0, abs=1e-3)   # polarity pool, not the n=3 row
    assert one(sp, Q, calibration={}).pm_mass_ppm == pytest.approx(1.0, abs=1e-3)     # MassTol default offset 0


# ------------------------------------------------------------------ isotope
def test_isotope_errors():
    sp = [H.spectrum("m1", "[M+H]+", Q, H.quercetin_peaks())]
    t1 = 15 * 0.010816 + 11 * 0.000115 + 7 * 0.000381
    r = one(sp, Q, qc=H.qc_frame({"m1": {"qc_iso_m1_ratio": 0.150, "qc_iso_m2_ratio": 0.004}}))
    assert r.pm_iso_m1_err == pytest.approx(0.150 - t1, abs=1e-5)
    assert r.pm_iso_m2_err == pytest.approx(0.004, abs=1e-6)                 # no S, Cl, Br: H = 0
    assert r.pm_iso_heavy_match == pytest.approx(1 - 0.004 / 0.05, abs=1e-5)
    r = one(sp, Q)
    assert np.isnan(r.pm_iso_m1_err) and np.isnan(r.pm_iso_heavy_match)


def test_isotope_halogen_consistency():
    dichloro, decoy = "C16H14Cl2N4O3", "C19H19N3O5"
    sp = [H.spectrum("m1", "[M+H]+", dichloro, [(150.0, 1.0)])]
    qc = H.qc_frame({"m1": {"qc_iso_m1_ratio": 0.19, "qc_iso_m2_ratio": 0.677}})
    a, b = one(sp, dichloro, qc=qc), one(sp, decoy, qc=qc)
    assert a.pm_iso_m2_err == pytest.approx(0.677 - 2 * 0.319957, abs=1e-5)
    assert a.pm_iso_heavy_match > 0.9
    assert b.pm_iso_m2_err == pytest.approx(0.677, abs=1e-6) and b.pm_iso_heavy_match == 0.0


# ------------------------------------------------------------------ formula-level explanation
def test_true_formula_explains_everything_decoy_does_not():
    sp = [H.spectrum("m1", "[M+H]+", Q, H.quercetin_peaks())]
    t, d = one(sp, Q), one(sp, "C14H14O8")
    assert t.pm_fx_int_share == pytest.approx(1.0) and t.pm_fx_peak_share == pytest.approx(1.0)
    assert t.pm_fx_max_unexpl == 0.0 and t.pm_fx_n_unexpl_strong == 0.0 and t.pm_fx_top5_unexpl == 0.0
    assert t.pm_fx_ee_share == pytest.approx(1.0) and t.pm_fx_oe_share == 0.0
    assert t.pm_fx_sensible_loss_share == pytest.approx(1.0)
    assert t.pm_fx_abs_ppm == pytest.approx(0.0, abs=1e-3)
    assert d.pm_fx_int_share < 1.0
    assert d.pm_fx_max_unexpl >= 0.2                      # C15H9O6+ (0.2) cannot come from C14
    assert d.pm_fx_n_unexpl_strong >= 1.0
    assert np.isnan(t.pm_fx_need_hetero_share)           # C, H, O only


def test_soft_share_follows_the_error_model():
    p = C.DEFAULT_PARAMS
    at_offset = one([H.spectrum("m1", "[M+H]+", Q, H.quercetin_peaks(p.frag_offset_mda_pos))], Q)
    assert at_offset.pm_fx_soft_share == pytest.approx(1.0, abs=1e-6)
    assert at_offset.pm_fx_abs_mda == pytest.approx(0.0, abs=1e-6)
    off = one([H.spectrum("m1", "[M+H]+", Q, H.quercetin_peaks(p.frag_offset_mda_pos + 2.0))], Q)
    assert off.pm_fx_int_share == pytest.approx(1.0)      # still inside the shared 3 mDa window
    assert off.pm_fx_soft_share < 0.1                     # but two mDa from where the instrument puts it
    assert off.pm_fx_abs_mda == pytest.approx(2.0, abs=1e-6)
    assert off.pm_fx_mda_mad == pytest.approx(0.0, abs=1e-6)   # self-calibrated: a constant shift is no scatter


def test_precursor_isotopes_and_c13_satellites_are_ignored():
    peaks = H.quercetin_peaks()
    pmz = chem.ion_mz(chem.formula_mass(Q), "[M+H]+")
    noisy = peaks + [(pmz, 0.9), (pmz + 1.00335, 0.15), (H.ion_mz("C7H5O4") + 1.00335, 0.08)]
    a = one([H.spectrum("m1", "[M+H]+", Q, peaks)], Q)
    b = one([H.spectrum("m1", "[M+H]+", Q, noisy)], Q)
    assert b.pm_fx_int_share == pytest.approx(a.pm_fx_int_share)
    assert b.pm_fx_peak_share == pytest.approx(1.0)


def test_redundant_merged_spectrum_is_not_pooled():
    good = H.spectrum("m1", "[M+H]+", Q, H.quercetin_peaks(), ce=(20.0,))
    bad = H.spectrum("m1", "[M+H]+", Q, [(121.5, 1.0), (H.ion_mz("C7H5O4"), 1.0)], ce=(40.0,))
    merged = H.spectrum("m1", "[M+H]+", Q, H.quercetin_peaks() + [(121.5, 0.5)], ce=(20.0, 40.0))
    lone = H.spectrum("m1", "[M+H]+", Q, H.quercetin_peaks() + [(121.5, 0.5)], ce=(20.0, 50.0))
    two = one([good, bad], Q)
    assert two.pm_fx_int_share == pytest.approx(0.75)                       # (1.0 + 0.5) / 2
    assert one([good, bad, merged], Q).pm_fx_int_share == pytest.approx(0.75)   # both energies exist as singles
    assert one([good, bad, lone], Q).pm_fx_int_share != pytest.approx(0.75)     # 50 eV has no single: independent


def test_worst_spectrum_and_polarity_split():
    pos = H.spectrum("m1", "[M+H]+", Q, H.quercetin_peaks(C.DEFAULT_PARAMS.frag_offset_mda_pos))
    neg = H.spectrum("m1", "[M-H]-", Q, [(H.ion_mz("C7H3O4", -1), 1.0), (120.5, 1.0)])
    r = one([pos, neg], Q)
    assert r.pm_fx_soft_share_pos == pytest.approx(1.0, abs=1e-6)
    assert r.pm_fx_soft_share_neg == pytest.approx(0.5, abs=1e-6)
    assert r.pm_fx_soft_share_min == pytest.approx(0.5, abs=1e-6)
    assert r.pm_fx_max_unexpl == pytest.approx(1.0)


def test_chance_share_grows_with_the_formula():
    sp = [H.spectrum("m1", "[M+H]+", Q, H.quercetin_peaks())]
    small = one(sp, Q)
    big = one(sp, "C30H40N6O12S2Cl2")
    assert 0.0 <= small.pm_fx_chance_share < big.pm_fx_chance_share <= 1.0
    assert small.pm_fx_excess_share == pytest.approx(small.pm_fx_int_share - small.pm_fx_chance_share, abs=1e-6)


def test_need_element_shares():
    f = "C7H7NO2S"
    peaks = [(H.ion_mz("C6H5O2S"), 1.0), (H.ion_mz("C6H6N"), 0.5), (H.ion_mz("C6H5"), 0.5)]
    r = one([H.spectrum("m1", "[M+H]+", f, peaks)], f)
    assert r.pm_fx_need_sp_share == pytest.approx(0.5)
    assert r.pm_fx_need_n_share == pytest.approx(0.25)
    assert r.pm_fx_need_hetero_share == pytest.approx(0.75)
    assert np.isnan(r.pm_fx_need_halogen_share)


# ------------------------------------------------------------------ evidence against groups
def _w(key):
    """Live weights of one map entry (measured since 2026-10-09; the tests must not hard-code them)."""
    from features.f4_pm.evmap import ENTRIES
    return ENTRIES[key].w_agree, ENTRIES[key].w_conflict


def _ev(qc_cols, cs_cols):
    sp = [H.spectrum("m1", "[M+H]+", "C21H20O12", [(303.0499, 1.0)])]
    return one(sp, "C21H20O12", qc=H.qc_frame({"m1": qc_cols}), cs=H.cs_frame({"K1": cs_cols}))


def test_hexose_loss_without_hexoside_is_conflict_only():
    r = _ev({"qc_nl_hexose": 0.8}, {"cs_n_hexoside_o": 0, "cs_n_sugar_any": 0})
    assert r.pm_ev_hexose_net == pytest.approx(-0.8)
    assert r.pm_ev_agree_total == 0.0 and r.pm_ev_n_agree == 0.0
    assert r.pm_ev_conflict_total == pytest.approx(_w("nl_hexose")[1] * 0.8)
    assert r.pm_ev_conflict_max == pytest.approx(_w("nl_hexose")[1] * 0.8)
    assert r.pm_ev_n_conflict == 1.0
    assert r.pm_ev_agree_share == 0.0


def test_hexose_loss_with_hexoside_is_agreement_only():
    r = _ev({"qc_nl_hexose": 0.8}, {"cs_n_hexoside_o": 1, "cs_n_sugar_any": 1})
    assert r.pm_ev_hexose_net == pytest.approx(0.8)
    assert r.pm_ev_agree_total == pytest.approx(_w("nl_hexose")[0] * 0.8)
    assert r.pm_ev_conflict_total == 0.0 and r.pm_ev_n_conflict == 0.0
    assert r.pm_ev_agree_share == 1.0
    assert r.pm_ev_hexose_miss == pytest.approx(0.2)


def test_secondary_producer_is_neutral():
    r = _ev({"qc_nl_hexose": 0.8}, {"cs_n_hexoside_o": 0, "cs_n_sugar_any": 1})
    assert r.pm_ev_hexose_net == 0.0
    assert r.pm_ev_agree_total == 0.0 and r.pm_ev_conflict_total == 0.0
    assert np.isnan(r.pm_ev_agree_share)


def test_count_and_all_conditions():
    one_hex = {"cs_n_hexoside_o": 1, "cs_n_sugar_any": 1, "cs_n_deoxyhexoside": 0}
    assert _ev({"qc_nl_dihexose": 0.6}, one_hex).pm_ev_hexose_net == pytest.approx(-0.6)     # needs two
    two_hex = {"cs_n_hexoside_o": 2, "cs_n_sugar_any": 2, "cs_n_deoxyhexoside": 0}
    assert _ev({"qc_nl_dihexose": 0.6}, two_hex).pm_ev_hexose_net == pytest.approx(0.6)
    assert _ev({"qc_nl_hex_dhex": 0.5}, two_hex).pm_ev_sugar_other_net == 0.0                # two sugars: neutral
    rut = {"cs_n_hexoside_o": 1, "cs_n_sugar_any": 2, "cs_n_deoxyhexoside": 1}
    assert _ev({"qc_nl_hex_dhex": 0.5}, rut).pm_ev_sugar_other_net == pytest.approx(0.5)


def test_type_matched_acyl():
    r = _ev({"qc_nl_caffeoyl": 0.7, "qc_nl_feruloyl": 0.4}, {"cs_n_caffeoyl_ester": 1, "cs_n_feruloyl_ester": 0})
    assert r.pm_ev_acyl_net == pytest.approx(0.7 - 0.4)
    assert r.pm_ev_agree_total == pytest.approx(_w("nl_caffeoyl")[0] * 0.7)
    assert r.pm_ev_conflict_total == pytest.approx(_w("nl_feruloyl")[1] * 0.4)


def test_revised_membership_2026_10_09():
    # methyl formate has the formula of acetic acid: a methyl ester agrees with the C2H4O2 loss
    r = _ev({"qc_nl_c2h4o2": 0.6}, {"cs_n_acetyl_ester": 0, "cs_n_methyl_ester": 1, "cs_n_hexoside_c": 0, "cs_n_cooh": 0})
    assert r.pm_ev_acetyl_net == pytest.approx(0.6)
    # an ester or an amide alone no longer excuses a CO2 loss, and a plain amide no longer excuses NH3
    co2 = {"cs_n_cooh": 0, "cs_n_lactone": 0, "cs_n_glucuronide": 0, "cs_n_malonyl_ester": 0, "cs_n_ester": 2, "cs_n_amide": 1}
    assert _ev({"qc_nl_co2": 0.5}, co2).pm_ev_carboxyl_net == pytest.approx(-0.5)
    nh3 = {"cs_n_amine_primary": 0, "cs_n_amide_primary": 0, "cs_n_guanidine": 0, "cs_n_amide": 2}
    assert _ev({"qc_nl_nh3": 0.5}, nh3).pm_ev_ammonia_net == pytest.approx(-0.5)
    assert _ev({"qc_nl_nh3": 0.5}, dict(nh3, cs_n_guanidine=1)).pm_ev_ammonia_net == pytest.approx(0.5)


def test_hydroxycinnamoyl_ions_third_batch():
    absent = {"cs_n_feruloyl_ester": 0, "cs_n_coumaroyl_ester": 0, "cs_n_caffeoyl_ester": 0, "cs_n_methoxy_aryl": 0,
              "cs_n_oh_phenol": 0, "cs_n_lactone": 0, "cs_n_catechol": 0}
    fer = dict(absent, cs_n_feruloyl_ester=1, cs_n_methoxy_aryl=1, cs_n_oh_phenol=1)
    assert _ev({"qc_ion_feruloyl_acylium": 0.9}, fer).pm_ev_acyl_net == pytest.approx(0.9)
    assert _ev({"qc_ion_feruloyl_acylium": 0.9}, absent).pm_ev_acyl_net == pytest.approx(-0.9)
    # a methoxy arene alone (scopoletin-type coumarins give C10H9O3+ too) is neutral, not a conflict
    assert _ev({"qc_ion_feruloyl_acylium": 0.9}, dict(absent, cs_n_methoxy_aryl=1)).pm_ev_acyl_net == 0.0
    cou = dict(absent, cs_n_coumaroyl_ester=1, cs_n_oh_phenol=1)
    assert _ev({"qc_ion_coumaroyl_acylium": 0.5, "qc_ion_coumarate": 0.7}, cou).pm_ev_acyl_net == pytest.approx(0.7)
    assert _ev({"qc_ion_coumaroyl_acylium": 0.5}, dict(absent, cs_n_lactone=1)).pm_ev_acyl_net == 0.0   # coumarin


def test_miss_semantics():
    present = {"cs_n_hexoside_o": 1, "cs_n_sugar_any": 1}
    assert _ev({"qc_nl_hexose": 0.1, "qc_ion_hex_oxonium": 0.0}, present).pm_ev_hexose_miss == pytest.approx(0.9)
    assert _ev({"qc_nl_hexose": 0.0}, {"cs_n_hexoside_o": 0}).pm_ev_hexose_miss == 0.0       # nothing to miss
    assert np.isnan(_ev({"qc_nl_hexose": np.nan}, present).pm_ev_hexose_miss)                # could not look
    r = _ev({"qc_nl_hexose": 0.0, "qc_nl_co2": 0.2}, {"cs_n_hexoside_o": 1, "cs_n_cooh": 1})
    assert r.pm_ev_miss_total == pytest.approx(0.7 * 1.0 + 0.3 * 0.8)


def test_evidence_needs_both_frames_and_tolerates_missing_columns():
    sp = [H.spectrum("m1", "[M+H]+", Q, H.quercetin_peaks())]
    assert np.isnan(one(sp, Q, qc=H.qc_frame({"m1": {"qc_nl_hexose": 0.8}})).pm_ev_hexose_net)
    assert np.isnan(one(sp, Q, cs=H.cs_frame({"K1": {"cs_n_hexoside_o": 1}})).pm_ev_hexose_net)
    r = one(sp, Q, qc=H.qc_frame({"m1": {"qc_nl_hexose": 0.8}}), cs=H.cs_frame({"K1": {"cs_n_cooh": 1}}))
    assert np.isnan(r.pm_ev_hexose_net)            # no hexoside column: cannot say
    assert np.isnan(r.pm_ev_carboxyl_net)          # no carboxyl detector column: cannot say
    assert np.isnan(r.pm_ev_agree_total)


def test_formula_level_evidence():
    sp = [H.spectrum("m1", "[M-H]-", "C20H22O9", [(150.0, 1.0)])]
    qc = H.qc_frame({"m1": {"qc_nl_h2o": 0.8, "qc_nl_co2": 0.5, "qc_nl_so3": 0.7, "qc_ion_hso4": 0.6,
                            "qc_ion_phenoxide": 0.3}})
    r = one(sp, "C20H22O9", qc=qc)
    assert r.pm_ev_loss_formula_conflict == pytest.approx(0.7)
    assert r.pm_ev_loss_formula_share == pytest.approx(1.3 / 2.0)
    assert r.pm_ev_ion_formula_conflict == pytest.approx(0.6)
    ok = one(sp, "C20H22O9", qc=H.qc_frame({"m1": {"qc_nl_h2o": 0.8}}))
    assert ok.pm_ev_loss_formula_conflict == 0.0 and np.isnan(ok.pm_ev_ion_formula_conflict)


# ------------------------------------------------------------------ adducts against sites
def _ad(adducts, qa_cols, cs_cols, formula=Q):
    sp = [H.spectrum("m1", a, formula, [(150.0, 1.0)]) for a in adducts]
    return one(sp, formula, qa=H.qc_frame({"m1": qa_cols}), cs=H.cs_frame({"K1": cs_cols}))


def test_cation_adduct_without_protonated_ion_against_amine():
    qa = {"qa_cmp_has_mh": 0, "qa_cmp_has_mna": 1, "qa_cmp_has_mk": 0, "qa_cmp_has_mnh4": 1,
          "qa_cmp_n_pos": 2, "qa_cmp_n_neg": 0}
    amine = {"cs_ion_n_basic_n": 1, "cs_ion_acid_class": 0, "cs_ion_n_hbd": 0}
    sugar = {"cs_ion_n_basic_n": 0, "cs_ion_acid_class": 1, "cs_ion_n_hbd": 4}
    assert _ad(["[M+Na]+", "[M+NH4]+"], qa, amine).pm_ad_cat_noh_base == 1.0
    assert _ad(["[M+Na]+", "[M+NH4]+"], qa, sugar).pm_ad_cat_noh_base == 0.0
    with_h = dict(qa, qa_cmp_has_mh=1)
    assert _ad(["[M+Na]+", "[M+H]+"], with_h, amine).pm_ad_cat_noh_base == 0.0
    none = dict(with_h, qa_cmp_has_mna=0, qa_cmp_has_mnh4=0)
    assert np.isnan(_ad(["[M+H]+"], none, amine).pm_ad_cat_noh_base)
    # a water-loss adduct is a protonated ion
    assert _ad(["[M+Na]+", "[M-H2O+H]+"], qa, amine).pm_ad_cat_noh_base == 0.0


def test_negative_mode_site_features():
    qa = {"qa_cmp_has_mh": 1, "qa_cmp_has_mh_neg": 1, "qa_cmp_has_mfa": 0, "qa_cmp_has_mcl": 0,
          "qa_cmp_n_pos": 1, "qa_cmp_n_neg": 1}
    for cls, want in ((0, 1.0), (1, 2 / 3), (2, 1 / 3), (3, 0.0), (4, 0.0)):
        r = _ad(["[M+H]+", "[M-H]-"], qa, {"cs_ion_n_basic_n": 1, "cs_ion_acid_class": cls, "cs_ion_n_hbd": 1})
        assert r.pm_ad_deprot_acid_gap == pytest.approx(want, abs=1e-6)
        assert r.pm_ad_neg_seen_base_only == (1.0 if cls < 2 else 0.0)
        assert np.isnan(r.pm_ad_neg_absent_acid) and np.isnan(r.pm_ad_pos_absent_base)
    fa = {"qa_cmp_has_mh": 0, "qa_cmp_has_mh_neg": 0, "qa_cmp_has_mfa": 1, "qa_cmp_has_mcl": 0,
          "qa_cmp_n_pos": 0, "qa_cmp_n_neg": 1}
    acid = _ad(["[M+CH2O2-H]-"], fa, {"cs_ion_n_basic_n": 1, "cs_ion_acid_class": 3, "cs_ion_n_hbd": 1})
    assert acid.pm_ad_anion_noh_acid == 1.0 and acid.pm_ad_anion_no_donor == 0.0
    assert acid.pm_ad_pos_absent_base == 1.0 and np.isnan(acid.pm_ad_deprot_acid_gap)
    inert = _ad(["[M+CH2O2-H]-"], fa, {"cs_ion_n_basic_n": 0, "cs_ion_acid_class": 0, "cs_ion_n_hbd": 0})
    assert inert.pm_ad_anion_noh_acid == 0.0 and inert.pm_ad_anion_no_donor == 1.0
    pos_only = {"qa_cmp_has_mh": 1, "qa_cmp_has_mh_neg": 0, "qa_cmp_n_pos": 1, "qa_cmp_n_neg": 0}
    assert _ad(["[M+H]+"], pos_only, {"cs_ion_n_basic_n": 0, "cs_ion_acid_class": 3}).pm_ad_neg_absent_acid == 1.0


def test_water_loss_adducts():
    cs = {"cs_n_oh_aliphatic": 1, "cs_n_cooh": 0}
    assert _ad(["[M-2H2O+H]+"], {}, cs).pm_ad_dehyd_site_deficit == pytest.approx(0.5)
    assert _ad(["[M-H2O+H]+"], {}, cs).pm_ad_dehyd_site_deficit == 0.0
    assert np.isnan(_ad(["[M+H]+"], {}, cs).pm_ad_dehyd_site_deficit)
    r = _ad(["[M-H2O+H]+", "[M+H]+"], {}, cs, formula="C10H20")
    assert r.pm_ad_ion_impossible == pytest.approx(0.5)
    assert _ad(["[M+H]+"], {}, cs).pm_ad_ion_impossible == 0.0


# ------------------------------------------------------------------ pool
def test_pool_context():
    sp = [H.spectrum("m1", "[M+H]+", Q, H.quercetin_peaks())]
    out = run(sp, [("m1", "A", None, Q), ("m1", "B", None, Q), ("m1", "C", None, Q),
                   ("m1", "D", None, "C14H14O8"), ("m2", "E", None, Q)])
    assert out.loc[("m1", "A")].pm_pool_log_size == pytest.approx(np.log10(4))
    assert out.loc[("m1", "A")].pm_pool_n_formulas == 2.0
    assert out.loc[("m1", "A")].pm_pool_formula_share == pytest.approx(0.75)
    assert out.loc[("m1", "D")].pm_pool_formula_share == pytest.approx(0.25)
    assert out.loc[("m2", "E")].pm_pool_log_size == 0.0
    # isomers get identical formula-level features
    a, b = out.loc[("m1", "A")], out.loc[("m1", "B")]
    cols = [c for c in out.columns if c.startswith(("pm_mass", "pm_fx", "pm_iso"))]
    pd.testing.assert_series_equal(a[cols], b[cols], check_names=False)
    assert np.isnan(out.loc[("m2", "E")].pm_mass_ppm)      # m2 has no spectrum


# ------------------------------------------------------------------ invariants
def test_peak_order_does_not_matter():
    peaks = H.quercetin_peaks() + [(121.0284, 0.6), (99.5, 0.3), (H.ion_mz("C7H5O4") + 1.00335, 0.05)]
    a = one([H.spectrum("m1", "[M+H]+", Q, peaks)], Q)
    b = one([H.spectrum("m1", "[M+H]+", Q, peaks[::-1])], Q)
    pd.testing.assert_series_equal(a, b, check_names=False)


def test_degenerate_inputs_do_not_raise():
    rows = [H.spectrum("m1", "[M+H]+", Q, []),                                  # empty spectrum
            H.spectrum("m1", "[M+H]+", Q, H.quercetin_peaks(), ce=None),         # null collision energy
            H.spectrum("m1", "[M+XYZ]+", Q, H.quercetin_peaks(), precursor_mz=300.0),   # unknown adduct
            H.spectrum("m1", "[M+H]+", Q, [(float("nan"), 1.0), (100.0, 0.0)])]  # nothing survives cleaning
    rows[0]["ms2_mzs"] = None
    out = run(rows, [("m1", "K1", SMI_Q, None), ("m1", "K2", "not a smiles", None), ("m1", "K3", None, None)])
    good, bad = out.loc[("m1", "K1")], out.loc[("m1", "K2")]
    assert good.pm_fx_int_share == pytest.approx(1.0)       # only the second spectrum has usable peaks
    assert np.isfinite(good.pm_mass_ppm)
    assert bad.drop(["pm_pool_log_size", "pm_pool_n_formulas"]).isna().all()
    assert bad.pm_pool_log_size == pytest.approx(np.log10(3)) and bad.pm_pool_n_formulas == 1.0
    assert out.loc[("m1", "K3")].drop(["pm_pool_log_size", "pm_pool_n_formulas"]).isna().all()


def test_only_unknown_adducts_gives_nan_not_error():
    out = run([H.spectrum("m1", "[M+XYZ]+", Q, H.quercetin_peaks(), precursor_mz=300.0)], [("m1", "K1", None, Q)])
    r = out.iloc[0]
    assert np.isnan(r.pm_mass_ppm) and np.isnan(r.pm_fx_int_share) and np.isnan(r.pm_ad_ion_impossible)


def test_empty_pairs():
    out = C.compute(H.frame([H.spectrum("m1", "[M+H]+", Q, H.quercetin_peaks())]), H.pairs([]).assign(smiles=[]))
    assert len(out) == 0 and list(out.columns) == C.FEATURE_NAMES


def test_charged_candidate_mass_uses_electron():
    # choline cation C5H14NO+: its m/z as [M]+ is the atom sum minus one electron
    comp, charge = C._composition(None, "C[N+](C)(C)CCO")
    assert comp == {"C": 5, "H": 14, "N": 1, "O": 1} and charge == 1


# ------------------------------------------------------------------ crosses with F2 composite detectors
def test_carbon_estimate_and_fragment_doublets():
    sp = [H.spectrum("m1", "[M+H]+", Q, H.quercetin_peaks())]
    t1 = 15 * 0.010816 + 11 * 0.000115 + 7 * 0.000381
    r = one(sp, Q, qc=H.qc_frame({"m1": {"qc_iso_c_est": 16.1, "qc_iso_frag_m2": 0.6}}))
    assert r.pm_iso_c_est_err == pytest.approx(16.1 - t1 / 0.010816, abs=1e-4)
    assert r.pm_iso_frag_heavy_net == pytest.approx(-0.6)          # no Cl or Br in quercetin
    f = "C14H18BrFN2O"
    r = one([H.spectrum("m1", "[M+H]+", f, [(150.0, 1.0)])], f, qc=H.qc_frame({"m1": {"qc_iso_frag_m2": 0.6}}))
    assert r.pm_iso_frag_heavy_net == pytest.approx(0.6)
    assert np.isnan(r.pm_iso_c_est_err)


def test_chain_counts_against_groups():
    r = _ev({"qc_chain_h2o_n": 3, "qc_chain_sugar_n": 2, "qc_ev_terpenoid": 0.5},
            {"cs_n_oh_aliphatic": 1, "cs_n_cooh": 0, "cs_n_sugar_any": 1, "cs_sk_fsp3": 0.8})
    assert r.pm_ev_water_chain_deficit == 2.0
    assert r.pm_ev_sugar_chain_gap == 1.0
    assert r.pm_ev_terpenoid_fsp3 == pytest.approx(0.5 * 0.6)
    r = _ev({"qc_chain_h2o_n": 1, "qc_chain_sugar_n": 0, "qc_ev_terpenoid": 0.5},
            {"cs_n_oh_aliphatic": 4, "cs_n_cooh": 1, "cs_n_sugar_any": 3, "cs_sk_fsp3": 0.1})
    assert r.pm_ev_water_chain_deficit == 0.0
    assert r.pm_ev_sugar_chain_gap == -3.0
    assert r.pm_ev_terpenoid_fsp3 == pytest.approx(0.5 * -0.8)
    r = _ev({"qc_nl_hexose": 0.5}, {"cs_n_hexoside_o": 1})          # chain columns absent: NaN, no error
    assert np.isnan(r.pm_ev_water_chain_deficit) and np.isnan(r.pm_ev_sugar_chain_gap)


def test_remaining_formula_statistics():
    # ion C15H11O7+ has RDBE 10.5; C14H3O2+ has 13.5 (more than one above), C7H5O4+ 5.5
    peaks = [(H.ion_mz("C14H3O2"), 1.0), (H.ion_mz("C7H5O4"), 1.0)]
    r = one([H.spectrum("m1", "[M+H]+", Q, peaks)], Q)
    assert r.pm_fx_rdbe_over_share == pytest.approx(0.5)
    assert r.pm_fx_n_expl_per_peak >= 1.0
    assert r.pm_fx_int_share_hi == pytest.approx(1.0)               # both peaks lie above half of 303.05
    r = one([H.spectrum("m1", "[M+H]+", Q, [(H.ion_mz("C6H5O2"), 1.0), (250.5, 0.5)])], Q)
    assert r.pm_fx_int_share_hi == 0.0 and r.pm_fx_int_share == pytest.approx(1.0 / 1.5)
    assert r.pm_mass_abs_z_pos == pytest.approx(r.pm_mass_abs_z)


@pytest.mark.parametrize("chem_name", [c.name for c in C.CHEMISTRIES if c.net_col])
def test_every_chemistry_net_conflicts_and_agrees(chem_name):
    from features.f4_pm.evmap import ENTRIES
    c = next(x for x in C.CHEMISTRIES if x.name == chem_name)
    key = c.keys[0]
    ent = ENTRIES[key]
    absent = {"cs_n_" + x: 0 for x in ent.producers + ent.also}
    present = dict(absent, **{"cs_n_" + x: ent.min_count for x in ent.producers})
    assert _ev({"qc_" + key: 0.8}, absent)[f"pm_ev_{chem_name}_net"] == pytest.approx(-0.8)
    assert _ev({"qc_" + key: 0.8}, present)[f"pm_ev_{chem_name}_net"] == pytest.approx(0.8)
    assert _ev({"qc_" + key: 0.0}, present)[f"pm_ev_{chem_name}_net"] == 0.0


# ------------------------------------------------------------------ electron-mass switch
def test_electron_offset_switch():
    cal = {"[M+H]+": {"offset_ppm": 2.0, "mad_ppm": 0.6745, "n": 300, "reliable": True},
           "[M-H]-": {"offset_ppm": 0.5, "mad_ppm": 0.6745, "n": 300, "reliable": True}}
    pmz = chem.ion_mz(chem.formula_mass(Q), "[M+H]+")
    e_ppm = chem.ELECTRON / pmz * 1e6
    sp = [H.spectrum("m1", "[M+H]+", Q, H.quercetin_peaks(), ppm=2.0)]
    on = one(sp, Q, calibration=cal)
    off = one(sp, Q, calibration=cal, params=C.Params(electron_offset=0.0))
    assert on.pm_mass_ppm == pytest.approx(0.0, abs=1e-3)
    assert off.pm_mass_ppm == pytest.approx(e_ppm, abs=2e-3)           # the electron term is no longer removed
    assert off.pm_fx_abs_mda == pytest.approx(0.0, abs=1e-6)           # fragments at theory: no offset expected
    assert on.pm_fx_abs_mda == pytest.approx(C.DEFAULT_PARAMS.frag_offset_mda_pos, abs=1e-6)
    neg = [H.spectrum("m1", "[M-H]-", Q, [(H.ion_mz("C7H3O4", -1), 1.0)], ppm=0.5)]
    for k in (0.0, 1.0):                                               # negative mode is untouched
        assert one(neg, Q, calibration=cal, params=C.Params(electron_offset=k)).pm_mass_ppm == pytest.approx(0.0, abs=1e-3)


def test_detect_electron_offset():
    rows = []
    for i in range(25):
        f = f"C{15 + i}H{10 + 2 * i}O7"
        pos = chem.ion_mz(chem.formula_mass(f), "[M+H]+") + chem.ELECTRON      # one electron too heavy
        neg = chem.ion_mz(chem.formula_mass(f), "[M-H]-")
        rows += [H.spectrum(f"m{i}", "[M+H]+", f, [(100.0, 1.0)], precursor_mz=pos),
                 H.spectrum(f"m{i}", "[M-H]-", f, [(100.0, 1.0)], precursor_mz=neg)]
    got = C.detect_electron_offset(H.frame(rows))
    assert got["n"] == 25 and got["gap_mda"] == pytest.approx(0.5486, abs=1e-3) and got["electron_offset"] == 1.0
    for r in rows[::2]:
        r["precursor_mz"] -= chem.ELECTRON
    assert C.detect_electron_offset(H.frame(rows))["electron_offset"] == 0.0
    assert C.detect_electron_offset(H.frame(rows[:10]))["electron_offset"] is None      # too few molecules
