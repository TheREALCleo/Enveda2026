"""Tests for F1: synthetic spectra with known answers, plus invariants."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from features.common import chem
from features.common.chem import DEFAULT_TOL
from features.f1_qa import calibrate, compute as C
from features.f1_qa.compute import FEATURE_NAMES, compute

COLUMNS = ["molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities", "base_peak_intensity",
           "adduct", "ionization_mode", "instrument_type", "precursor_mz", "collision_energy_orig",
           "collision_energy_ev", "collision_energy_orig_units"]
M = 300.13375
_AUTO = object()


def row(mid, mzs, its, adduct="[M+H]+", ce=(40.0,), pmz=None, bpi=1e5, mass=M, mode=_AUTO):
    if pmz is None:
        pmz = chem.ion_mz(mass, adduct)
    if mode is _AUTO:
        mode = "positive" if adduct.endswith("+") else "negative"
    return dict(molecule_id=mid, spectrum_id="s",
                ms2_mzs=np.asarray(mzs, dtype=float), ms2_normalized_intensities=np.asarray(its, dtype=float),
                base_peak_intensity=bpi, adduct=adduct, ionization_mode=mode, instrument_type="timsTOF",
                precursor_mz=pmz, collision_energy_orig=None,
                collision_energy_ev=None if ce is None else np.asarray(ce, dtype=float),
                collision_energy_orig_units="eV")


def frame(rows):
    return pd.DataFrame(rows, columns=COLUMNS)


def one(rows, **kw):
    out = compute(frame(rows), include_dropped=True, **kw)
    assert len(out) == 1
    return out.iloc[0]


def molecule(rows, tol=DEFAULT_TOL):
    """Float64 feature dict of one molecule (the table itself is float32)."""
    df = frame(rows)[list(C.REQUIRED)]
    return C._molecule([C.Spec(r, tol) for r in df.itertuples(index=False)], tol)


# ----------------------------------------------------------------------------- contract
def test_contract_shape_dtype_order():
    rows = [row("b", [100.0, 200.0], [1.0, 0.5]), row("a", [100.0], [1.0]), row("b", [100.0], [1.0], ce=(20.0,))]
    out = compute(frame(rows))
    assert list(out.columns) == FEATURE_NAMES
    assert list(out.index) == ["b", "a"] and out.index.name == "molecule_id"
    assert (out.dtypes == "float32").all()
    assert not np.isinf(out.to_numpy()).any()
    assert len(set(FEATURE_NAMES)) == len(FEATURE_NAMES)
    assert all(n.startswith("qa_") for n in FEATURE_NAMES)


def test_only_test_columns_are_needed():
    df = frame([row("a", [100.0, 200.0], [1.0, 0.5])])
    slim = df[list(C.REQUIRED)]
    pd.testing.assert_frame_equal(compute(df), compute(slim))
    with pytest.raises(KeyError):
        compute(df.drop(columns=["adduct"]))


# ----------------------------------------------------------------------------- composition
def composition_rows():
    p = chem.ion_mz(M, "[M+H]+")
    return [row("m", [100.0, p], [1.0, 0.6], ce=(20.0,)),
            row("m", [100.0, 150.0], [1.0, 0.5], ce=(40.0,)),
            row("m", [80.0, 100.0], [0.5, 1.0], ce=(60.0,)),
            row("m", [80.0, 100.0, 150.0, p], [0.2, 1.0, 0.2, 0.2], ce=(20.0, 40.0, 60.0)),
            row("m", [120.0, 200.0], [1.0, 0.3], adduct="[M-H]-", ce=(40.0,))]


def test_composition_counts():
    f = one(composition_rows())
    assert f.qa_cmp_n_spectra == 5 and f.qa_cmp_n_independent == 4
    assert f.qa_cmp_n_adducts == 2 and f.qa_cmp_n_pos == 4 and f.qa_cmp_n_neg == 1
    assert f.qa_cmp_both_polarities == 1
    assert f.qa_cmp_has_mh == 1 and f.qa_cmp_has_mh_neg == 1
    assert f.qa_cmp_has_mna == 0 and f.qa_cmp_has_mnh4 == 0 and f.qa_cmp_has_mfa == 0
    assert f.qa_cmp_n_ce_distinct == 3 and f.qa_cmp_n_merged == 1 and f.qa_cmp_merged_only == 0
    assert f.qa_cmp_ce_min == 20 and f.qa_cmp_ce_max == 60
    assert f.qa_cmp_pos_no_protonated == 0 and f.qa_cmp_neg_no_deprotonated == 0
    assert f.qa_brk_n_energies == 3 and f.qa_brk_ref_pos == 1 and f.qa_brk_ref_protic == 1


def test_merged_is_not_redundant_when_a_single_is_missing():
    rows = [r for r in composition_rows()
            if not (r["adduct"] == "[M+H]+" and list(r["collision_energy_ev"]) == [20.0])]
    f = one(rows)
    assert f.qa_cmp_n_spectra == 4 and f.qa_cmp_n_independent == 4


def test_adduct_patterns():
    rows = [row("m", [100.0], [1.0], adduct="[M+Na]+", ce=(20.0, 50.0)),
            row("m", [100.0], [1.0], adduct="[M+NH4]+", ce=(20.0, 50.0)),
            row("m", [100.0], [1.0], adduct="[M-H2O+H]+", ce=(20.0, 50.0)),
            row("m", [100.0], [1.0], adduct="[M-2H2O+H]+", ce=(20.0, 50.0)),
            row("m", [100.0], [1.0], adduct="[M+CH2O2-H]-", ce=(20.0, 50.0))]
    f = one(rows)
    assert f.qa_cmp_pos_no_protonated == 1 and f.qa_cmp_neg_no_deprotonated == 1
    assert f.qa_cmp_n_dehydrated == 2 and f.qa_cmp_has_mna == 1 and f.qa_cmp_has_mnh4 == 1 and f.qa_cmp_has_mfa == 1
    assert f.qa_cmp_merged_only == 1 and f.qa_cmp_n_ce_distinct == 0 and f.qa_brk_n_energies == 0
    assert np.isnan(f.qa_brk_ce50_ev) and np.isnan(f.qa_brk_ref_pos)
    assert f.qa_shp_pos_ce_mean == 35 and f.qa_cmp_ce_min == 20 and f.qa_cmp_ce_max == 50
    pos_only = one([row("m", [100.0], [1.0])])
    assert np.isnan(pos_only.qa_cmp_neg_no_deprotonated) and pos_only.qa_cmp_pos_no_protonated == 0


# ----------------------------------------------------------------------------- precursor algebra
def test_neutral_mass_consensus_and_spread():
    rows = [row("m", [100.0], [1.0]), row("m", [100.0], [1.0], adduct="[M+Na]+"),
            row("m", [100.0], [1.0], adduct="[M-H]-", mass=M * (1 + 6e-6))]
    f = molecule(rows)
    assert f["qa_prec_neutral_mass"] == pytest.approx(M, abs=1e-9)
    assert f["qa_prec_mass_spread_ppm"] == pytest.approx(6.0, abs=1e-4)
    single = molecule([row("m", [100.0], [1.0])])
    assert np.isnan(single["qa_prec_mass_spread_ppm"]) and np.isnan(single["qa_prec_within_adduct_spread_ppm"])
    two = molecule([row("m", [100.0], [1.0], pmz=301.1410), row("m", [100.0], [1.0], pmz=301.1413, ce=(20.0,))])
    assert two["qa_prec_within_adduct_spread_ppm"] == pytest.approx(0.0003 / 301.1410 * 1e6, rel=1e-6)


def test_precursor_offset_is_subtracted():
    shifted = chem.ion_mz(M, "[M+H]+") * (1 + 2e-6)
    f0 = molecule([row("m", [100.0], [1.0], pmz=shifted)])
    f2 = molecule([row("m", [100.0], [1.0], pmz=shifted)], chem.MassTol(precursor_offset_ppm=2.0))
    assert f0["qa_prec_neutral_mass"] - M == pytest.approx(shifted - chem.ion_mz(M, "[M+H]+"), abs=1e-9)
    assert f2["qa_prec_neutral_mass"] == pytest.approx(M, abs=1e-7)


@pytest.mark.parametrize("mass, parity, defect", [(435.2410, 1, 0.2410), (1000.6000, 0, 0.6000),
                                                   (180.0634, 0, 0.0634), (999.9000, 1, 0.9000)])
def test_parity_and_defects(mass, parity, defect):
    f = molecule([row("m", [100.0], [1.0], mass=mass)])
    assert f["qa_prec_parity_odd"] == parity
    assert f["qa_prec_mass_defect"] == pytest.approx(defect, abs=1e-6)
    assert f["qa_prec_rmd_ppm"] == pytest.approx(defect / mass * 1e6, rel=1e-5)
    nominal = mass - defect
    assert f["qa_prec_kmd_ch2"] == pytest.approx(nominal - mass * 14.0 / 14.01565006446, abs=1e-6)


def test_kendrick_defect_is_zero_for_alkene_series_and_counts_unsaturation():
    def kmd(formula):
        return molecule([row("m", [50.0], [1.0], mass=chem.formula_mass(formula))])["qa_prec_kmd_ch2"]
    assert kmd("C20H40") == pytest.approx(0.0, abs=1e-6)
    assert kmd("C20H38") - kmd("C20H40") == pytest.approx(0.0134, abs=2e-4)
    assert kmd("C20H40O") - kmd("C20H40") == pytest.approx(0.0229, abs=2e-4)


# ----------------------------------------------------------------------------- signal
def test_signal_levels_and_ratios():
    rows = [row("m", [100.0, 150.0, 200.0], [0.625, 0.375, 1.0], bpi=2e5),               # sum 2.0
            row("m", [100.0], [1.0], adduct="[M+Na]+", bpi=6e4),
            row("m", [100.0], [1.0], adduct="[M-H]-", bpi=2e4, ce=(20.0, 40.0))]
    f = molecule(rows)
    assert f["qa_sig_log_tic_max"] == pytest.approx(math.log10(4e5))
    assert f["qa_sig_log_bpi_max"] == pytest.approx(math.log10(2e5))
    assert f["qa_sig_log_bpi_min"] == pytest.approx(math.log10(2e4))
    assert f["qa_sig_log_tic_pos"] == pytest.approx(math.log10(4e5))
    assert f["qa_sig_log_tic_neg"] == pytest.approx(math.log10(2e4 / 2))                 # merged: per energy
    assert f["qa_sig_logratio_neg_pos"] == pytest.approx(math.log10(1e4 / 4e5))
    assert f["qa_sig_logratio_na_h"] == pytest.approx(math.log10(6e4 / 4e5))
    assert np.isnan(f["qa_sig_logratio_nh4_h"]) and np.isnan(f["qa_sig_logratio_fa_mh"])
    assert f["qa_sig_n_peaks_raw_max"] == 3
    assert f["qa_sig_dyn_range_max"] == pytest.approx(-math.log10(0.375))
    assert f["qa_sig_log_floor_counts"] == pytest.approx(math.log10(6e4))               # floors 7.5e4, 6e4, 2e4


def test_null_base_peak_gives_nan_signal_but_shape_survives():
    f = one([row("m", [100.0, 200.0], [1.0, 1.0], bpi=None),
             row("m", [100.0, 250.0], [1.0, 1.0], bpi=float("nan"), ce=(60.0,))])
    assert np.isnan(f.qa_sig_log_tic_max) and np.isnan(f.qa_sig_log_bpi_max) and np.isnan(f.qa_sig_log_floor_counts)
    assert f.qa_shp_pos_n_peaks_f01 == 3 and np.isfinite(f.qa_shp_pos_entropy)
    assert np.isnan(f.qa_brk_tic_slope) and np.isfinite(f.qa_brk_wmz_slope)


# ----------------------------------------------------------------------------- shape
def test_shape_two_equal_peaks():
    f = molecule([row("m", [100.0, 300.0, 401.003, 401.5], [1.0, 1.0, 0.9, 0.9], pmz=400.0)])
    g = {k[len("qa_shp_pos_"):]: v for k, v in f.items() if k.startswith("qa_shp_pos_")}
    assert g["n_peaks_f01"] == 2 and g["n_peaks_f05"] == 2                              # isotope region ignored
    assert g["entropy"] == pytest.approx(math.log(2))
    assert g["entropy_norm"] == pytest.approx(1.0)
    assert g["top1_share"] == pytest.approx(0.5)
    assert g["wmz_frac"] == pytest.approx(0.5) and g["wmz_sd_frac"] == pytest.approx(0.25)
    assert g["band_lo"] == pytest.approx(0.5) and g["band_mid"] == 0 and g["band_hi"] == pytest.approx(0.5)
    assert g["min_mz"] == pytest.approx(100.0) and g["max_gap_frac"] == pytest.approx(0.5)
    assert g["survival"] == 0 and g["grass_share"] == 0 and g["ce_mean"] == 40
    assert np.isnan(f["qa_shp_neg_entropy"]) and np.isnan(f["qa_shp_neg_ce_mean"])


def test_survival_bands_and_gap():
    # precursor 400: peaks 85 (0.2), 127 (0.3), 289 (1.0), precursor (0.5); total 2.0
    f = molecule([row("m", [85.0, 127.0, 289.0, 400.001], [0.2, 0.3, 1.0, 0.5], pmz=400.0)])
    assert f["qa_shp_pos_survival"] == pytest.approx(0.25)
    assert f["qa_shp_pos_band_lo"] == pytest.approx(0.25) and f["qa_shp_pos_band_mid"] == 0
    assert f["qa_shp_pos_band_hi"] == pytest.approx(0.5)
    assert f["qa_shp_pos_bp_mz_frac"] == pytest.approx(289.0 / 400.0)
    assert f["qa_shp_pos_max_gap_frac"] == pytest.approx(162.0 / 400.0)
    assert f["qa_shp_pos_min_mz"] == pytest.approx(85.0)
    total = sum(f[f"qa_shp_pos_{k}"] for k in ("band_lo", "band_mid", "band_hi", "survival"))
    assert total == pytest.approx(1.0)
    entropy = -sum(p * math.log(p) for p in (0.1, 0.15, 0.5, 0.25))
    assert f["qa_shp_pos_entropy"] == pytest.approx(entropy)
    assert f["qa_shp_pos_entropy_norm"] == pytest.approx(entropy / math.log(4))


def test_precursor_window_is_two_fragment_windows():
    pw = 2 * DEFAULT_TOL.fragment_window(400.0)
    inside = molecule([row("m", [100.0, 400.0 + 0.9 * pw], [1.0, 1.0], pmz=400.0)])
    outside = molecule([row("m", [100.0, 400.0 + 1.1 * pw], [1.0, 1.0], pmz=400.0)])
    below = molecule([row("m", [100.0, 400.0 - 1.1 * pw], [1.0, 1.0], pmz=400.0)])
    assert inside["qa_shp_pos_survival"] == pytest.approx(0.5)
    assert outside["qa_shp_pos_survival"] == 0 and outside["qa_shp_pos_n_peaks_f01"] == 1
    assert below["qa_shp_pos_survival"] == 0 and below["qa_shp_pos_n_peaks_f01"] == 2


def test_floors_and_grass():
    mz = np.r_[100.0, 150.0, np.linspace(160, 250, 200)]
    it = np.r_[1.0, 0.03, np.full(200, 0.001)]
    f = molecule([row("m", mz, it, pmz=400.0)])
    assert f["qa_shp_pos_n_peaks_f01"] == 2 and f["qa_shp_pos_n_peaks_f05"] == 1
    assert f["qa_shp_pos_grass_share"] == pytest.approx(0.2 / 1.23)
    assert f["qa_sig_n_peaks_raw_max"] == 202 and f["qa_sig_dyn_range_max"] == pytest.approx(3.0)


def test_composite_prefers_merged_and_otherwise_sums_raw_counts():
    a = row("m", [100.0, 200.0], [1.0, 0.5], ce=(20.0,), bpi=1000.0, pmz=400.0)      # raw 1000, 500
    b = row("m", [100.0006, 300.0], [0.5, 1.0], ce=(60.0,), bpi=4000.0, pmz=400.0)   # raw 2000, 4000
    f = molecule([a, b])
    # sum: 100.0004 -> 3000, 200 -> 500, 300 -> 4000
    assert f["qa_shp_pos_n_peaks_f01"] == 3 and f["qa_shp_pos_ce_mean"] == 40
    assert f["qa_shp_pos_top1_share"] == pytest.approx(4000 / 7500)
    assert f["qa_shp_pos_wmz_frac"] == pytest.approx((100.0004 * 3000 + 200 * 500 + 300 * 4000) / 7500 / 400)
    assert f["qa_shp_pos_min_mz"] == pytest.approx(100.0004)
    merged = row("m", [50.0], [1.0], ce=(20.0, 60.0), bpi=5000.0, pmz=400.0)
    g = molecule([a, b, merged])
    assert g["qa_shp_pos_n_peaks_f01"] == 1 and g["qa_shp_pos_min_mz"] == pytest.approx(50.0)


def test_sum_spectra_falls_back_to_equal_weights_without_base_peaks():
    a = row("m", [100.0, 200.0], [1.0, 0.5], ce=(20.0,), bpi=None, pmz=400.0)
    b = row("m", [100.0, 300.0], [0.5, 1.0], ce=(60.0,), bpi=4000.0, pmz=400.0)
    f = molecule([a, b])
    assert f["qa_shp_pos_top1_share"] == pytest.approx(1.5 / 3.0)


def test_primary_ion_priority():
    rows = [row("m", [100.0], [1.0], adduct="[M+Na]+"), row("m", [100.0], [1.0], adduct="[M+Na]+", ce=(20.0,)),
            row("m", [90.0, 120.0], [1.0, 1.0], adduct="[M+NH4]+")]
    f = one(rows)
    assert f.qa_shp_pos_n_peaks_f01 == 2 and f.qa_shp_pos_min_mz == pytest.approx(90.0)   # NH4 before Na


# ----------------------------------------------------------------------------- breakdown
def test_ce50_helper():
    ce50, lo = C._ce50([20.0], [0.30])
    assert ce50 == pytest.approx(20 * 0.5 / 0.7) and lo == 0
    ce50, lo = C._ce50([20.0, 40.0], [0.8, 0.1])
    assert ce50 == pytest.approx(20 + 0.3 / 0.7 * 20) and lo == 20
    ce50, lo = C._ce50([20.0, 40.0], [0.9, 0.6])
    assert np.isnan(ce50) and lo == 40
    ce50, lo = C._ce50([0.0, 20.0], [0.4, 0.1])
    assert ce50 == 0 and lo == 0
    assert all(np.isnan(v) for v in C._ce50([20.0], [float("nan")]))


def test_slope_helper():
    assert C._slope_per10([20, 40, 60], [0.70, 0.45, 0.30]) == pytest.approx(-0.10)
    assert np.isnan(C._slope_per10([20], [0.5])) and np.isnan(C._slope_per10([20, 20], [0.5, 0.6]))
    assert C._slope_per10([20, 40, 60], [1.0, float("nan"), 3.0]) == pytest.approx(0.5)


def breakdown_rows():
    p = 400.0
    return [row("m", [300.0, p], [1.0, 0.3 / 0.7], ce=(20.0,), pmz=p, bpi=1e6),          # SY 0.30
            row("m", [100.0, 300.0], [1.0, 1.0], ce=(40.0,), pmz=p, bpi=1e5),
            row("m", [60.0, 100.0, 300.0], [0.5, 1.0, 0.5], ce=(60.0,), pmz=p, bpi=1e4)]


def test_breakdown_series():
    f = molecule(breakdown_rows())
    assert f["qa_brk_n_energies"] == 3
    assert f["qa_brk_sy_low"] == pytest.approx(0.30)
    assert f["qa_brk_ce50_ev"] == pytest.approx(20 * 0.5 / 0.7) and f["qa_brk_ce50_lo_ev"] == 0
    assert f["qa_brk_ce50_per_100mz"] == pytest.approx(20 * 0.5 / 0.7 / 4.0)
    assert f["qa_brk_wmz_mid"] == pytest.approx(0.5) and f["qa_brk_entropy_mid"] == pytest.approx(math.log(2))
    wmz = [0.7 * 0.75 + 0.3, 0.5, (30 + 100 + 150) / 2.0 / 400]
    ent = [-(0.7 * math.log(0.7) + 0.3 * math.log(0.3)), math.log(2), 1.5 * math.log(2)]
    assert f["qa_brk_wmz_low"] == pytest.approx(wmz[0]) and f["qa_brk_entropy_low"] == pytest.approx(ent[0])
    # slopes use the fixed pair 40 -> 60 eV, per 10 eV
    assert f["qa_brk_wmz_slope"] == pytest.approx((wmz[2] - wmz[1]) / 2)
    assert f["qa_brk_entropy_slope"] == pytest.approx((ent[2] - ent[1]) / 2)
    assert f["qa_brk_tic_slope"] == pytest.approx((math.log10(2e4) - math.log10(2e5)) / 2)
    assert f["qa_brk_npeaks_slope"] == pytest.approx(math.log(3 / 2) / 4)       # dropped; least squares over all
    assert f["qa_brk_bp_persist"] == pytest.approx(2 / 3)       # base peaks 300, 100 (first of the tie), 100
    # 20 vs 40 eV: shared peak 300 -> sqrt(0.7)*sqrt(0.5); 40 vs 60: 100 and 300 shared
    c1 = math.sqrt(1.0 * 1.0) / math.sqrt((1 + 0.3 / 0.7) * 2.0)
    c2 = (1.0 + math.sqrt(0.5)) / math.sqrt(2.0 * 2.0)
    assert f["qa_brk_cos_adjacent"] == pytest.approx((c1 + c2) / 2)
    assert f["qa_brk_cos_mid_high"] == pytest.approx(c2)
    assert f["qa_shp_pos_survival_low"] == pytest.approx(0.30)


def test_slopes_need_a_mid_and_a_high_energy():
    low_mid = molecule(breakdown_rows()[:2])
    assert np.isnan(low_mid["qa_brk_wmz_slope"]) and np.isnan(low_mid["qa_brk_cos_mid_high"])
    assert np.isfinite(low_mid["qa_brk_wmz_low"]) and np.isfinite(low_mid["qa_brk_wmz_mid"])
    mid_high = molecule(breakdown_rows()[1:])
    assert np.isfinite(mid_high["qa_brk_wmz_slope"]) and np.isnan(mid_high["qa_brk_wmz_low"])
    assert np.isnan(mid_high["qa_shp_pos_survival_low"])
    assert C._pick(np.array([20.0, 35.0, 40.0, 60.0, 80.0]), C.MID_EV) == 2
    assert C._pick(np.array([20.0, 35.0, 40.0, 60.0, 80.0]), C.HIGH_EV) == 3
    assert C._pick(np.array([25.0, 80.0]), C.MID_EV) is None and C._pick(np.array([25.0, 80.0]), C.LOW_EV) == 0


def test_survival_low_routes():
    p = 400.0
    single = row("m", [300.0, p], [1.0, 0.3 / 0.7], ce=(20.0,), pmz=p)                 # SY 0.30
    merged3 = row("m", [300.0, p], [1.0, 0.25], ce=(20.0, 40.0, 60.0), pmz=p)          # SY 0.20
    merged2 = row("m", [300.0, p], [1.0, 0.25], ce=(20.0, 50.0), pmz=p, bpi=10.0)      # SY 0.20
    high = row("m", [300.0, p], [1.0, 0.25], ce=(40.0, 60.0), pmz=p)
    zero = row("m", [300.0, p], [1.0, 0.25], ce=(0.0, 20.0, 40.0), pmz=p)
    assert molecule([single, merged3])["qa_shp_pos_survival_low"] == pytest.approx(0.30)       # route 1 wins
    k3 = 1 + 10 ** -0.18 + 10 ** -0.36
    assert molecule([merged3])["qa_shp_pos_survival_low"] == pytest.approx(0.2 * k3)
    assert molecule([merged3, merged2])["qa_shp_pos_survival_low"] == pytest.approx(0.2 * (1 + 10 ** -0.27))
    assert np.isnan(molecule([high])["qa_shp_pos_survival_low"])
    assert np.isnan(molecule([zero])["qa_shp_pos_survival_low"])
    full = row("m", [p], [1.0], ce=(20.0, 50.0), pmz=p)
    assert molecule([full])["qa_shp_pos_survival_low"] == 1.0                                  # clipped
    neg = row("m", [100.0, 299.0], [1.0, 1.0], adduct="[M-H]-", ce=(20.0,), pmz=299.0)
    f = molecule([single, neg])
    assert f["qa_shp_neg_survival_low"] == pytest.approx(0.5) and f["qa_shp_pos_survival_low"] == pytest.approx(0.30)


def test_protonated_share():
    rows = [row("m", [100.0], [1.0], bpi=6e4), row("m", [100.0], [1.0], adduct="[M+Na]+", bpi=3e5),
            row("m", [100.0], [1.0], adduct="[M+NH4]+", bpi=4e4), row("m", [100.0], [1.0], adduct="[M-H]-", bpi=9e9)]
    assert molecule(rows)["qa_sig_protonated_share"] == pytest.approx(0.15)
    assert molecule(rows[:1])["qa_sig_protonated_share"] == 1.0
    assert molecule(rows[1:])["qa_sig_protonated_share"] == 0.0
    assert np.isnan(molecule(rows[3:])["qa_sig_protonated_share"])


def test_one_energy_only_has_defined_behaviour():
    f = one(breakdown_rows()[:1])
    assert f.qa_brk_n_energies == 1 and f.qa_brk_sy_low == pytest.approx(0.30)
    assert np.isfinite(f.qa_brk_ce50_ev)
    for name in ("qa_brk_wmz_slope", "qa_brk_entropy_slope", "qa_brk_npeaks_slope", "qa_brk_tic_slope",
                 "qa_brk_bp_persist", "qa_brk_cos_adjacent", "qa_brk_cos_mid_high", "qa_brk_wmz_mid",
                 "qa_brk_entropy_mid", "qa_agr_corrob_frac",
                 "qa_agr_min_sibling_sim", "qa_agr_xadduct_modcos"):
        assert np.isnan(f[name]), name


def test_reference_series_is_longest_then_priority():
    rows = [row("m", [100.0], [1.0], ce=(40.0,)),
            row("m", [100.0], [1.0], adduct="[M-H]-", ce=(20.0,)),
            row("m", [100.0], [1.0], adduct="[M-H]-", ce=(40.0,))]
    assert one(rows).qa_brk_ref_pos == 0
    rows.append(row("m", [100.0], [1.0], ce=(60.0,)))
    assert one(rows).qa_brk_ref_pos == 1                      # tie at two energies: [M+H]+ first
    na = [row("m", [100.0], [1.0], adduct="[M+Na]+", ce=(40.0,))]
    assert one(na).qa_brk_ref_protic == 0


def test_replicates_at_one_energy_use_the_stronger_spectrum():
    weak = row("m", [100.0, 400.0], [1.0, 1.0], ce=(20.0,), pmz=400.0, bpi=1e3)       # SY 0.5
    strong = row("m", [100.0, 400.0], [1.0, 0.25], ce=(20.0,), pmz=400.0, bpi=1e6)    # SY 0.2
    for rows in ([weak, strong], [strong, weak]):
        f = molecule(rows)
        assert f["qa_brk_n_energies"] == 1 and f["qa_brk_sy_low"] == pytest.approx(0.2)


# ----------------------------------------------------------------------------- agreement
def test_match_cosine():
    mz = np.array([100.0, 200.0, 300.0])
    it = np.array([1.0, 0.5, 0.2])
    assert C.match_cosine(mz, it, mz, it) == pytest.approx(1.0)
    assert C.match_cosine(mz, it, mz + 50.0, it) == 0
    assert C.match_cosine(mz, it, mz - 21.98, it, shift=21.98) == pytest.approx(1.0)
    assert C.match_cosine(mz, it, mz + 0.0005, it) == pytest.approx(1.0)
    assert np.isnan(C.match_cosine(mz, it, np.zeros(0), np.zeros(0)))
    # one-to-one: two a-peaks cannot both claim the single b-peak
    c = C.match_cosine(np.array([100.0, 100.001]), np.array([1.0, 1.0]), np.array([100.0005]), np.array([1.0]))
    assert c == pytest.approx(1 / math.sqrt(2))


def test_cross_adduct_agreement_direct_and_shifted():
    ph, pn = chem.ion_mz(M, "[M+H]+"), chem.ion_mz(M, "[M+Na]+")
    h = row("m", [100.0, 150.0, 200.0], [1.0, 0.5, 0.5])
    na = row("m", [100.0, 150.0 + pn - ph, 200.0 + pn - ph], [1.0, 0.5, 0.5], adduct="[M+Na]+")
    assert one([h, na]).qa_agr_xadduct_modcos == pytest.approx(1.0, abs=1e-6)
    other = row("m", [111.0, 133.0], [1.0, 0.5], adduct="[M+Na]+")
    assert one([h, other]).qa_agr_xadduct_modcos == 0
    assert one([h, other]).qa_agr_min_sibling_sim == 0


def test_corroborated_fraction_and_merged_reconstruction():
    a = row("m", [100.0, 200.0], [1.0, 0.5], ce=(20.0,), bpi=1000.0, pmz=400.0)
    b = row("m", [100.0, 300.0], [1.0, 0.5], ce=(40.0,), bpi=1000.0, pmz=400.0)
    f = one([a, b])
    assert f.qa_agr_corrob_frac == pytest.approx(2000 / 3000)        # composite 100: 2000, 200: 500, 300: 500
    merged = row("m", [100.0, 200.0, 300.0], [1.0, 0.25, 0.25], ce=(20.0, 40.0), bpi=2000.0, pmz=400.0)
    g = one([a, b, merged])
    assert g.qa_agr_merged_recon_cos == pytest.approx(1.0, abs=1e-6)
    assert g.qa_cmp_n_independent == 2


def test_cross_polarity_neutral_loss_cosine():
    ph, pn = chem.ion_mz(M, "[M+H]+"), chem.ion_mz(M, "[M-H]-")
    pos = row("m", [ph - 162.0528, ph - 18.0106], [0.5, 1.0])
    neg = row("m", [pn - 162.0528, pn - 18.0106], [0.5, 1.0], adduct="[M-H]-")
    assert one([pos, neg]).qa_agr_xpol_nl_cos == pytest.approx(1.0, abs=1e-6)
    neg2 = row("m", [pn - 100.0, pn - 44.0], [0.5, 1.0], adduct="[M-H]-")
    assert one([pos, neg2]).qa_agr_xpol_nl_cos == 0
    assert np.isnan(one([pos]).qa_agr_xpol_nl_cos)


# ----------------------------------------------------------------------------- invariants and robustness
def test_peak_order_and_row_order_do_not_matter():
    rng = np.random.default_rng(0)
    rows = composition_rows() + breakdown_rows()[1:2]
    base = compute(frame(rows), include_dropped=True)
    shuffled = []
    for r in rows:
        perm = rng.permutation(len(r["ms2_mzs"]))
        shuffled.append({**r, "ms2_mzs": r["ms2_mzs"][perm],
                         "ms2_normalized_intensities": r["ms2_normalized_intensities"][perm]})
    shuffled = [shuffled[k] for k in rng.permutation(len(shuffled))]
    again = compute(frame(shuffled), include_dropped=True)
    np.testing.assert_allclose(base.to_numpy(), again.to_numpy(), rtol=1e-5, atol=1e-6, equal_nan=True)


def test_molecules_are_independent():
    rows = composition_rows() + [dict(r, molecule_id="z") for r in breakdown_rows()]
    both = compute(frame(rows))
    alone = compute(frame([r for r in rows if r["molecule_id"] == "z"]))
    pd.testing.assert_frame_equal(both.loc[["z"]], alone)


@pytest.mark.parametrize("bad", [
    dict(ms2_mzs=np.zeros(0), ms2_normalized_intensities=np.zeros(0)),
    dict(ms2_mzs=None, ms2_normalized_intensities=None),
    dict(ms2_mzs=np.array([100.0, 200.0]), ms2_normalized_intensities=np.array([1.0])),
    dict(ms2_mzs=np.array([np.nan, 100.0]), ms2_normalized_intensities=np.array([1.0, 0.0])),
    dict(collision_energy_ev=None),
    dict(collision_energy_ev=np.array([np.nan])),
    dict(collision_energy_ev=np.zeros(0)),
    dict(adduct="[M+Unobtainium]+"),
    dict(adduct="garbage"),
    dict(adduct=None),
    dict(adduct="[2M+H]+"),
    dict(ionization_mode=None),
    dict(precursor_mz=float("nan")),
    dict(precursor_mz=None),
    dict(base_peak_intensity=None),
    dict(base_peak_intensity=0.0),
])
def test_no_exception_on_bad_input(bad):
    good = row("m", [100.0, 200.0, 301.141], [1.0, 0.5, 0.2], ce=(20.0,))
    for rows in ([dict(good, **bad)], [good, dict(good, **bad)], [dict(good, **bad), dict(good, **bad)]):
        out = compute(frame(rows), include_dropped=True)
        assert out.shape == (1, len(C.ALL_NAMES))
        assert not np.isinf(out.to_numpy()).any()
        assert out.qa_cmp_n_spectra.iloc[0] == len(rows)


def test_empty_only_molecule_is_all_missing_except_counts():
    f = one([row("m", [], [])])
    assert f.qa_cmp_n_spectra == 1 and f.qa_sig_n_peaks_raw_max == 0
    assert np.isnan(f.qa_shp_pos_entropy) and np.isnan(f.qa_sig_log_tic_max) and f.qa_brk_n_energies == 0
    assert np.isfinite(f.qa_prec_neutral_mass)


def test_unknown_adduct_is_counted_but_gives_no_mass():
    f = one([row("m", [100.0, 200.0], [1.0, 0.5], adduct="[M+Unobtainium]+", pmz=301.0)])
    assert f.qa_cmp_n_adducts == 1 and f.qa_cmp_n_pos == 1 and np.isnan(f.qa_prec_neutral_mass)
    assert np.isnan(f.qa_prec_parity_odd) and f.qa_shp_pos_n_peaks_f01 == 2


def test_ranges_on_random_spectra():
    rng = np.random.default_rng(1)
    energies = [(20.0,), (40.0,), (60.0,), (20.0, 40.0, 60.0), (20.0, 50.0)]
    rows = []
    for k in range(40):
        for adduct in rng.choice(list(chem.TEST_ADDUCTS), size=rng.integers(1, 4), replace=False):
            for e in rng.choice(len(energies), size=rng.integers(1, 4), replace=False):
                n = int(rng.integers(1, 60))
                mass = 200.0 + 20 * k
                pmz = chem.ion_mz(mass, adduct)
                mz = np.r_[rng.uniform(30, pmz - 1, n), pmz]
                it = rng.uniform(0, 1, n + 1) ** 3
                rows.append(row(f"m{k}", mz, it / it.max(), adduct=adduct, ce=energies[e], mass=mass,
                                bpi=float(rng.uniform(1e3, 1e7))))
    out = compute(frame(rows), include_dropped=True)
    assert not np.isinf(out.to_numpy()).any()
    unit = [c for c in out.columns if any(t in c for t in (
        "_share", "_frac", "band_", "survival", "entropy_norm", "sy_low", "bp_persist", "cos", "sim", "corrob"))]
    assert len(unit) > 25
    vals = out[unit].to_numpy()
    assert np.nanmin(vals) >= 0 and np.nanmax(vals) <= 1 + 1e-6
    assert (out.qa_cmp_n_independent <= out.qa_cmp_n_spectra).all()
    assert (out.qa_brk_ce50_lo_ev.dropna() >= 0).all()
    ok = out.qa_brk_ce50_ev.notna()
    assert ok.any() and (out.qa_brk_ce50_ev[ok] >= out.qa_brk_ce50_lo_ev[ok]).all()


# ----------------------------------------------------------------------------- layout
def test_every_test_adduct_has_one_flag_or_count():
    for adduct in chem.TEST_ADDUCTS:
        f = molecule([row("m", [100.0], [1.0], adduct=adduct)])
        flags = {name: f[name] for name, a in C.HAS_FLAGS if a == adduct}
        if adduct in C.DEHYDRATED:
            assert f["qa_cmp_n_dehydrated"] == 1 and not flags
        else:
            assert list(flags.values()) == [1.0], adduct
        others = [f[name] for name, a in C.HAS_FLAGS if a != adduct]
        assert sum(others) == 0
    assert molecule([row("m", [100.0], [1.0], adduct="[M+K]+")])["qa_cmp_has_mk"] == 1
    assert molecule([row("m", [100.0], [1.0], adduct="[M+Cl]-")])["qa_cmp_has_mcl"] == 1


def test_negative_block_mirrors_positive_block():
    peaks = ([85.0, 127.0, 289.0, 400.001], [0.2, 0.3, 1.0, 0.5])
    pos = molecule([row("m", *peaks, pmz=400.0, ce=(20.0,))])
    neg = molecule([row("m", *peaks, pmz=400.0, ce=(20.0,), adduct="[M-H]-")])
    keys = [k[len("qa_shp_pos_"):] for k in pos if k.startswith("qa_shp_pos_")]
    assert len(keys) >= 12
    for k in keys:
        assert neg[f"qa_shp_neg_{k}"] == pytest.approx(pos[f"qa_shp_pos_{k}"], nan_ok=True), k
        assert np.isnan(neg[f"qa_shp_pos_{k}"]) and np.isnan(pos[f"qa_shp_neg_{k}"])


def test_min_sibling_similarity_is_the_least_corroborated_spectrum():
    a = row("m", [100.0, 200.0], [1.0, 1.0], ce=(20.0,))
    b = row("m", [100.0, 200.0], [1.0, 1.0], ce=(40.0,))
    c = row("m", [100.0, 250.0], [1.0, 1.0], ce=(60.0,))          # shares one of two equal peaks: cosine 0.5
    assert molecule([a, b])["qa_agr_min_sibling_sim"] == pytest.approx(1.0)
    assert molecule([a, b, c])["qa_agr_min_sibling_sim"] == pytest.approx(0.5)
    neg = row("m", [100.0, 200.0], [1.0, 1.0], adduct="[M-H]-")   # other polarity is not a sibling
    assert np.isnan(molecule([a, neg])["qa_agr_min_sibling_sim"])


def test_ledger_and_compute_agree():
    from features.f1_qa.specs import SPECS
    live = [s for s in SPECS if s.status != "dropped"]
    assert [s.name for s in live] == FEATURE_NAMES
    ranker = [s.name for s in SPECS if s.status not in ("interface", "dropped")]
    assert ranker == C.RANKER_FEATURES and set(ranker) <= set(FEATURE_NAMES)
    assert 70 <= len(ranker) <= 80
    assert {s.status for s in live} <= {"verified_local", "interface"}
    assert all(s.notes.strip() for s in SPECS if s.status == "interface")
    assert not [p for s in SPECS for p in s.problems()]
    assert all(s.notes.strip() for s in SPECS if s.status == "dropped")
    assert all(not s.needs_library and s.leakage == "none" and not s.needs_rdkit for s in SPECS)
    allowed = {"molecule_id", "ms2_mzs", "ms2_normalized_intensities", "base_peak_intensity", "adduct",
               "ionization_mode", "precursor_mz", "collision_energy_ev"}
    assert all(set(s.inputs) <= allowed for s in SPECS)


# ----------------------------------------------------------------------------- calibration helper
def test_polarity_gap_is_label_free_and_recovers_an_offset():
    rows = []
    for k in range(5):
        mass = 250.0 + 40 * k
        rows.append(row(f"m{k}", [100.0], [1.0], pmz=chem.ion_mz(mass, "[M+H]+") + 0.00055))
        rows.append(row(f"m{k}", [100.0], [1.0], adduct="[M-H]-", mass=mass))
    gap = calibrate.polarity_gap(frame(rows))
    assert gap["n"] == 5 and gap["gap_mda"] == pytest.approx(0.55, abs=1e-3)
    assert calibrate.polarity_gap(frame(rows[::2]))["n"] == 0


# ----------------------------------------------------------------------------- local data (skipped when absent)
def _local(loader):
    from features.common import sample
    try:
        return getattr(sample, loader)()
    except (FileNotFoundError, OSError):
        pytest.skip("local competition data not present")


@pytest.mark.parametrize("loader", ["load_queries", "load_test_placeholder"])
def test_runs_on_local_frames(loader):
    df = _local(loader)
    out = compute(df)
    assert list(out.columns) == FEATURE_NAMES and len(out) == df.molecule_id.nunique()
    assert not np.isinf(out.to_numpy()).any()
    assert (out.qa_cmp_n_spectra.to_numpy() == df.groupby("molecule_id", sort=False).size().to_numpy()).all()
