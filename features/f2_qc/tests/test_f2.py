"""F2 tests on synthetic spectra with known answers, plus the shared invariants.

    python -m pytest features/f2_qc/tests -q
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from features.common import chem, vocab
from features.common.chem import MassTol
from features.f2_qc import compute as C
from features.f2_qc import formula as sf
from features.f2_qc import peaks
from features.f2_qc.specs import SPECS

M = chem.formula_mass
HEX, DHEX, PENT = M("C6H10O5"), M("C6H10O4"), M("C5H8O4")
H2O, NH3, CO = M("H2O"), M("H3N"), M("CO")
COLUMNS = ["molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities", "base_peak_intensity",
           "adduct", "ionization_mode", "instrument_type", "precursor_mz", "collision_energy_orig",
           "collision_energy_ev", "collision_energy_orig_units"]


def spec(mid, peaklist, precursor, adduct="[M+H]+", ce=(40.0,), bpi=1e6, sid=None):
    mz = [p[0] for p in peaklist]
    it = [p[1] for p in peaklist]
    mode = "negative" if adduct.endswith("-") else "positive"
    return dict(molecule_id=mid, spectrum_id=sid or f"{mid}_{len(peaklist)}_{precursor}_{adduct}_{ce}",
                ms2_mzs=np.array(mz, dtype=float), ms2_normalized_intensities=np.array(it, dtype=float),
                base_peak_intensity=bpi, adduct=adduct, ionization_mode=mode, instrument_type="timsTOF",
                precursor_mz=precursor, collision_energy_orig=None if ce is None else str(list(ce)),
                collision_energy_ev=None if ce is None else np.array(ce, dtype=float),
                collision_energy_orig_units="eV")


def frame(*rows):
    return pd.DataFrame(list(rows), columns=COLUMNS)


def one(*rows, tol=chem.DEFAULT_TOL):
    """Features of the single molecule made of these spectra, as a dict of every specified column."""
    table = C.compute_all(frame(*rows), tol)
    assert len(table) == 1
    return table.iloc[0]


P = 465.1028  # [M+H]+ of a flavonol hexoside, C21H20O12


# ------------------------------------------------------------------------------------------------
# Neutral losses
# ------------------------------------------------------------------------------------------------
def test_hexose_loss_fires_hexose_not_deoxyhexose():
    f = one(spec("m", [(P - HEX, 1.0), (P, 0.5)], P))
    assert f.qc_nl_hexose == pytest.approx(1.0)
    assert f.qc_nl_deoxyhexose == 0.0
    assert f.qc_nl_pentose == 0.0
    assert f.qc_nl_caffeoyl == 0.0          # 162.0317, 21 mDa from the hexose loss
    assert f.qc_chain_sugar_mass == pytest.approx(HEX, abs=1e-3)
    assert f.qc_chain_sugar_n == 1.0
    assert f.qc_ev_glycoside == pytest.approx(1.0)


def test_caffeoyl_loss_is_not_read_as_hexose():
    f = one(spec("m", [(P - M("C9H6O3"), 1.0), (P, 0.5)], P))
    assert f.qc_nl_caffeoyl == pytest.approx(1.0)
    assert f.qc_nl_hexose == 0.0


def test_strength_is_sqrt_of_relative_intensity():
    f = one(spec("m", [(P - H2O, 0.09), (200.0, 1.0)], P))
    assert f.qc_nl_h2o == pytest.approx(0.3, abs=1e-6)


def test_strength_pools_with_max_over_spectra():
    f = one(spec("m", [(P - H2O, 0.04), (200.0, 1.0)], P, ce=(20.0,)),
            spec("m", [(P - H2O, 0.25), (200.0, 1.0)], P, ce=(40.0,)),
            spec("m", [(200.0, 1.0)], P, ce=(60.0,)))
    assert f.qc_nl_h2o == pytest.approx(0.5)


def test_loss_nan_when_product_cannot_exist_and_zero_when_absent():
    f = one(spec("m", [(100.0, 1.0)], 150.0))
    assert math.isnan(f.qc_nl_hexose)        # product would be below zero
    assert math.isnan(f.qc_nl_dihexose)
    assert f.qc_nl_h2o == 0.0                # looked, absent


def test_tolerance_comes_from_masstol():
    row = spec("m", [(P - H2O + 0.005, 1.0)], P)
    assert one(row).qc_nl_h2o == 0.0
    assert one(row, tol=MassTol(fragment_abs=0.006)).qc_nl_h2o == pytest.approx(1.0)


def test_relative_and_absolute_floors():
    weak = spec("m", [(P - H2O, 0.005), (200.0, 1.0)], P)             # under 1% of base peak
    assert one(weak).qc_nl_h2o == 0.0
    few = spec("m", [(P - H2O, 0.05), (200.0, 1.0)], P, bpi=2000.0)   # 100 raw counts
    assert one(few).qc_nl_h2o == 0.0
    unknown = spec("m", [(P - H2O, 0.05), (200.0, 1.0)], P, bpi=float("nan"))
    assert one(unknown).qc_nl_h2o == pytest.approx(math.sqrt(0.05), abs=1e-6)


def test_ammonium_adduct_anchors():
    mh = 465.1028
    prec = mh + NH3
    f = one(spec("m", [(mh, 0.81), (mh - HEX, 1.0)], prec, adduct="[M+NH4]+"))
    assert f.qc_nl_nh3 == 0.0                               # the adduct's own ammonia is not a loss
    assert f.qc_add_deadduct == pytest.approx(0.9)
    assert f.qc_nl_hexose == pytest.approx(1.0)             # read from the [M+H]+ anchor
    g = one(spec("m", [(mh, 1.0), (mh - NH3, 0.36)], prec, adduct="[M+NH4]+"))
    assert g.qc_nl_nh3 == pytest.approx(0.6)                # a second ammonia, from [M+H]+


def test_formate_adduct_anchor():
    mh = 447.0933                                            # [M-H]-
    prec = mh + M("CH2O2")
    f = one(spec("m", [(mh, 1.0), (mh - DHEX, 0.49)], prec, adduct="[M+CH2O2-H]-"))
    assert f.qc_nl_ch2o2 == 0.0
    assert f.qc_nl_deoxyhexose == pytest.approx(0.7)
    assert f.qc_add_deadduct == pytest.approx(1.0)


def test_c13_satellite_is_not_a_peak_of_its_own():
    mz = np.array([300.0, 300.0 + peaks.C13, 350.0])
    it = np.array([1.0, 0.2, 0.5])
    sat = peaks.c13_satellites(mz, it, chem.DEFAULT_TOL)
    assert sat.tolist() == [False, True, False]
    # a peak one 13C spacing above a much weaker one is real
    assert peaks.c13_satellites(mz, np.array([0.1, 1.0, 0.5]), chem.DEFAULT_TOL).tolist() == [False, False, False]


def test_c_glycoside_needs_both_cross_ring_losses():
    p = 433.1129
    both = one(spec("m", [(p - M("C4H8O4"), 0.25), (p - M("C3H6O3"), 0.09), (p, 1.0)], p))
    assert both.qc_ev_c_glycoside == pytest.approx(0.3)
    single = one(spec("m", [(p - M("C4H8O4"), 0.25), (p, 1.0)], p))
    assert single.qc_ev_c_glycoside == 0.0


# ------------------------------------------------------------------------------------------------
# Diagnostic ions
# ------------------------------------------------------------------------------------------------
def test_bromide_ion_polarity_and_nan():
    br = chem.MONO["Br"] + chem.ELECTRON
    neg = one(spec("m", [(br, 0.64), (150.0, 1.0)], 300.0, adduct="[M-H]-"))
    assert neg.qc_ion_bromide == pytest.approx(0.8)
    assert neg.qc_ion_iodide == 0.0
    assert math.isnan(neg.qc_ion_hex_oxonium)                # positive-mode ion, no positive spectrum
    pos = one(spec("m", [(150.0, 1.0)], 300.0))
    assert math.isnan(pos.qc_ion_bromide)


def test_ion_must_sit_below_the_precursor():
    hexox = M("C6H11O5") - chem.ELECTRON                      # 163.0601
    f = one(spec("m", [(hexox, 1.0)], hexox))                 # the ion is the precursor itself
    assert math.isnan(f.qc_ion_hex_oxonium)
    g = one(spec("m", [(hexox, 0.49), (300.0, 1.0)], 400.0))
    assert g.qc_ion_hex_oxonium == pytest.approx(0.7)
    assert g.qc_ion_caffeoyl_acylium == 0.0                   # 163.0390, 21 mDa away


def test_every_vocabulary_id_has_a_column():
    names = set(C.FEATURE_NAMES)
    assert all(f"qc_nl_{i}" in names for i in vocab.NEUTRAL_LOSSES)
    assert all(f"qc_ion_{i}" in names for i in vocab.DIAGNOSTIC_IONS)
    assert {"qc_iso_m1_ratio", "qc_iso_m2_ratio"} <= names
    assert M(vocab.NEUTRAL_LOSSES["hexose"]) == pytest.approx(162.0528, abs=1e-4)
    assert C.ION_MZ[C.ION_IDS.index("hso4")] == pytest.approx(96.9601, abs=1e-4)
    assert C.ION_MZ[C.ION_IDS.index("phosphocholine")] == pytest.approx(184.0733, abs=1e-4)


# ------------------------------------------------------------------------------------------------
# Isotopes
# ------------------------------------------------------------------------------------------------
def test_precursor_isotope_ratios():
    p = 285.0790
    f = one(spec("m", [(p, 1.0), (p + peaks.C13, 0.17), (p + peaks.CL37, 0.30), (150.0, 0.5)], p))
    assert f.qc_iso_m1_ratio == pytest.approx(0.17, abs=1e-6)
    assert f.qc_iso_m2_ratio == pytest.approx(0.30, abs=1e-6)
    assert f.qc_ev_halogen == pytest.approx(1.0)


def test_isotope_ratios_nan_without_precursor_peak_and_zero_without_satellites():
    p = 285.0790
    assert math.isnan(one(spec("m", [(150.0, 1.0)], p)).qc_iso_m1_ratio)
    f = one(spec("m", [(p, 1.0), (150.0, 0.5)], p))
    assert f.qc_iso_m1_ratio == 0.0 and f.qc_iso_m2_ratio == 0.0
    weak = one(spec("m", [(p, 0.01), (p + peaks.C13, 0.002), (150.0, 1.0)], p))     # precursor under 2%
    assert math.isnan(weak.qc_iso_m1_ratio)


def test_isotope_ratio_pools_with_max_over_spectra():
    p = 285.0790
    rows = [spec("m", [(p, 1.0), (p + peaks.C13, r)], p, ce=(e,)) for r, e in ((0.10, 20.0), (0.16, 40.0), (0.20, 60.0))]
    assert one(*rows).qc_iso_m1_ratio == pytest.approx(0.20, abs=1e-6)


def test_heavy_isotope_ratio_only_where_it_can_be_transmitted():
    p = 285.0790
    pk = [(p, 1.0), (p + peaks.C13, 0.17), (p + peaks.CL37, 0.30), (150.0, 0.5)]
    neg = one(spec("m", pk, p, adduct="[M-H]-"))
    assert math.isnan(neg.qc_iso_m2_ratio) and neg.qc_iso_m1_ratio == pytest.approx(0.17, abs=1e-6)
    assert math.isnan(one(spec("m", pk, p, adduct="[M+K]+")).qc_iso_m2_ratio)       # 41K sits in the window
    both = one(spec("m", pk, p, adduct="[M-H]-"), spec("m", [(p + 2.0146, 1.0), (150.0, 0.5)], p + 2.0146))
    assert both.qc_iso_m2_ratio == 0.0                                               # positive spectrum, no partner


def test_fragment_doublet_share():
    p = 320.0
    f = one(spec("m", [(139.0058, 1.0), (139.0058 + peaks.CL37, 0.25), (111.0440, 0.5), (p, 0.3)], p))
    assert f.qc_iso_frag_m2 == pytest.approx(1.0 / 1.5, abs=1e-6)


# ------------------------------------------------------------------------------------------------
# Chains, mass defect, sub-formulas
# ------------------------------------------------------------------------------------------------
def test_water_and_co_chains():
    p = 391.2843
    f = one(spec("m", [(p - H2O, 1.0), (p - 2 * H2O, 0.6), (p - 3 * H2O, 0.3), (p, 0.2)], p))
    assert f.qc_chain_h2o_n == 3.0
    g = one(spec("m", [(153.0182, 1.0), (153.0182 - CO, 0.4), (153.0182 - 2 * CO, 0.2)], 287.0550))
    assert g.qc_chain_co_n == 2.0
    assert g.qc_chain_h2o_n == 0.0


def test_sugar_chain_two_residues_and_single_residue_floor():
    p = 611.1607
    f = one(spec("m", [(p - DHEX, 0.2), (p - DHEX - HEX, 1.0), (p, 0.1)], p))
    assert f.qc_chain_sugar_n == 2.0
    assert f.qc_chain_sugar_mass == pytest.approx(DHEX + HEX, abs=1e-3)
    weak = one(spec("m", [(p - PENT, 0.05), (200.0, 1.0)], p))    # one residue at 5%: not a chain
    assert weak.qc_chain_sugar_mass == 0.0
    assert weak.qc_nl_pentose == pytest.approx(math.sqrt(0.05), abs=1e-6)   # the interface column still reports it


def test_ch2_ladder():
    f = one(spec("m", [(57.0699, 0.5), (71.0855, 0.6), (85.1012, 1.0), (99.1168, 0.4), (150.0, 0.3)], 400.0))
    assert f.qc_chain_ch2_ladder == 4.0


def test_mass_defect_and_parity():
    f = one(spec("m", [(144.0808, 1.0), (130.0651, 0.6), (115.0542, 0.4)], 300.0))
    assert f.qc_md_even_share == pytest.approx(1.6 / 2.0)
    expect = np.average([(m - round(m)) / m * 1e6 for m in (144.0808, 130.0651, 115.0542)], weights=[1.0, 0.6, 0.4])
    assert f.qc_md_rmd_wmean == pytest.approx(expect, rel=1e-5)
    g = one(spec("m", [(96.9601, 0.8), (150.0500, 1.2)], 300.0, adduct="[M-H]-"))
    assert g.qc_md_neg_share == pytest.approx(0.8 / 2.0)


def test_subformula_explanations():
    w = chem.DEFAULT_TOL.fragment_window
    e = sf.explain(144.0808, 1, w(144.0808))
    assert e.unique == (10, 10, 1, 0, 0, 0) and not e.n_free      # only C10H10N+ among admissible formulas
    assert e.min_n == 0                                           # the bound also admits the radical C7H12O3+.
    assert sf.explain(163.0601, 1, w(163.0601)).cho
    assert not sf.explain(136.0618, 1, w(136.0618)).n_free         # adenine, C5H6N5+
    piperidinium = sf.explain(84.0808, 1, w(84.0808))
    assert piperidinium.unique == (5, 10, 1, 0, 0, 0) and piperidinium.min_n == 1
    sulfate = sf.explain(96.9601, -1, w(96.9601))
    assert not sulfate.sp_free and sulfate.min_o == 4              # HSO4-
    assert sf.explain(144.5000, 1, w(144.5)) == sf.EMPTY           # no CHNOPS ion has this mass
    assert sf.explain(500.0, 1, 0.003) == sf.EMPTY                  # above the enumeration limit


def test_subformula_features():
    f = one(spec("m", [(144.0808, 1.0), (163.0601, 1.0)], 400.0))
    assert f.qc_sf_need_n_share == pytest.approx(0.5)
    assert f.qc_sf_cho_share == pytest.approx(0.5)
    assert f.qc_sf_min_n == 0.0                                    # neither peak forces a nitrogen under the bound rule
    g = one(spec("m", [(84.0808, 1.0), (163.0601, 0.5)], 400.0))
    assert g.qc_sf_min_n == 1.0
    low = one(spec("m", [(84.0808, 1.0), (163.0601, 0.5)], 400.0, bpi=1000.0))   # too few counts for a bound
    assert math.isnan(low.qc_sf_min_n)
    assert low.qc_sf_need_n_share == pytest.approx(1.0 / 1.5)
    neg = one(spec("m", [(96.9601, 1.0), (150.0320, 0.5)], 400.0, adduct="[M-H]-"))
    assert neg.qc_sf_min_o == 4.0 and neg.qc_sf_need_sp_share == pytest.approx(1.0 / 1.5)


def test_terpenoid_series_share():
    ions = [M(x) - chem.ELECTRON for x in ("C6H9", "C7H11", "C8H13")]
    f = one(spec("m", [(ions[0], 1.0), (ions[1], 0.5), (ions[2], 0.5), (100.0393, 2.0), (250.0, 1.0)], 400.0))
    assert f.qc_ev_terpenoid == pytest.approx(2.0 / 4.0)
    assert math.isnan(one(spec("m", [(ions[0], 1.0), (ions[1], 0.5), (ions[2], 0.5)], 400.0, adduct="[M-H]-")).qc_ev_terpenoid)


# ------------------------------------------------------------------------------------------------
# Adducts, energy, pairwise differences
# ------------------------------------------------------------------------------------------------
def test_sodium_retained_reads_two_spectra_jointly():
    shift = chem.MONO["Na"] - chem.MONO["H"]
    prot = spec("m", [(303.0499, 1.0), (153.0182, 0.4)], 465.1028, adduct="[M+H]+")
    sod = spec("m", [(303.0499 + shift, 1.0), (185.0420, 0.5)], 465.1028 + shift, adduct="[M+Na]+")
    assert one(prot, sod).qc_add_na_retained == pytest.approx(1.0 / 1.5)
    assert math.isnan(one(prot).qc_add_na_retained)
    assert math.isnan(one(sod).qc_add_na_retained)


def test_water_loss_energy_contrast():
    p = 391.2843
    f = one(spec("m", [(p - H2O, 0.49), (p, 1.0)], p, ce=(20.0,)),
            spec("m", [(p - H2O, 0.01), (150.0, 1.0)], p, ce=(60.0,)),
            spec("m", [(p - H2O, 1.0), (p, 0.3)], p, ce=(20.0, 60.0)))       # merged spectra are ignored here
    assert f.qc_ce_h2o_low_minus_high == pytest.approx(0.7 - 0.1)
    assert math.isnan(one(spec("m", [(p - H2O, 0.49), (p, 1.0)], p, ce=(20.0,))).qc_ce_h2o_low_minus_high)


def test_pair_dict_share_and_loss_count():
    p = 400.0
    f = one(spec("m", [(p - H2O, 1.0), (p - H2O - CO, 0.5), (251.1234, 0.5)], p))
    assert f.qc_pair_dict_share == pytest.approx(1.5 / 2.0)
    assert f.qc_pair_n_losses >= 2.0            # H2O and H2O+CO (= CH2O2) from the precursor


def test_merged_spectrum_is_not_counted_twice():
    v = peaks.views_of(frame(spec("m", [(100.0, 1.0)], 300.0, ce=(20.0,)), spec("m", [(100.0, 1.0)], 300.0, ce=(40.0,)),
                             spec("m", [(100.0, 1.0)], 300.0, ce=(20.0, 40.0)),
                             spec("m", [(100.0, 1.0)], 300.0, ce=(20.0, 80.0))), chem.DEFAULT_TOL)
    assert C.independent_mask(v).tolist() == [True, True, False, True]
    single = spec("m", [(144.0808, 1.0), (163.0601, 1.0)], 400.0, ce=(20.0,))
    merged = spec("m", [(144.0808, 1.0)], 400.0, ce=(20.0,), sid="dup")
    merged["collision_energy_ev"] = np.array([20.0, 20.0])
    assert one(single, merged).qc_sf_need_n_share == pytest.approx(0.5)


# ------------------------------------------------------------------------------------------------
# Invariants and the output contract
# ------------------------------------------------------------------------------------------------
def test_peak_order_does_not_matter():
    rng = np.random.default_rng(7)
    p = 465.1028
    pk = [(p, 0.5), (p + peaks.C13, 0.11), (p - HEX, 1.0), (p - HEX - H2O, 0.2), (163.0601, 0.3), (127.0390, 0.4),
          (85.0284, 0.6), (153.0182, 0.25), (153.0182 - CO, 0.1), (97.0284, 0.15)]
    a = C.compute(frame(spec("m", pk, p, sid="s")))
    order = rng.permutation(len(pk))
    b = C.compute(frame(spec("m", [pk[i] for i in order], p, sid="s")))
    pd.testing.assert_frame_equal(a, b)


def test_degenerate_inputs_do_not_raise():
    rows = [
        spec("empty", [], 300.0),
        spec("null_ce", [(100.0, 1.0)], 300.0, ce=None),
        spec("odd_adduct", [(100.0, 1.0)], 300.0, adduct="[M+Li]+"),
        spec("junk_adduct", [(100.0, 1.0)], 300.0, adduct="not an adduct"),
        spec("nan_prec", [(100.0, 1.0)], float("nan")),
        spec("nan_bpi", [(100.0, 1.0), (282.0, 0.5)], 300.0, bpi=float("nan")),
        spec("bad_peaks", [(float("nan"), 1.0), (100.0, 0.0), (-5.0, 0.3), (120.0, float("inf"))], 300.0),
    ]
    rows[3]["adduct"] = None
    rows[1]["ionization_mode"] = None
    table = C.compute(frame(*rows))
    assert list(table.index) == [r["molecule_id"] for r in rows]
    assert not np.isinf(table.to_numpy()).any()
    assert table.loc["empty"].isna().all()
    assert table.loc["nan_prec"].isna().all()
    assert table.loc["odd_adduct"].notna().any() and table.loc["null_ce"].notna().any()


def test_output_contract():
    a = spec("b_second", [(100.0, 1.0)], 300.0)
    b = spec("a_first", [(100.0, 1.0)], 300.0)
    table = C.compute(frame(b, a, spec("a_first", [(120.0, 1.0)], 300.0, ce=(60.0,))))
    assert list(table.columns) == C.FEATURE_NAMES
    assert table.index.name == "molecule_id" and list(table.index) == ["a_first", "b_second"]
    assert (table.dtypes == "float32").all()
    empty = C.compute(frame())
    assert empty.shape == (0, len(C.FEATURE_NAMES)) and list(empty.columns) == C.FEATURE_NAMES


def test_strengths_stay_in_unit_interval():
    p = 465.1028
    table = C.compute_all(frame(spec("m", [(p, 0.5), (p - HEX, 1.0), (163.0601, 0.3), (85.0284, 0.6)], p)))
    cols = [c for c in table.columns if c.startswith(("qc_nl_", "qc_ion_", "qc_ev_"))]
    v = table[cols].to_numpy()
    v = v[np.isfinite(v)]
    assert v.min() >= 0.0 and v.max() <= 1.0 + 1e-6


def test_specs_are_valid_and_match_compute():
    assert [p for s in SPECS for p in s.problems()] == []
    names = [s.name for s in SPECS]
    assert len(names) == len(set(names))
    assert C.FEATURE_NAMES == [s.name for s in SPECS if s.status != "dropped"]
    assert C.RANKER_FEATURES == [s.name for s in SPECS if s.status not in ("dropped", "interface")]
    assert set(C.RANKER_FEATURES) <= set(C.FEATURE_NAMES) and len(C.RANKER_FEATURES) <= 105
    for s in SPECS:
        assert s.family == "f2_qc" and not s.needs_library and not s.needs_rdkit and s.leakage == "none"


# ------------------------------------------------------------------------------------------------
# Third vocabulary batch and the carrier clause of the status rule (2026-10-09)
# ------------------------------------------------------------------------------------------------
def test_hydroxycinnamoyl_ions():
    assert peaks.ion_mz_of("C10H9O3", 1) == pytest.approx(177.0546, abs=1e-4)
    assert peaks.ion_mz_of("C9H7O2", 1) == pytest.approx(147.0441, abs=1e-4)
    assert peaks.ion_mz_of("C10H9O4", -1) == pytest.approx(193.0506, abs=1e-4)
    assert peaks.ion_mz_of("C9H7O3", -1) == pytest.approx(163.0401, abs=1e-4)
    f = one(spec("m", [(177.0546, 0.25), (147.0441, 1.0), (300.0, 0.5)], 500.2))
    assert f.qc_ion_feruloyl_acylium == pytest.approx(0.5)
    assert f.qc_ion_coumaroyl_acylium == pytest.approx(1.0)
    assert f.qc_ion_caffeoyl_acylium == 0.0                       # 163.0390: a different ion, 105 mDa from 147.0441 + 16
    assert math.isnan(f.qc_ion_ferulate) and math.isnan(f.qc_ion_coumarate)       # no negative-mode spectrum
    g = one(spec("m", [(193.0506, 0.36), (163.0401, 0.04), (300.0, 1.0)], 498.2, adduct="[M-H]-"))
    assert g.qc_ion_ferulate == pytest.approx(0.6) and g.qc_ion_coumarate == pytest.approx(0.2)
    assert math.isnan(g.qc_ion_feruloyl_acylium)
    # caffeate (179.0350) and coumarate (163.0401) are 16 Da apart; neither reads the other's peak
    assert g.qc_ion_caffeate == 0.0


def test_status_rule_carrier_clause(monkeypatch):
    from features.f2_qc import specs as S
    sample_fires = dict(n_fire=12, n_obs=400, n_tp=1, prec=0.08, base=0.005, lift=16.0)   # fires, but 1 true positive
    hr = lambda tp, lift: {"hr": dict(n_car=60, n_tp=tp, n_ctl=1100, n_fp=12, lift=lift), "tims": dict(n_car=2, n_tp=2, lift=99.0)}
    assert not S.CARRIER_CLAUSE_PROMOTES                                       # off by the orchestrator's decision
    assert not S._stands_alone(sample_fires, hr(19, 24.0))                     # so real carriers alone do not promote
    monkeypatch.setattr(S, "CARRIER_CLAUSE_PROMOTES", True)                    # the clause itself, switched on
    assert not S._stands_alone(sample_fires)                                   # original rule: too few sample carriers
    assert S._stands_alone(sample_fires, hr(19, 24.0))                         # real carriers carry it
    assert not S._stands_alone(sample_fires, hr(19, 8.0))                      # cross-instrument lift must reach 10
    assert not S._stands_alone(sample_fires, hr(9, 40.0))                      # at least 10 true positives
    tims = {"tims": dict(n_car=22, n_tp=18, lift=23.0), "hr": dict(n_car=58, n_tp=3, lift=1.0)}
    assert S._stands_alone(sample_fires, tims)                                 # timsTOF decides when it has 20 carriers
    weak_tims = {"tims": dict(n_car=25, n_tp=5, lift=2.0), "hr": dict(n_car=58, n_tp=40, lift=40.0)}
    assert not S._stands_alone(sample_fires, weak_tims)
    rare = dict(sample_fires, n_fire=3)                                        # under 2% of the sample: never a ranker feature
    assert not S._stands_alone(rare, hr(80, 90.0))
    judged = dict(sample_fires, lib_n_pos=55, lib_n_tp=14, lib_prec=0.02, lib_base=0.01, lib_lift=1.9)
    assert not S._stands_alone(judged, hr(50, 30.0))                           # a library check that could judge is not overridden


def test_new_columns_need_sample_signal_and_promotions_follow_the_rule():
    from features.f2_qc import specs as S
    status = {s.name: s.status for s in SPECS}
    for name in S.NEEDS_SAMPLE_SIGNAL:
        assert status[name] == "interface", name
        assert name in C.FEATURE_NAMES and name not in C.RANKER_FEATURES
    for name, spec_ in ((s.name, s) for s in SPECS if s.name.startswith(("qc_nl_", "qc_ion_"))):
        if spec_.status == "verified_local" and name in S.MEASURED:
            assert S._stands_alone(S.MEASURED[name], S.CARRIERS.get(name)), name
    assert len(C.RANKER_FEATURES) <= 105
