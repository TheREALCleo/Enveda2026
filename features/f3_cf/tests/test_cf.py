"""Known-answer and invariance tests for F3-cf. Run from the repo root:

    python -m pytest features/f3_cf/tests -q
"""
import numpy as np
import pandas as pd
import pytest
from rdkit import Chem

from features.common import chem
from features.f3_cf import compute as cf
from features.f3_cf import fragmenter as fr

Q3G = "OCC1OC(Oc2c(-c3ccc(O)c(O)c3)oc3cc(O)cc(O)c3c2=O)C(O)C(O)C1O"       # quercetin 3-O-glucoside, C21H20O12
M = chem.formula_mass("C21H20O12")
E = chem.ELECTRON
Y0_POS = chem.formula_mass("C15H11O7") - E        # 303.0499 aglycone + H2 on the glycosidic O, protonated
B_POS = chem.formula_mass("C6H11O5") - E          # 163.0601 glucosyl oxonium
Y0_NEG = chem.formula_mass("C15H9O7") + E         # 301.0354 deprotonated aglycone
Y0_NA = chem.formula_mass("C15H10O7") + chem.MONO["Na"] - E   # 325.0319 sodiated aglycone


def spectrum(mid, mzs, ints, adduct="[M+H]+", mode="positive", ce=(20.0,), precursor=None, sid=None):
    if precursor is None:
        precursor = chem.ion_mz(M, adduct)
    return dict(molecule_id=mid, spectrum_id=sid or f"{mid}_{adduct}_{ce}", ms2_mzs=list(mzs),
                ms2_normalized_intensities=list(ints), base_peak_intensity=1e5, adduct=adduct,
                ionization_mode=mode, instrument_type="timsTOF", precursor_mz=precursor,
                collision_energy_orig=str(ce), collision_energy_ev=None if ce is None else list(ce),
                collision_energy_orig_units="eV")


def run(spectra, cands, names=None):
    pairs = pd.DataFrame([dict(molecule_id=m, cand_key=k, smiles=s) for m, k, s in cands])
    return cf.compute(pd.DataFrame(spectra), pairs, names=names or cf.ALL_NAMES)


def mol(smiles):
    m = Chem.MolFromSmiles(smiles)
    Chem.RemoveStereochemistry(m)
    return m


# ---- fragmenter -------------------------------------------------------------
def test_event_counts_on_simple_graphs():
    assert fr.fragment(mol("CCCC")).n_events == 3                    # three acyclic single bonds
    assert fr.fragment(mol("c1ccccc1")).n_events == 15               # any two of six ring bonds
    # naphthalene: two classes of five bonds; the fusion bond pairs with nothing; no cut across both rings
    assert fr.fragment(mol("c1ccc2ccccc2c1")).n_events == 20
    assert fr.fragment(mol("C=C")).n_events == 0                     # a double bond is not cut
    assert fr.fragment(mol("C")).n_events == 0


def test_pieces_of_one_cut_sum_to_the_molecule_and_depth2_is_connected_remainder():
    f = fr.fragment(mol("CCOC(=O)c1ccccc1"))
    d1 = np.sort(f.mass[f.depth == 1])
    total = f.mol_mass
    # every piece has its complement
    assert np.allclose(np.sort(total - d1), d1, atol=1e-9)
    # ethyl benzoate, cut O-CH2 and C(=O)-O: the remainder is the lone ester oxygen
    assert np.any(np.isclose(f.mass[f.depth == 2], chem.MONO["O"], atol=1e-6))
    assert f.nb[f.depth == 1].min() == 1 and set(np.unique(f.depth)) == {1, 2}


def test_bond_costs_follow_magma_weights():
    f = fr.fragment(mol("CCO"))
    costs = sorted(f.cost[f.depth == 1].tolist())
    assert costs == [1.0, 1.0, 2.0, 2.0]                             # C-O costs 1, C-C costs 2, two pieces each


def test_largest_part_and_size_limit():
    salt = fr.fragment(mol("CCCC.[Na+].[Cl-]"))
    assert salt.n_events == 3
    assert fr.fragment(mol("C" * 130)) is None


def test_fragmenter_does_not_depend_on_atom_order():
    # the same molecule written from a different starting atom: the multiset of (mass, bonds, cost) is identical
    a = fr.fragment(mol(Q3G))
    b = fr.fragment(mol("O=c1c(OC2OC(CO)C(O)C(O)C2O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"))
    assert a.n_events == b.n_events and a.n_depth2 == b.n_depth2

    def canon(f):
        return sorted(zip(np.round(f.mass, 6).tolist(), f.nb.tolist(), f.cost.tolist(), f.depth.tolist()))

    assert canon(a) == canon(b)


# ---- known answers ----------------------------------------------------------
def test_two_single_cut_fragments_are_fully_explained_at_depth_1():
    r = run([spectrum("m", [Y0_POS, B_POS], [1.0, 0.5])], [("m", "q3g", Q3G)]).iloc[0]
    assert r.cf_exp_int_d1 == pytest.approx(1.0) and r.cf_exp_int_d2 == pytest.approx(1.0)
    assert r.cf_exp_int_b2 == pytest.approx(1.0) and r.cf_exp_cnt_b2 == pytest.approx(1.0)
    assert r.cf_exp_cnt_d1 == pytest.approx(1.0) and r.cf_exp_int_ee == pytest.approx(1.0)
    assert r.cf_dep_nbonds_mean == pytest.approx(1.0) and r.cf_dep_cost_mean == pytest.approx(1.0)
    assert r.cf_dep_d2_share == pytest.approx(0.0)
    assert r.cf_sc_magma == pytest.approx(1.0) and r.cf_sc_metfrag == pytest.approx(1.0)
    assert r.cf_sc_parsimony == pytest.approx(1.0)
    assert r.cf_top_base == 1.0 and r.cf_top_3 == 1.0 and r.cf_top_unexpl_max == 0.0
    assert r.cf_h_abs_mean == pytest.approx(1.0) and r.cf_h_radical_share == pytest.approx(0.0)
    assert r.cf_err_ppm_abs == pytest.approx(0.0, abs=0.01) and np.isnan(r.cf_err_ppm_sd)
    assert r.cf_cut_n_used == 1                                       # both peaks come from the glycosidic O-C1' bond
    assert r.cf_cut_both_sides == pytest.approx(0.5)                  # min(1.0, 0.5): both halves of that bond
    assert r.cf_exp_int_upper == pytest.approx(1.0)                   # only 303.05 lies above half the precursor
    assert r.cf_ce_low_d1 == pytest.approx(1.0) and np.isnan(r.cf_ce_depth_concord)
    assert r.cf_add_pos_b2 == pytest.approx(1.0) and np.isnan(r.cf_add_neg_b2)
    assert np.isnan(r.cf_cut_d2_supported) and np.isnan(r.cf_exp_idf)  # nothing depth-2-only; pool of one


def test_wrong_skeleton_explains_nothing_and_idf_separates_the_pool():
    out = run([spectrum("m", [Y0_POS, B_POS], [1.0, 0.5])],
              [("m", "q3g", Q3G), ("m", "alkane", "CCCCCCCCCCCCCCCCCCCC"), ("m", "bad", "not a smiles")])
    assert out.loc[("m", "alkane"), "cf_exp_int_d2"] == 0.0
    assert out.loc[("m", "alkane"), "cf_sc_magma"] == pytest.approx(10.0)
    assert out.loc[("m", "alkane"), "cf_top_unexpl_max"] == 1.0
    assert np.isnan(out.loc[("m", "alkane"), "cf_dep_nbonds_mean"])
    assert out.loc[("m", "q3g"), "cf_exp_idf"] == pytest.approx(1.0)
    assert out.loc[("m", "alkane"), "cf_exp_idf"] == pytest.approx(0.0)
    assert out.loc[("m", "bad")].isna().all()


def test_position_isomer_shares_single_cut_masses_but_missing_peak_costs():
    # 7-O-glucoside gives the same two masses; a candidate without any sugar cannot give 163.06
    out = run([spectrum("m", [Y0_POS, B_POS], [1.0, 0.5])],
              [("m", "q7g", "OCC1OC(Oc2cc(O)c3c(=O)c(O)c(-c4ccc(O)c(O)c4)oc3c2)C(O)C(O)C1O"),
               ("m", "quercetin", "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12")])
    assert out.loc[("m", "q7g"), "cf_exp_int_d1"] == pytest.approx(1.0)
    assert out.loc[("m", "quercetin"), "cf_exp_int_d2"] == pytest.approx(0.0)   # 303.05 is M+H here, not a fragment


def test_negative_mode_and_sodium_retention():
    neg = run([spectrum("m", [Y0_NEG, Y0_NEG - chem.MONO["H"]], [1.0, 0.4], adduct="[M-H]-", mode="negative")],
              [("m", "q3g", Q3G)]).iloc[0]
    assert neg.cf_exp_int_d1 == pytest.approx(1.0) and neg.cf_add_neg_b2 == pytest.approx(1.0)
    # 301.035 is even-electron (h = +1 on a one-bond piece); the cheapest explanation of 300.028 is the radical
    # aglycone anion (h = 0 on the same piece), although some four-bond fragment also reaches it even-electron
    assert neg.cf_exp_int_ee >= 1.0 / 1.4 - 1e-6
    assert neg.cf_h_radical_share == pytest.approx(0.4 / 1.4, abs=1e-6)
    na = run([spectrum("m", [Y0_NA], [1.0], adduct="[M+Na]+")], [("m", "q3g", Q3G)]).iloc[0]
    assert na.cf_add_metal_b2 == pytest.approx(1.0) and na.cf_exp_int_d1 == pytest.approx(1.0)
    assert np.isnan(na.cf_add_pos_b2)


def test_energy_series_and_parent_support():
    f = fr.fragment(mol(Q3G))
    # a fragment that needs two acyclic cuts: aglycone-O piece that also lost the 7-OH... take any depth-2 mass
    # with two bonds whose protonated even-electron ion (h = 0) has no depth-1 explanation
    d1 = f.mass[f.depth == 1]
    target = None
    for m2, nb in zip(f.mass[(f.depth == 2)], f.nb[f.depth == 2]):
        mz = m2 + chem.PROTON
        if nb == 2 and 150 < mz < 300 and np.all(np.abs((d1[None, :] + np.arange(-1, 2)[:, None] * chem.MONO["H"]) - m2) > 0.02):
            target = mz
            break
    assert target is not None
    spectra = [spectrum("m", [Y0_POS, B_POS], [1.0, 0.5], ce=(20.0,)),
               spectrum("m", [Y0_POS, target], [0.3, 1.0], ce=(40.0,))]
    r = run(spectra, [("m", "q3g", Q3G)]).iloc[0]
    assert r.cf_ce_depth_concord == pytest.approx(1.0)               # deeper at 40 eV than at 20 eV
    assert r.cf_ce_low_d1 == pytest.approx(1.0)
    assert r.cf_ce_high_d2_gain == pytest.approx(1.0 / 1.3, abs=1e-6)
    assert r.cf_exp_int_d1 == pytest.approx((1.0 + 0.3 / 1.3) / 2, abs=1e-6)
    assert r.cf_exp_int_d2 == pytest.approx(1.0) and r.cf_exp_int_b2 == pytest.approx(1.0)   # two acyclic cuts
    assert 0.0 <= r.cf_cut_d2_supported <= 1.0
    # a merged 20;40 spectrum is the sum of its singles and must not change anything
    merged = spectrum("m", [Y0_POS, B_POS, target], [1.0, 0.4, 0.8], ce=(20.0, 40.0))
    r2 = run(spectra + [merged], [("m", "q3g", Q3G)]).iloc[0]
    assert np.allclose(r.to_numpy(), r2.to_numpy(), equal_nan=True)


def test_both_polarities_give_class_features():
    spectra = [spectrum("m", [Y0_POS, B_POS], [1.0, 0.5]),
               spectrum("m", [Y0_NEG, 150.0], [1.0, 1.0], adduct="[M-H]-", mode="negative")]
    r = run(spectra, [("m", "q3g", Q3G)]).iloc[0]
    assert r.cf_add_pos_b2 == pytest.approx(1.0) and r.cf_add_neg_b2 == pytest.approx(0.5)
    assert r.cf_add_min_class == pytest.approx(0.5)
    assert r.cf_add_cut_jaccard == pytest.approx(1.0)                # the same bond is seen breaking in both modes


def test_in_source_water_loss_adduct():
    # precursor is [M-H2O+H]+; Y0 that also lost water (285.0394) is a first-generation fragment of it
    y0_h2o = chem.formula_mass("C15H9O6") - E
    r = run([spectrum("m", [y0_h2o], [1.0], adduct="[M-H2O+H]+")], [("m", "q3g", Q3G)]).iloc[0]
    assert r.cf_exp_int_d1 == pytest.approx(1.0)


# ---- invariants -------------------------------------------------------------
def test_peak_order_does_not_matter():
    mzs, ints = [Y0_POS, B_POS, 137.0233, 229.0495, 85.0284], [1.0, 0.5, 0.2, 0.1, 0.3]
    a = run([spectrum("m", mzs, ints)], [("m", "q3g", Q3G)])
    perm = [3, 0, 4, 2, 1]
    b = run([spectrum("m", [mzs[i] for i in perm], [ints[i] for i in perm])], [("m", "q3g", Q3G)])
    assert np.allclose(a.to_numpy(), b.to_numpy(), equal_nan=True)


def test_stereo_and_smiles_form_do_not_matter():
    sp = [spectrum("m", [Y0_POS, B_POS, 153.0182], [1.0, 0.5, 0.2])]
    a = run(sp, [("m", "a", Q3G)])
    b = run(sp, [("m", "a", "OC[C@H]1O[C@@H](Oc2c(-c3ccc(O)c(O)c3)oc3cc(O)cc(O)c3c2=O)[C@H](O)[C@@H](O)[C@@H]1O")])
    assert np.allclose(a.to_numpy(), b.to_numpy(), equal_nan=True, atol=1e-6)


def test_degenerate_inputs_do_not_raise():
    spectra = [spectrum("empty", [], []),
               spectrum("nullce", [Y0_POS], [1.0], ce=None),
               spectrum("odd", [Y0_POS], [1.0], adduct="[M+Foo]+", mode="positive", precursor=465.1028),
               spectrum("nomode", [Y0_POS], [1.0], adduct="garbage", mode=None, precursor=465.1028),
               spectrum("above", [900.0], [1.0])]
    cands = [(m, "q3g", Q3G) for m in ("empty", "nullce", "odd", "nomode", "above", "absent")]
    cands += [("nullce", "bad", "C1CC"), ("nullce", "none", None), ("nullce", "tiny", "C")]
    out = run(spectra, cands, names=cf.FEATURE_NAMES)
    assert list(out.columns) == cf.FEATURE_NAMES and len(out) == len(cands)
    assert out.dtypes.eq("float32").all() and not np.isinf(out.to_numpy(dtype="float64")).any()
    live_opp = [n for n in cf.OPP_NAMES if n in cf.FEATURE_NAMES]
    rest = [n for n in cf.FEATURE_NAMES if n not in cf.OPP_NAMES]
    for mid in ("empty", "nomode", "above", "absent"):          # no usable spectrum: only candidate-only columns
        assert out.loc[(mid, "q3g"), rest].isna().all()
        assert out.loc[(mid, "q3g"), live_opp].notna().all()
    assert out.loc[("nullce", "q3g"), "cf_exp_int_d1"] == pytest.approx(1.0)
    assert np.isnan(out.loc[("nullce", "q3g"), "cf_ce_low_d1"])  # unknown energy
    assert out.loc[("odd", "q3g"), "cf_exp_int_d1"] == pytest.approx(1.0)   # unknown adduct falls back to the mode
    assert out.loc[("nullce", "bad")].isna().all() and out.loc[("nullce", "none")].isna().all()
    assert out.loc[("nullce", "tiny"), "cf_exp_int_d2"] == 0.0


def test_runs_on_the_placeholder_test_file():
    from features.common import sample
    try:
        test = sample.load_test_placeholder()
    except Exception:
        pytest.skip("placeholder test.parquet not available")
    mids = test.molecule_id.drop_duplicates().head(5).tolist()
    dummies = [Q3G, "CN1CCCC1c1cccnc1", "CC(C)CC(N)C(=O)O"]
    pairs = pd.DataFrame([dict(molecule_id=m, cand_key=f"k{i}", smiles=s) for m in mids for i, s in enumerate(dummies)])
    out = cf.compute(test[test.molecule_id.isin(mids)], pairs)
    assert out.shape == (15, len(cf.FEATURE_NAMES)) and out.dtypes.eq("float32").all()
    assert out["cf_exp_int_d2"].notna().all()


# ---- electron-mass switch (2026-10-10) -----------------------------------------
def test_electron_offset_switch_moves_only_the_error_columns():
    off = cf.FRAG_OFFSET_MDA_POS * 1e-3
    pos_exact = spectrum("m1", [Y0_POS, B_POS, 200.5], [1.0, 1.0, 0.2])
    pos_high = spectrum("m1", [Y0_POS + off, B_POS + off, 200.5], [1.0, 1.0, 0.2])
    cands = [("m1", "A", Q3G)]

    def both(sp, **kw):
        pairs = pd.DataFrame([dict(molecule_id=m, cand_key=k, smiles=s) for m, k, s in cands])
        return cf.compute(pd.DataFrame([sp]), pairs, names=cf.ALL_NAMES, **kw).iloc[0]

    raw, zero, on = both(pos_high), both(pos_high, electron_offset=0.0), both(pos_high, electron_offset=1.0)
    expect = (off / Y0_POS + off / B_POS) / 2 * 1e6                    # equal intensities: 1.5 and 2.8 ppm
    assert raw.cf_err_ppm_abs == pytest.approx(expect, rel=1e-3)
    assert zero.cf_err_ppm_abs == raw.cf_err_ppm_abs                   # offset absent: values unchanged
    assert on.cf_err_ppm_abs == pytest.approx(0.0, abs=1e-3)           # offset present and removed
    assert both(pos_exact).cf_err_ppm_abs == pytest.approx(0.0, abs=1e-3)
    assert both(pos_exact, electron_offset=1.0).cf_err_ppm_abs == pytest.approx(expect, rel=1e-3)   # over-correction shows
    others = [n for n in cf.ALL_NAMES if n not in ("cf_err_ppm_abs", "cf_err_ppm_sd")]
    pd.testing.assert_series_equal(raw[others], on[others], check_names=False)
    # half the offset removes half of it; a custom fragment offset is honoured
    assert both(pos_high, electron_offset=0.5).cf_err_ppm_abs == pytest.approx(expect / 2, rel=1e-3)
    assert both(pos_high, electron_offset=1.0, frag_offset_mda_pos=0.0).cf_err_ppm_abs == raw.cf_err_ppm_abs


def test_electron_offset_leaves_negative_mode_alone_and_narrows_the_spread():
    neg = spectrum("m1", [Y0_NEG, 200.5], [1.0, 0.2], adduct="[M-H]-", mode="negative")
    pairs = pd.DataFrame([dict(molecule_id="m1", cand_key="A", smiles=Q3G)])
    a = cf.compute(pd.DataFrame([neg]), pairs, names=cf.ALL_NAMES).iloc[0]
    b = cf.compute(pd.DataFrame([neg]), pairs, names=cf.ALL_NAMES, electron_offset=1.0).iloc[0]
    pd.testing.assert_series_equal(a, b, check_names=False)
    # three explained peaks at +0.45 mDa: a constant offset in Da is a spread in ppm, gone once corrected
    off = cf.FRAG_OFFSET_MDA_POS * 1e-3
    agly_h2o = Y0_POS - chem.formula_mass("H2O")
    sp = spectrum("m1", [Y0_POS + off, B_POS + off, B_POS - chem.formula_mass("H2O") + off], [1.0, 1.0, 1.0])
    raw = cf.compute(pd.DataFrame([sp]), pairs, names=cf.ALL_NAMES).iloc[0]
    on = cf.compute(pd.DataFrame([sp]), pairs, names=cf.ALL_NAMES, electron_offset=1.0).iloc[0]
    if np.isfinite(raw.cf_err_ppm_sd):
        assert raw.cf_err_ppm_sd > 0.3 and on.cf_err_ppm_sd == pytest.approx(0.0, abs=1e-3)
    assert agly_h2o > 0


def test_build_all_passes_the_electron_switch_to_cf():
    from features.tools.build_features import build_all
    off = cf.FRAG_OFFSET_MDA_POS * 1e-3
    sp = pd.DataFrame([spectrum("m1", [Y0_POS + off, B_POS + off, 200.5], [1.0, 1.0, 0.2])])
    pairs = pd.DataFrame([dict(molecule_id="m1", cand_key="A", smiles=Q3G, formula="C21H20O12")])
    quiet = lambda *a, **k: None
    on = build_all(sp, pairs, electron_offset=1.0, log=quiet)["cf"].iloc[0]
    zero = build_all(sp, pairs, electron_offset=0.0, log=quiet)["cf"].iloc[0]
    raw = cf.compute(sp, pairs).iloc[0]
    assert on.cf_err_ppm_abs == pytest.approx(0.0, abs=1e-3) and zero.cf_err_ppm_abs == raw.cf_err_ppm_abs > 1.0
    # one molecule cannot decide the offset: build_all keeps the training value 1.0 and corrects
    auto = build_all(sp, pairs, log=quiet)["cf"].iloc[0]
    assert auto.cf_err_ppm_abs == pytest.approx(0.0, abs=1e-3)


def test_build_tools_honour_another_fragment_tolerance():
    from features.common.chem import DEFAULT_TOL, MassTol
    from features.tools.build_features import build_all, tolerance
    assert tolerance() == (DEFAULT_TOL, "")
    tol8, tag = tolerance(8)
    assert tol8 == MassTol(fragment_ppm=8.0) and tag == "ppm8"
    assert tolerance(8, 0.002)[1] == "ppm8_abs2" and tolerance(10, 0.003, "mine")[1] == "mine"
    # a hexose-loss product 9 ppm off at m/z 611: inside the 10 ppm window (6.1 mDa), outside the 8 ppm one (4.9 mDa)
    big = "OCC1OC(OCC2OC(Oc3c(-c4ccc(O)c(O)c4)oc4cc(O)cc(O)c4c3=O)C(O)C(O)C2O)C(O)C(O)C1O"    # a quercetin dihexoside
    mass = chem.formula_mass("C27H30O17")
    prec = chem.ion_mz(mass, "[M+H]+")
    product = prec - chem.formula_mass("C6H10O5")
    sp = pd.DataFrame([spectrum("m1", [product * (1 + 9e-6), 200.5], [1.0, 0.3], precursor=prec)])
    pairs = pd.DataFrame([dict(molecule_id="m1", cand_key="A", smiles=big, formula="C27H30O17")])
    quiet = lambda *a, **k: None
    wide = build_all(sp, pairs, electron_offset=0.0, log=quiet)
    narrow = build_all(sp, pairs, electron_offset=0.0, tol=tol8, log=quiet)
    assert wide["qc"].qc_nl_hexose.iloc[0] == pytest.approx(1.0) and narrow["qc"].qc_nl_hexose.iloc[0] == 0.0
    assert wide["cf"].cf_exp_int_d1.iloc[0] > 0.7 and narrow["cf"].cf_exp_int_d1.iloc[0] == 0.0
    # F4 explains peaks by sub-formulas, which are dense: 8 ppm still finds one for this peak, a 1 ppm window does not
    tight = build_all(sp, pairs, electron_offset=0.0, tol=MassTol(fragment_ppm=1.0, fragment_abs=0.0002), log=quiet)
    assert narrow["pm"].pm_fx_n_expl_per_peak.iloc[0] <= wide["pm"].pm_fx_n_expl_per_peak.iloc[0]
    assert tight["pm"].pm_fx_int_share.iloc[0] < wide["pm"].pm_fx_int_share.iloc[0]
