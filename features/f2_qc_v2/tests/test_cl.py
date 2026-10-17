"""Tests for the cleavage-likelihood family (f2_qc_v2). Synthetic inputs only; no competition data is read."""
from __future__ import annotations

import random

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem

from features.common import chem
from features.f2_qc_v2 import slots as sl
from features.f2_qc_v2.compute import CANDIDATE_NAMES, FEATURE_NAMES, compute
from features.f2_qc_v2.events import SIDE_COLS, events_from_smiles, events_of, mol_from_smiles

KAE3GLC = "OCC1OC(Oc2c(-c3ccc(O)cc3)oc3cc(O)cc(O)c3c2=O)C(O)C(O)C1O"     # kaempferol 3-O-glucoside
QUE3RHA = "CC1OC(Oc2c(-c3ccc(O)c(O)c3)oc3cc(O)cc(O)c3c2=O)C(O)C(O)C1O"   # quercitrin, same formula C21H20O11
PREC = 449.10784  # [M+H]+ of C21H20O11


def _rows(ev):
    return sorted(map(tuple, np.round(np.c_[ev.side_mass, ev.X], 5).tolist()))


class StubModel:
    """Chemistry and null logits from fixed rules, so feature values can be checked by hand."""

    def __init__(self, f=0.0, lq=-2.0):
        self.f, self.lq = f, lq

    def chem_logit(self, Xchem):
        return self.f(Xchem) if callable(self.f) else np.full(len(Xchem), float(self.f))

    def null_logit(self, N):
        return self.lq(N) if callable(self.lq) else np.full(len(N), float(self.lq))


def _spectra(mzs, ints, adduct="[M+H]+", prec=PREC, mid="m1", ce=(30.0,)):
    return pd.DataFrame([{"molecule_id": mid, "spectrum_id": "s1", "ms2_mzs": list(mzs),
                          "ms2_normalized_intensities": list(ints), "base_peak_intensity": 1e5, "adduct": adduct,
                          "ionization_mode": "positive" if adduct.endswith("+") else "negative",
                          "instrument_type": "timsTOF", "precursor_mz": prec, "collision_energy_ev": list(ce),
                          "collision_energy_orig": "30", "collision_energy_orig_units": "eV"}])


# ----------------------------------------------------------------------------- events
def test_simple_counts_and_masses():
    ev = events_from_smiles("CCO")
    assert ev.n_events == 2                                  # C-C and C-O
    assert ev.X.shape == (4, len(SIDE_COLS))
    tot = chem.formula_mass("C2H6O")
    assert np.allclose(ev.side_mass[0::2] + ev.side_mass[1::2], tot)
    ev = events_from_smiles("c1ccccc1")
    assert ev.n_events == 15                                 # all pairs of the six ring bonds
    assert (ev.nb == 2).all()


def test_atom_order_invariance():
    for smi in (KAE3GLC, "CC12CCC3C(CCC4CC(O)CCC43C)C1CCC2=O", "CN1CCCC1c1cccnc1"):
        mol = mol_from_smiles(smi)
        ref = _rows(events_of(mol))
        rnd = random.Random(7)
        for _ in range(3):
            order = list(range(mol.GetNumAtoms()))
            rnd.shuffle(order)
            assert _rows(events_of(Chem.RenumberAtoms(mol, order))) == ref


def test_bad_inputs():
    assert events_from_smiles("not a smiles") is None
    assert events_from_smiles("") is None
    assert events_from_smiles(None) is None
    ev = events_from_smiles("C")                              # one atom, no event
    assert ev.n_events == 0


def test_glycoside_cut_chemistry():
    """The Y0 ion of kaempferol 3-O-glucoside comes from the O-C(anomeric) bond; quercitrin can reach the same m/z only
    by cutting an aryl C-O bond. The descriptors must tell the two routes apart."""
    sp = sl.Spec(np.array([287.0550]), np.array([1.0]), PREC, 0, 30.0, 0)
    s1 = sl.expand(events_from_smiles(KAE3GLC), sp)
    s2 = sl.expand(events_from_smiles(QUE3RHA), sp)
    i_a, i_b = SIDE_COLS.index("a_Z"), SIDE_COLS.index("b_nO")
    obs1 = s1.X[s1.y]
    obs2 = s2.X[s2.y]
    assert len(obs1) == 1 and len(obs2) == 1
    assert obs1[0, i_a] == 8 and obs1[0, i_b] == 2           # aglycone keeps the O; anomeric C has two O neighbours
    assert obs2[0, i_a] == 6                                 # aryl carbon kept, O left with the sugar


# ----------------------------------------------------------------------------- slots
def test_slot_mz_formula_and_range():
    ev = events_from_smiles(KAE3GLC)
    sp = sl.Spec(np.array([100.0]), np.array([1.0]), PREC, 0, 30.0, 0)
    s = sl.expand(ev, sp)
    h = s.X[:, sl.SLOT_COLS.index("h")]
    sec = s.X[:, sl.SLOT_COLS.index("sec")]
    exp = ev.side_mass[s.side] + h * chem.MONO["H"] + chem.PROTON - sec * chem.formula_mass("H2O")
    assert np.allclose(s.mz, exp)
    assert (s.mz >= sl.MIN_MZ).all() and (s.mz < PREC - sl.PRECURSOR_MARGIN).all()
    nb = ev.nb[s.side]
    assert (np.abs(h) <= nb).all()


def test_negative_mode_needs_heteroatom():
    ev = events_from_smiles("CCCCCCCC(=O)O")
    sp = sl.Spec(np.array([100.0]), np.array([1.0]), 143.107, 5, 20.0, 0)
    s = sl.expand(ev, sp)
    assert (ev.n_het[s.side] >= 1).all()


def test_density_excludes_own_neighbourhood():
    ev = events_from_smiles(KAE3GLC)
    sp = sl.Spec(np.array([287.0550]), np.array([1.0]), PREC, 0, 30.0, 0)
    s = sl.expand(ev, sp)
    dens = s.X[:, sl.SLOT_COLS.index("density")]
    assert dens[s.y].max() == 0                              # the matched peak itself never counts


# ----------------------------------------------------------------------------- compute
def test_compute_shapes_nan_and_neutral_model():
    spectra = _spectra([153.0182, 287.0550, 303.0499], [0.3, 1.0, 0.2])
    pairs = pd.DataFrame({"molecule_id": ["m1"] * 3, "cand_key": ["a", "b", "c"], "smiles": [KAE3GLC, QUE3RHA, "xx"]})
    f = compute(spectra, pairs, StubModel(0.0, -2.0), all_features=True)
    assert list(f.columns) == CANDIDATE_NAMES and f.dtypes.eq(np.float32).all()
    assert f.loc[("m1", "c")].isna().all()
    assert np.allclose(f.loc[("m1", "a"), ["cl_llr", "cl_llr_obs", "cl_llr_abs"]].to_numpy(float), 0, atol=1e-5)
    f2 = compute(spectra, pairs, StubModel(0.0, -2.0))
    assert list(f2.columns) == FEATURE_NAMES


def test_compute_rewards_plausible_routes():
    """With a model that favours O-C(anomeric) cleavage (a_Z = 8, b_nO = 2), the glucoside explains the Y0 peak better
    than quercitrin does."""
    i_a, i_b = sl.CHEM_COLS.index("a_Z"), sl.CHEM_COLS.index("b_nO")
    chem_f = lambda X: np.where((X[:, i_a] == 8) & (X[:, i_b] == 2), 4.0, 0.0)  # noqa: E731
    spectra = _spectra([287.0550], [1.0])
    pairs = pd.DataFrame({"molecule_id": ["m1"] * 2, "cand_key": ["kae", "que"], "smiles": [KAE3GLC, QUE3RHA]})
    f = compute(spectra, pairs, StubModel(chem_f, -4.0))
    assert f.loc[("m1", "kae"), "cl_expl"] > f.loc[("m1", "que"), "cl_expl"]
    assert f.loc[("m1", "kae"), "cl_llr_obs"] > f.loc[("m1", "que"), "cl_llr_obs"]


def test_invariances():
    spectra = _spectra([153.0182, 287.0550, 303.0499, 85.0284], [0.3, 1.0, 0.2, 0.05])
    pairs = pd.DataFrame({"molecule_id": ["m1"] * 2, "cand_key": ["kae", "que"], "smiles": [KAE3GLC, QUE3RHA]})
    model = StubModel(lambda X: 0.3 * X[:, 5] - 0.1 * X[:, 0], lambda N: -3 + 0.01 * N[:, -1])
    ref = compute(spectra, pairs, model, all_features=True)
    # peak order
    s2 = spectra.copy()
    s2.at[0, "ms2_mzs"] = list(reversed(spectra.at[0, "ms2_mzs"]))
    s2.at[0, "ms2_normalized_intensities"] = list(reversed(spectra.at[0, "ms2_normalized_intensities"]))
    pd.testing.assert_frame_equal(ref, compute(s2, pairs, model, all_features=True))
    # candidate row order, and an extra label column the function must ignore
    p2 = pairs.iloc[::-1].assign(is_true=[True, False])
    got = compute(spectra, p2, model, all_features=True).sort_index()
    pd.testing.assert_frame_equal(ref.sort_index(), got)


def test_empty_and_unknown_inputs():
    pairs = pd.DataFrame({"molecule_id": ["m1"], "cand_key": ["a"], "smiles": [KAE3GLC]})
    for sp in (_spectra([], []), _spectra([200.0], [1.0], adduct="[M+2H]2+"), _spectra([200.0], [1.0], ce=())):
        f = compute(sp, pairs, StubModel())
        assert f.shape == (1, len(FEATURE_NAMES))
    f = compute(_spectra([], []), pairs, StubModel())
    assert f.isna().all().all()
    f = compute(_spectra([200.0], [1.0]).assign(molecule_id="other"), pairs, StubModel())
    assert f.isna().all().all()


def test_instrument_class():
    assert sl.instrument_class("timsTOF") == 0
    assert sl.instrument_class("LC-ESI-QTOF") == 1
    assert sl.instrument_class("Orbitrap") == 2 and sl.instrument_class("ESI-QFT") == 2
    assert sl.instrument_class("LC-ESI-QQ") == 3 and sl.instrument_class(None) == 3


@pytest.mark.parametrize("adduct", list(sl.ADDUCT_CLASS))
def test_every_test_adduct_has_carriers(adduct):
    spec = sl.prepare([{"adduct": adduct, "precursor_mz": 450.0, "ms2_mzs": [100.0, 200.0],
                        "ms2_normalized_intensities": [1.0, 0.5], "collision_energy_ev": [20.0],
                        "instrument_type": "timsTOF"}])
    assert len(spec) == 1 and len(sl.CARRIERS[spec[0].adduct_class]) >= 1
