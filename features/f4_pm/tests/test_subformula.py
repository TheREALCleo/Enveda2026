import numpy as np
import pytest

from features.common import chem
from features.common.chem import DEFAULT_TOL as TOL
from features.f4_pm import subformula as sf
from features.f4_pm.tests.helpers import QUERCETIN, QUERCETIN_FRAGS, ion_mz


def _grid(formula, adduct):
    ad = chem.parse_adduct(adduct)
    return sf.grid_for(ad.ion_composition(chem.parse_formula(formula)), ad.charge)


def _win(mz):
    return np.array([TOL.fragment_window(m) for m in mz])


def test_true_subformulas_are_explained_exactly():
    mz = np.array([ion_mz(f) for f, _ in QUERCETIN_FRAGS])
    grid = _grid(QUERCETIN, "[M+H]+")
    a = sf.assign(grid, mz, _win(mz))
    assert a.explained.all()
    assert np.abs(a.resid).max() < 1e-9
    got = [sf.fragment_formula(grid, r, h) for r, h in zip(a.row, a.h)]
    assert got == [sf.hill(chem.parse_formula(f)) for f, _ in QUERCETIN_FRAGS]
    assert (a.tier == sf.TIER_EE_SENSIBLE).all()


def test_wrong_formula_cannot_explain_a_fifteen_carbon_fragment():
    mz = np.array([ion_mz(f) for f, _ in QUERCETIN_FRAGS])
    a = sf.assign(_grid("C14H14O8", "[M+H]+"), mz, _win(mz))
    assert not a.explained[0]            # C15H9O6+ needs 15 carbons
    assert a.explained[3]                # C7H5O4+ is a sub-formula of both


def test_grid_size_is_heavy_atoms_only():
    grid = _grid("C55H90O25", "[M+H]+")
    assert grid.size == 56 * 26
    assert grid.n_h == 91


def test_hydrogen_valence_bound():
    grid = _grid("C2H6O", "[M+H]+")       # ion C2H7O+
    ok = np.array([ion_mz("CH5O")])       # protonated methanol, RDBE -0.5: allowed
    bad = np.array([ion_mz("CH7O")])      # RDBE -1.5: impossible, although H is available
    assert sf.explained_only(grid, ok, _win(ok))[0]
    assert not sf.explained_only(grid, bad, _win(bad))[0]


def test_anion_bound_is_stricter():
    grid = _grid("C2H6O2", "[M-H]-")      # ion C2H5O2-
    ok = np.array([ion_mz("CH3O", -1)])   # methoxide, RDBE 0.5
    bad = np.array([ion_mz("CH5O", -1)])  # RDBE -0.5: not an anion
    assert sf.explained_only(grid, ok, _win(ok))[0]
    assert not sf.explained_only(grid, bad, _win(bad))[0]


def test_even_electron_preferred_and_radical_flagged():
    grid = _grid(QUERCETIN, "[M+H]+")
    radical = np.array([ion_mz("C14H8O7")])           # M+H minus CH3: integer RDBE
    a = sf.assign(grid, radical, _win(radical))
    assert a.tier[0] == sf.TIER_OE
    assert a.rdbe[0] == pytest.approx(11.0)


def test_sodium_adduct_fragments_with_and_without_sodium():
    grid = _grid("C6H12O6", "[M+Na]+")
    mz = np.array([ion_mz("C6H10O5Na"), ion_mz("C6H11O5")])
    a = sf.assign(grid, mz, _win(mz))
    assert a.explained.all()
    assert (a.tier <= sf.TIER_EE_OTHER).all()         # both even-electron
    assert grid.total_rdbe == pytest.approx(0.5)      # C6H12O6Na+: sodium counts as monovalent


def test_loss_rules():
    assert sf.sensible_loss({"H": 2, "O": 1})
    assert sf.sensible_loss({"C": 1, "O": 2})
    assert sf.sensible_loss({})
    assert not sf.sensible_loss({"C": 2, "O": 1})     # C2O, SIRIUS implausible list
    assert not sf.sensible_loss({"C": 3})             # carbon only
    assert not sf.sensible_loss({"N": 2})             # nitrogen only
    assert not sf.sensible_loss({"C": 1, "H": 3})     # radical
    assert not sf.sensible_loss({"H": 4, "O": 2})     # two waters: RDBE -1 as one composition


def test_need_classes():
    grid = _grid("C7H7NO2S", "[M+H]+")
    mz = np.array([ion_mz("C6H5O2S"), ion_mz("C6H6N")])
    a = sf.assign(grid, mz, _win(mz))
    assert a.explained.all()
    assert a.need["sp"][0] and not a.need["n"][0]
    assert a.need["n"][1] and not a.need["sp"][1]
    assert a.need["hetero"].all()


def test_impossible_ion_gives_no_grid():
    assert _grid("C10H20", "[M-H2O+H]+") is None
    a = sf.assign(None, np.array([100.0]), np.array([0.003]))
    assert not a.explained.any()


def test_peak_order_does_not_matter():
    rng = np.random.default_rng(0)
    mz = np.array([ion_mz(f) for f, _ in QUERCETIN_FRAGS] + [121.0284, 99.5])
    grid = _grid(QUERCETIN, "[M+H]+")
    a = sf.assign(grid, mz, _win(mz))
    perm = rng.permutation(len(mz))
    b = sf.assign(grid, mz[perm], _win(mz[perm]))
    assert (a.tier[perm] == b.tier).all()
    assert np.allclose(a.resid[perm], b.resid, equal_nan=True)


def test_empty_input():
    a = sf.assign(_grid(QUERCETIN, "[M+H]+"), np.zeros(0), np.zeros(0))
    assert a.tier.size == 0
