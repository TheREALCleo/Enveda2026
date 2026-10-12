"""Per-spectrum peak views shared by every F2 detector.

Two views of one spectrum:

* ``raw``: ``clean_peaks(..., 'raw')``; used only by the isotope features,
  which need the weak M+1 / M+2 satellites.
* ``det`` (detector view): ``clean_peaks(..., 'f01')`` (>= 1% of base peak),
  then an absolute floor of ``MIN_COUNTS`` (200) raw counts when
  ``base_peak_intensity`` is known, then removal of peaks above
  precursor + 0.5 Da and of 13C satellites.

Why the floors: on the 400-molecule sample the region 0.3-0.9 Da above the
precursor (where nothing real can sit) holds 3.3-3.6 peaks per Da per
spectrum at no floor, 0.24-0.69 at 0.1% and 0.004-0.022 at 1%. A detector
window is about 6 mDa wide, so 1% keeps the chance hit of one test near 1e-4.
Raw counts are quantised near 9 per ion event, and mass error grows as counts
fall (median absolute deviation 0.24 mDa above 1e5 counts, 0.6 at 1,000-3,000,
1.2-1.4 below 500, m/z <= 300), hence the absolute floor.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from features.common import chem
from features.common.spectrum import ce_values, clean_peaks

DET_PRESET = "f01"
MIN_COUNTS = 200.0           # raw counts; about twenty ion events
C13 = 1.0033548378           # 13C - 12C
CL37 = 1.99704991            # 37Cl - 35Cl
BR81 = 1.9979535             # 81Br - 79Br
S34 = 1.9957959              # 34S - 32S
MIN_PRODUCT_MZ = 40.0        # a loss whose product would fall below this is unobservable
# upper bound of a natural (M+1)/M ratio: an all-carbon ion, 1.0816% per 12 Da, plus slack
ISO_MAX_SLOPE = 0.010816 / 12.0 * 1.5
ISO_MAX_OFFSET = 0.02

# adduct -> neutral formula that leaves to give the (de)protonated molecule
LABILE_ADDUCT_LOSS = {"[M+NH4]+": "H3N", "[M+CH2O2-H]-": "CH2O2", "[M+Cl]-": "HCl"}
# adduct -> formula of the counter-ion that can appear as a fragment, with its charge sign
ADDUCT_COUNTER_ION = {"[M+Na]+": ("Na", 1), "[M+K]+": ("K", 1), "[M+Cl]-": ("Cl", -1),
                      "[M+CH2O2-H]-": ("CHO2", -1)}


def ion_mz_of(formula: str, sign: int) -> float:
    """m/z of a singly charged ion with this elemental composition."""
    return chem.formula_mass(formula) - sign * chem.ELECTRON


def window_max(mz: np.ndarray, it: np.ndarray, target: float, half_width: float) -> float:
    """Largest intensity within target +- half_width; 0.0 when no peak is there."""
    lo = np.searchsorted(mz, target - half_width, side="left")
    hi = np.searchsorted(mz, target + half_width, side="right")
    return float(it[lo:hi].max()) if hi > lo else 0.0


def window_argmax(mz: np.ndarray, it: np.ndarray, target: float, half_width: float) -> int:
    """Index of the most intense peak within target +- half_width; -1 when none."""
    lo = np.searchsorted(mz, target - half_width, side="left")
    hi = np.searchsorted(mz, target + half_width, side="right")
    return int(lo + np.argmax(it[lo:hi])) if hi > lo else -1


def c13_satellites(mz: np.ndarray, it: np.ndarray, tol: chem.MassTol) -> np.ndarray:
    """Boolean mask of peaks that are the 13C satellite of a peak 1.00335 below.

    A peak is a satellite when a peak sits 1.00335 Da below it (within the
    fragment window) and its intensity is at most
    (ISO_MAX_SLOPE * m/z + ISO_MAX_OFFSET) times that peak, which is 1.5 times
    the ratio of an all-carbon ion of that mass plus 0.02.
    """
    sat = np.zeros(mz.size, dtype=bool)
    if mz.size < 2:
        return sat
    for j in range(1, mz.size):
        w = tol.fragment_window(mz[j])
        lo = np.searchsorted(mz, mz[j] - C13 - w, side="left")
        hi = np.searchsorted(mz, mz[j] - C13 + w, side="right")
        if hi > lo:
            parent = it[lo:hi].max()
            if it[j] <= parent * (ISO_MAX_SLOPE * mz[j] + ISO_MAX_OFFSET):
                sat[j] = True
    return sat


@dataclass
class SpecView:
    precursor_mz: float
    adduct: str
    sign: int                       # +1, -1, or 0 when unknown
    ce: np.ndarray                  # collision energies, eV (may be empty)
    bpi: float                      # raw base-peak counts (NaN when unknown)
    raw_mz: np.ndarray
    raw_it: np.ndarray
    mz: np.ndarray                  # detector view
    it: np.ndarray
    f_mz: np.ndarray                # detector view before 13C-satellite removal
    f_it: np.ndarray
    anchors: list = field(default_factory=list)   # [(m/z, 'precursor' | 'deadduct')]

    @property
    def usable(self) -> bool:
        return self.mz.size > 0 and np.isfinite(self.precursor_mz)

    @property
    def single_ce(self) -> float:
        return float(self.ce[0]) if self.ce.size == 1 else float("nan")


def _sign(ionization_mode, adduct) -> int:
    mode = str(ionization_mode).strip().lower() if ionization_mode is not None else ""
    if mode.startswith("pos"):
        return 1
    if mode.startswith("neg"):
        return -1
    try:
        return 1 if chem.parse_adduct(str(adduct)).charge > 0 else -1
    except (ValueError, TypeError):
        return 0


def make_view(mzs, intensities, precursor_mz, adduct, ionization_mode, collision_energy_ev,
              base_peak_intensity, tol: chem.MassTol) -> SpecView:
    """Build both views of one spectrum. Never raises on empty or odd input."""
    try:
        pmz = float(precursor_mz)
    except (TypeError, ValueError):
        pmz = float("nan")
    try:
        bpi = float(base_peak_intensity)
    except (TypeError, ValueError):
        bpi = float("nan")
    if mzs is None or intensities is None:
        mzs, intensities = [], []
    adduct = "" if adduct is None else str(adduct).strip()
    sign = _sign(ionization_mode, adduct)
    try:
        ce = ce_values(collision_energy_ev)
    except (TypeError, ValueError):
        ce = np.zeros(0)

    raw_mz, raw_it = clean_peaks(mzs, intensities, pmz, "raw")
    mz, it = clean_peaks(mzs, intensities, pmz, DET_PRESET)
    if mz.size:
        keep = np.ones(mz.size, dtype=bool)
        if np.isfinite(bpi) and bpi > 0:
            keep &= it * bpi >= MIN_COUNTS
        if np.isfinite(pmz):
            keep &= mz <= pmz + 0.5
        mz, it = mz[keep], it[keep]
    f_mz, f_it = mz, it
    if mz.size:
        sat = c13_satellites(mz, it, tol)
        mz, it = mz[~sat], it[~sat]

    anchors = []
    if np.isfinite(pmz):
        anchors.append((pmz, "precursor"))
        if adduct in LABILE_ADDUCT_LOSS:
            anchors.append((pmz - chem.formula_mass(LABILE_ADDUCT_LOSS[adduct]), "deadduct"))
    return SpecView(pmz, adduct, sign, ce, bpi, raw_mz, raw_it, mz, it, f_mz, f_it, anchors)


def views_of(sub, tol: chem.MassTol) -> list:
    """SpecViews for the rows of one molecule's sub-frame (test schema)."""
    cols = sub.columns
    get = lambda name: sub[name].tolist() if name in cols else [None] * len(sub)
    out = []
    for args in zip(get("ms2_mzs"), get("ms2_normalized_intensities"), get("precursor_mz"),
                    get("adduct"), get("ionization_mode"), get("collision_energy_ev"),
                    get("base_peak_intensity")):
        out.append(make_view(*args, tol))
    return out
