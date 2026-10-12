"""Dictionary-driven detectors: neutral losses from an anchor and diagnostic ions.

Everything here works on the detector view of a spectrum (peaks.SpecView.mz /
.it): >= 1% of base peak, >= 50 raw counts, 13C satellites removed.

Fragment-to-fragment differences are deliberately not part of the loss
strength. On the 400-molecule sample they fire 3-10 times more often than the
anchor route with lift close to 1 (NH3: 9.6 from an anchor, 1.8 between
fragments), because two sibling fragments often differ by a common formula
without one having lost it from the other.
"""
from __future__ import annotations

import numpy as np

from features.common import chem
from features.f2_qc.peaks import LABILE_ADDUCT_LOSS, MIN_PRODUCT_MZ, SpecView

MIN_ION_MZ = 20.0        # lowest m/z seen in the sample's acquisitions
PRECURSOR_GUARD = 1.5    # a fragment or diagnostic ion must sit this far below the precursor


def windows(targets: np.ndarray, tol: chem.MassTol) -> np.ndarray:
    """Vector form of MassTol.fragment_window."""
    return np.maximum(tol.fragment_abs, np.abs(targets) * tol.fragment_ppm * 1e-6)


def window_max_many(mz: np.ndarray, it: np.ndarray, targets: np.ndarray, tol: chem.MassTol) -> np.ndarray:
    """Largest intensity within the fragment window of each target; 0.0 where no peak."""
    out = np.zeros(targets.shape, dtype=np.float64)
    if mz.size == 0 or targets.size == 0:
        return out
    half = windows(targets, tol)
    lo = np.searchsorted(mz, targets - half, side="left")
    hi = np.searchsorted(mz, targets + half, side="right")
    for k in np.nonzero(hi > lo)[0]:
        out[k] = it[lo[k]:hi[k]].max()
    return out


def loss_intensities(view: SpecView, masses: np.ndarray, formulas: list, tol: chem.MassTol) -> np.ndarray:
    """Per loss: largest relative intensity of the product ion from any anchor.

    For each anchor a (the precursor m/z, and the (de)protonated molecule for
    ammonium, formate and chloride adducts) the product is looked for at
    a - loss within the fragment window. The adduct's own leaving group (NH3
    from [M+NH4]+, CH2O2 from [M+CH2O2-H]-, HCl from [M+Cl]-) is not counted
    from the precursor anchor. NaN marks a loss this spectrum could not show:
    product below MIN_PRODUCT_MZ for every anchor, or no usable peaks.
    """
    out = np.full(masses.size, np.nan)
    if not view.usable:
        return out
    labile = LABILE_ADDUCT_LOSS.get(view.adduct)
    for a, kind in view.anchors:
        targets = a - masses
        ok = targets >= MIN_PRODUCT_MZ
        if kind == "precursor" and labile is not None:
            ok &= np.array([f != labile for f in formulas])
        if not ok.any():
            continue
        v = window_max_many(view.mz, view.it, targets[ok], tol)
        cur = out[ok]
        out[ok] = np.where(np.isnan(cur), v, np.maximum(cur, v))
    return out


def ion_intensities(view: SpecView, ion_mz: np.ndarray, ion_sign: np.ndarray, tol: chem.MassTol,
                    skip_mz: float = float("nan")) -> np.ndarray:
    """Per diagnostic ion: largest relative intensity within the fragment window.

    NaN when the spectrum could not show the ion: other polarity, ion m/z above
    precursor - 1.5 Da or below 20, no usable peaks, or the ion is the adduct's
    own counter-ion (skip_mz).
    """
    out = np.full(ion_mz.size, np.nan)
    if not view.usable or view.sign == 0:
        return out
    ok = (ion_sign == view.sign) & (ion_mz >= MIN_ION_MZ) & (ion_mz <= view.precursor_mz - PRECURSOR_GUARD)
    if np.isfinite(skip_mz):
        ok &= np.abs(ion_mz - skip_mz) >= 0.01
    if ok.any():
        out[ok] = window_max_many(view.mz, view.it, ion_mz[ok], tol)
    return out


def pool_strength(per_spectrum: np.ndarray, n_detectors: int) -> np.ndarray:
    """Pool a (n_spectra, n_detectors) intensity matrix into one strength per detector.

    strength = sqrt(max over spectra of the relative intensity), in [0, 1]:
    1% -> 0.10, 10% -> 0.32, 100% -> 1. NaN only when every spectrum is NaN.
    """
    if per_spectrum.size == 0:
        return np.full(n_detectors, np.nan)
    allnan = np.isnan(per_spectrum).all(axis=0)
    best = np.max(np.where(np.isnan(per_spectrum), -1.0, per_spectrum), axis=0)
    out = np.sqrt(np.clip(best, 0.0, 1.0))
    out[allnan] = np.nan
    return out


def fragments_below(view: SpecView, guard: float = PRECURSOR_GUARD, floor: float = 0.0):
    """Detector-view peaks at least `guard` below the lowest anchor, optionally above a floor."""
    if not view.usable:
        return view.mz[:0], view.it[:0]
    lowest = min(a for a, _ in view.anchors)
    keep = view.mz < lowest - guard
    if floor > 0:
        keep &= view.it >= floor
    return view.mz[keep], view.it[keep]


def strongest(mz: np.ndarray, it: np.ndarray, n: int):
    """The n most intense peaks, returned sorted by m/z."""
    if mz.size <= n:
        return mz, it
    idx = np.sort(np.argsort(-it, kind="stable")[:n])
    return mz[idx], it[idx]
