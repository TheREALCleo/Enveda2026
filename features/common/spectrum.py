"""Shared peak cleaning so every feature family sees the same peaks.

A feature declares which preset it reads in its ledger entry. Presets differ
only in the relative-intensity floor; all of them apply the organizers' test
cleaning rule (drop peaks above precursor m/z + 2 Da) so that training
spectra from other sources are cut the same way as the hidden test.
"""
from __future__ import annotations

import numpy as np

PRECURSOR_CEILING_DA = 2.0  # organizer test cleaning, data.md

# preset name -> relative-intensity floor (fraction of base peak)
PRESETS = {"raw": 0.0, "f001": 0.001, "f01": 0.01, "f05": 0.05}


def clean_peaks(mzs, intensities, precursor_mz: float, preset: str = "raw"):
    """Return (mz, intensity) sorted by m/z, base peak renormalised to 1.0.

    Drops non-finite and non-positive peaks, peaks above precursor + 2 Da, and
    peaks under the preset's floor. Either array may come back empty.
    """
    floor = PRESETS[preset]
    mz = np.asarray(mzs, dtype=np.float64)
    it = np.asarray(intensities, dtype=np.float64)
    if mz.shape != it.shape:
        raise ValueError("m/z and intensity arrays differ in length")
    keep = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz > 0)
    if np.isfinite(precursor_mz):
        keep &= mz <= precursor_mz + PRECURSOR_CEILING_DA
    mz, it = mz[keep], it[keep]
    if mz.size == 0:
        return mz, it
    it = it / it.max()
    if floor > 0:
        keep = it >= floor
        mz, it = mz[keep], it[keep]
    order = np.argsort(mz, kind="stable")
    return mz[order], it[order]


def ce_values(collision_energy_ev) -> np.ndarray:
    """Collision energies in eV as a float array; empty when null or unresolved."""
    if collision_energy_ev is None:
        return np.zeros(0)
    arr = np.atleast_1d(np.asarray(collision_energy_ev, dtype=np.float64))
    return arr[np.isfinite(arr)]


def iter_molecules(spectra, id_col: str = "molecule_id"):
    """Yield (molecule_id, sub-frame) in first-appearance order."""
    for mid, sub in spectra.groupby(id_col, sort=False):
        yield mid, sub
