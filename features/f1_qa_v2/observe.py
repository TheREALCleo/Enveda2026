"""Query side: the molecule's spectra with their acquisition condition, and what each event shows in them.

A spectrum is read with clean_peaks preset 'f01' (>= 1% of base peak). Fragment peaks are those below
precursor m/z - 0.5 Da. Ion setup (carriers, in-source water losses) is F3-cf's `ion_setup`, so both
families agree on what a fragment ion is:

    pos    proton carrier ([M+H]+, [M+NH4]+, [M-H2O+H]+, [M-2H2O+H]+, other positive adducts)
    metal  Na+ or K+ retained (piece needs a heteroatom), or proton for [M+Na]+ / [M+K]+
    neg    minus proton (piece needs a heteroatom)

CONDITION of a spectrum = (energy band, ion class): band 'low' (< 30 eV), 'mid' (30 to < 50), 'high'
(>= 50), 'merged' (several energies listed), with 'mid' when the energy is missing (never in the test);
12 conditions in all.

A merged spectrum is skipped when single-energy spectra of the same adduct cover all its energies (F1 and
F3-cf: it is their sum).

OUTCOME of an event in a spectrum: 0 if neither piece matches a fragment peak, 1 if the strongest match is
below 10% of base peak, 2 if it is 10% or more. A piece matches a peak when
|m/z - (m_piece + h*m_H + carrier - w*m_H2O)| <= tol.fragment_window(m/z), with |h| <= bonds cut
(1 acyclic, 2 ring opening), w in 0..min(in-source waters, O-H groups of the piece).

SURVIVAL of a spectrum: intensity of peaks within the precursor window (tol.precursor_ppm, at least the
fragment window) over the intensity of all peaks at or below precursor m/z + that window, preset 'f01'.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from features.common import chem
from features.common.chem import DEFAULT_TOL, MassTol
from features.common.spectrum import ce_values, clean_peaks
from features.f3_cf.compute import ion_setup

PRESET = "f01"
PRECURSOR_MARGIN = 0.5
STRONG = 0.10
BANDS = ("low", "mid", "high", "merged")
CLASSES = ("pos", "metal", "neg")
N_COND = len(BANDS) * len(CLASSES)
_H = chem.MONO["H"]
_H2O = chem.formula_mass("H2O")


def band_of(ce) -> str:
    ce = np.asarray(ce, dtype=np.float64)
    if ce.size > 1:
        return "merged"
    if ce.size == 0 or not math.isfinite(float(ce[0])):
        return "mid"
    e = float(ce[0])
    return "low" if e < 30 else ("mid" if e < 50 else "high")


def cond_index(band: str, cls: str) -> int:
    return BANDS.index(band) * len(CLASSES) + CLASSES.index(cls)


@dataclass
class Spec:
    mz: np.ndarray            # fragment peaks, ascending
    inten: np.ndarray         # relative to base peak (over all peaks incl. precursor)
    precursor: float
    cls: str
    carriers: tuple           # ((mass, metal retained), ...)
    free_w: int
    cond: int
    ce: float                 # mean energy (NaN if unknown)
    survival: float           # NaN when undefined
    adduct: str


def spec_from_row(mzs, ints, precursor_mz, adduct, mode, ce_ev, tol: MassTol = DEFAULT_TOL) -> Spec | None:
    setup = ion_setup(adduct, mode)
    if setup is None:
        return None
    try:
        prec = float(precursor_mz)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(prec):
        return None
    try:
        mz, it = clean_peaks(mzs if mzs is not None else [], ints if ints is not None else [], prec, PRESET)
    except Exception:
        return None
    if mz.size == 0:
        return None
    pw = max(tol.fragment_window(prec), prec * tol.precursor_ppm * 1e-6)
    in_prec = np.abs(mz - prec) <= pw
    body = mz <= prec + pw
    tot = float(it[body].sum())
    survival = float(it[in_prec].sum()) / tot if tot > 0 else np.nan
    keep = mz < prec - PRECURSOR_MARGIN
    ce = ce_values(ce_ev)
    cls, carriers, free_w = setup
    return Spec(mz[keep], it[keep], prec, cls, carriers, free_w, cond_index(band_of(ce), cls),
                float(np.mean(ce)) if ce.size else np.nan, survival, str(adduct))


def prepare(sub: pd.DataFrame, tol: MassTol = DEFAULT_TOL) -> list[Spec]:
    """Used spectra of one molecule (test-schema rows), in row order, merged-covered spectra dropped."""
    rows = []
    for r in sub.itertuples(index=False):
        ce = ce_values(getattr(r, "collision_energy_ev", None))
        sp = spec_from_row(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz, getattr(r, "adduct", None),
                           getattr(r, "ionization_mode", None), getattr(r, "collision_energy_ev", None), tol)
        if sp is not None:
            rows.append((sp, ce))
    singles: dict[str, set] = {}
    for sp, ce in rows:
        if len(ce) == 1:
            singles.setdefault(sp.adduct, set()).add(float(ce[0]))
    return [sp for sp, ce in rows if not (len(ce) > 1 and set(map(float, ce)) <= singles.get(sp.adduct, set()))]


def outcomes(ev, sp: Spec, tol: MassTol = DEFAULT_TOL):
    """(outcome int8 per event, best matched intensity per event) of a candidate's events in one spectrum."""
    n = ev.n
    out_i = np.zeros(n, dtype=np.float64)
    if n == 0 or sp.mz.size == 0:
        return np.zeros(n, dtype=np.int8), out_i
    masses, eidx = [], []
    for piece_m, oh, het in ((ev.m_a, ev.oh_a, ev.het_a), (ev.m_b, ev.oh_b, ev.het_b)):
        for carrier, metal in sp.carriers:
            ok = np.ones(n, dtype=bool)
            if sp.cls == "neg" or metal:
                ok &= het >= 1
            for w in range(sp.free_w + 1):
                okw = ok & (oh >= w)
                for h in (-2, -1, 0, 1, 2):
                    okh = okw & (np.abs(h) <= ev.nb)
                    idx = np.flatnonzero(okh)
                    if idx.size:
                        masses.append(piece_m[idx] + h * _H + carrier - w * _H2O)
                        eidx.append(idx)
    if not masses:
        return np.zeros(n, dtype=np.int8), out_i
    t = np.concatenate(masses)
    e = np.concatenate(eidx)
    win = np.maximum(tol.fragment_abs, t * tol.fragment_ppm * 1e-6)
    lo = np.searchsorted(sp.mz, t - win, side="left")
    hi = np.searchsorted(sp.mz, t + win, side="right")
    hit = np.flatnonzero(hi > lo)
    if hit.size:
        # usually one peak per window: take the strongest in the window
        best = np.array([sp.inten[a:b].max() for a, b in zip(lo[hit], hi[hit])])
        np.maximum.at(out_i, e[hit], best)
    oc = np.where(out_i <= 0, 0, np.where(out_i < STRONG, 1, 2)).astype(np.int8)
    return oc, out_i
