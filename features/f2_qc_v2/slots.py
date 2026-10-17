"""Slots: the ions one candidate predicts for one spectrum, and whether each is observed.

A slot is (side of a depth-1 event, hydrogen shift h, secondary water loss sec, charge carrier). Its m/z is

    side mass + h * m(H) + carrier - sec * m(H2O)

with |h| <= bonds cut (1 for an acyclic bond, 2 for a ring opening, as in F3-cf), sec = 1 only for a side with an O-H
group, and carriers as F3-cf assigns them: the proton in positive mode (ammonium adducts included), the retained metal
or the proton for sodium and potassium adducts (metal only on a side with a heteroatom), minus a proton in negative mode
(only on a side with a heteroatom). Slots below MIN_MZ or at or above precursor m/z - 0.5 Da are not observable and
are dropped.

A slot is observed (y = 1) when a peak of the spectrum, read with preset f01 (1 % of base peak), lies within the
fragment window of the shared tolerance (10 ppm, 3 mDa floor) of the slot's m/z.

Two column sets describe a slot:

    CHEM_COLS   the side's chemistry (events.SIDE_COLS) and how the ion forms (h, sec, carrier, adduct class,
                instrument class). They do not depend on the spectrum, so they are computed once per candidate and
                adduct class ("templates").
    NULL_COLS   where the ion falls and how the spectrum looks there: ring opening or not, mass fraction, h, sec,
                carrier, adduct class, collision energy, instrument class, number of used peaks, local peak density
                (peaks within 10 Da, not counting those within 0.5 Da, so the target itself is never an input), m/z.

SLOT_COLS is their union, the layout of training slot tables.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from features.common import chem
from features.common.chem import DEFAULT_TOL, MassTol
from features.common.spectrum import ce_values, clean_peaks
from features.f2_qc_v2.events import SIDE_COLS, Events

PRESET = "f01"
PRECURSOR_MARGIN = 0.5
MIN_MZ = 50.0
DENSITY_DA = 10.0
DENSITY_GAP_DA = 0.5
_H = chem.MONO["H"]
_H2O = chem.formula_mass("H2O")
_P = chem.PROTON
_NA = chem.MONO["Na"] - chem.ELECTRON
_K = chem.MONO["K"] - chem.ELECTRON

CARRIER_MASS = np.array([_P, _NA, _K, -_P])              # carrier code -> mass
ADDUCT_CLASS = {"[M+H]+": 0, "[M+NH4]+": 1, "[M-H2O+H]+": 2, "[M-2H2O+H]+": 2, "[M+Na]+": 3, "[M+K]+": 4,
                "[M-H]-": 5, "[M-H2O-H]-": 6, "[M+CH2O2-H]-": 7, "[M+Cl]-": 7}
CARRIERS = {0: (0,), 1: (0,), 2: (0,), 3: (1, 0), 4: (2, 0), 5: (3,), 6: (3,), 7: (3,)}

FORM_COLS = ("h", "sec", "carrier", "adduct_class", "instr")
CHEM_COLS = SIDE_COLS + FORM_COLS
ACQ_COLS = ("ce", "n_peaks", "density", "mz")
SLOT_COLS = CHEM_COLS + ACQ_COLS
NULL_COLS = ("ev_etype", "p_mfrac", "h", "sec", "carrier", "adduct_class", "ce", "instr", "n_peaks", "density", "mz")
CHEM_IDX = [SLOT_COLS.index(c) for c in CHEM_COLS]
NULL_IDX = [SLOT_COLS.index(c) for c in NULL_COLS]


def instrument_class(instrument_type) -> int:
    """0 timsTOF, 1 other (Q)TOF, 2 Orbitrap / FT, 3 low resolution or unknown (not used for learning)."""
    s = str(instrument_type or "").lower()
    if "tims" in s:
        return 0
    if any(k in s for k in ("orbitrap", "exactive", "ft", "qeh")):
        return 2
    if any(k in s for k in ("tof", "maxis", "impact", "synapt")):
        return 1
    return 3


@dataclass
class Spec:
    mz: np.ndarray             # f01 peaks below precursor - 0.5 Da, ascending
    inten: np.ndarray
    precursor: float
    adduct_class: int
    ce: float                  # NaN when merged or unknown
    instr: int


def prepare(rows, instr_override: int | None = None) -> list[Spec]:
    """Usable spectra of one molecule (an iterable of records with test-schema fields).

    A merged spectrum (several collision energies) is skipped when single-energy spectra of the same adduct cover all
    of its energies (F1's rule, as F3-cf applies it); otherwise it is used with ce = NaN.
    """
    raw = []
    for r in rows:
        add = str(_get(r, "adduct") or "")
        if add not in ADDUCT_CLASS:
            continue
        try:
            prec = float(_get(r, "precursor_mz"))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(prec):
            continue
        mzs, its = _get(r, "ms2_mzs"), _get(r, "ms2_normalized_intensities")
        try:
            mz, it = clean_peaks(mzs if mzs is not None else [], its if its is not None else [], prec, PRESET)
        except Exception:
            continue
        keep = mz < prec - PRECURSOR_MARGIN
        mz, it = mz[keep], it[keep]
        if mz.size == 0:
            continue
        ce = ce_values(_get(r, "collision_energy_ev"))
        instr = instr_override if instr_override is not None else instrument_class(_get(r, "instrument_type"))
        raw.append((mz, it, prec, add, ce, instr))
    singles: dict[str, set] = {}
    for _, _, _, add, ce, _ in raw:
        if len(ce) == 1:
            singles.setdefault(add, set()).add(float(ce[0]))
    out = []
    for mz, it, prec, add, ce, instr in raw:
        if len(ce) > 1 and set(map(float, ce)) <= singles.get(add, set()):
            continue
        out.append(Spec(mz, it, prec, ADDUCT_CLASS[add], float(ce[0]) if len(ce) == 1 else np.nan, int(instr)))
    return out


def _get(r, name):
    if isinstance(r, dict):
        return r.get(name)
    return getattr(r, name, None)


@dataclass
class Templates:
    """Every slot of one candidate for one adduct class and instrument class, before any spectrum is seen."""
    side: np.ndarray           # int32 row of Events.X
    mz: np.ndarray             # float64
    Xchem: np.ndarray          # float32 [n, len(CHEM_COLS)]


def templates(ev: Events, adduct_class: int, instr: int) -> Templates:
    n_side = 2 * ev.n_events
    if n_side == 0:
        return Templates(np.zeros(0, np.int32), np.zeros(0), np.zeros((0, len(CHEM_COLS)), np.float32))
    rows = np.arange(n_side, dtype=np.int32)
    nb = ev.nb.astype(np.int64)
    parts = []
    for hh in (-2, -1, 0, 1, 2):
        ok_h = np.abs(hh) <= nb
        for sec in (0, 1):
            ok = ok_h & (ev.n_oh >= 1) if sec else ok_h
            for car in CARRIERS[adduct_class]:
                okc = ok & (ev.n_het >= 1) if car in (1, 2, 3) else ok
                sel = rows[okc]
                parts.append((sel, hh, sec, car))
    side = np.concatenate([p[0] for p in parts])
    h = np.concatenate([np.full(len(p[0]), p[1], np.float32) for p in parts])
    sec = np.concatenate([np.full(len(p[0]), p[2], np.float32) for p in parts])
    car = np.concatenate([np.full(len(p[0]), p[3], np.int64) for p in parts])
    mz = ev.side_mass[side] + h * _H + CARRIER_MASS[car] - sec * _H2O
    keep = mz >= MIN_MZ
    side, h, sec, car, mz = side[keep], h[keep], sec[keep], car[keep], mz[keep]
    X = np.empty((len(mz), len(CHEM_COLS)), dtype=np.float32)
    X[:, :len(SIDE_COLS)] = ev.X[side]
    c = len(SIDE_COLS)
    X[:, c] = h
    X[:, c + 1] = sec
    X[:, c + 2] = car
    X[:, c + 3] = adduct_class
    X[:, c + 4] = instr
    return Templates(side.astype(np.int32), mz, X)


@dataclass
class Observed:
    keep: np.ndarray           # bool over templates: inside the spectrum's observable range
    mz: np.ndarray             # kept slots' m/z
    y: np.ndarray              # bool
    inten: np.ndarray          # float32, strongest matched peak (0 when unobserved)
    peak: np.ndarray           # int32, its index (-1 when unobserved)
    Xacq: np.ndarray           # float32 [n, len(ACQ_COLS)]


def observe(t: Templates, sp: Spec, tol: MassTol = DEFAULT_TOL) -> Observed:
    keep = t.mz < sp.precursor - PRECURSOR_MARGIN
    mz = t.mz[keep]
    win = np.maximum(tol.fragment_abs, mz * tol.fragment_ppm * 1e-6)
    lo = np.searchsorted(sp.mz, mz - win, side="left")
    hi = np.searchsorted(sp.mz, mz + win, side="right")
    y = hi > lo
    inten = np.zeros(len(mz), np.float32)
    peak = np.full(len(mz), -1, np.int32)
    for i in np.nonzero(y)[0]:
        j = lo[i] + int(np.argmax(sp.inten[lo[i]:hi[i]]))
        peak[i] = j
        inten[i] = sp.inten[j]
    n_far = np.searchsorted(sp.mz, mz + DENSITY_DA, side="right") - np.searchsorted(sp.mz, mz - DENSITY_DA, side="left")
    n_near = (np.searchsorted(sp.mz, mz + DENSITY_GAP_DA, side="right")
              - np.searchsorted(sp.mz, mz - DENSITY_GAP_DA, side="left"))
    Xa = np.empty((len(mz), len(ACQ_COLS)), dtype=np.float32)
    Xa[:, 0] = sp.ce
    Xa[:, 1] = len(sp.mz)
    Xa[:, 2] = n_far - n_near
    Xa[:, 3] = mz
    return Observed(keep, mz, y, inten, peak, Xa)


@dataclass
class Slots:
    """Observable slots of one candidate for one spectrum (training-table layout)."""
    side: np.ndarray
    mz: np.ndarray
    X: np.ndarray              # float32 [n, len(SLOT_COLS)]
    y: np.ndarray
    inten: np.ndarray
    peak: np.ndarray


def expand(ev: Events, sp: Spec, tol: MassTol = DEFAULT_TOL) -> Slots:
    """templates + observe in one call, with the full SLOT_COLS row per slot (used for training tables and tests)."""
    t = templates(ev, sp.adduct_class, sp.instr)
    o = observe(t, sp, tol)
    X = np.concatenate([t.Xchem[o.keep], o.Xacq], axis=1) if len(o.mz) else np.zeros((0, len(SLOT_COLS)), np.float32)
    return Slots(t.side[o.keep], o.mz, X, o.y, o.inten, o.peak)


_NULL_FROM = [("chem", CHEM_COLS.index(c)) if c in CHEM_COLS else ("acq", ACQ_COLS.index(c)) for c in NULL_COLS]


def null_matrix(Xchem: np.ndarray, Xacq: np.ndarray) -> np.ndarray:
    """NULL_COLS rows from kept template rows and their acquisition columns."""
    out = np.empty((len(Xacq), len(NULL_COLS)), dtype=np.float32)
    for j, (src, i) in enumerate(_NULL_FROM):
        out[:, j] = Xchem[:, i] if src == "chem" else Xacq[:, i]
    return out
