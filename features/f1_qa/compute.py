"""F1 (`qa_`) feature computation: one row per molecule, test columns only.

    from features.f1_qa.compute import FEATURE_NAMES, RANKER_FEATURES, compute
    table = compute(spectra)            # float32, indexed by molecule_id, columns FEATURE_NAMES
    ranker_inputs = table[RANKER_FEATURES]   # without the interface-only columns F4 reads

Nothing here reads a candidate, a library or a label. Definitions are in
specs.py (its docstring holds the shared vocabulary); this module follows them
literally. `compute(..., include_dropped=True)` also returns the columns the
ledger marks as dropped, for diagnostics.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from features.common import chem
from features.common.chem import DEFAULT_TOL, MassTol
from features.common.spec import NOT_RANKER
from features.common.spectrum import PRESETS, ce_values, clean_peaks
from features.f1_qa.specs import SPECS

ALL_NAMES = [s.name for s in SPECS]                                    # includes dropped rows
FEATURE_NAMES = [s.name for s in SPECS if s.status != "dropped"]       # every column compute returns
RANKER_FEATURES = [s.name for s in SPECS if s.status not in NOT_RANKER]  # proposed ranker inputs

POS_PRIORITY = ("[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+")
NEG_PRIORITY = ("[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-")
SERIES_PRIORITY = ("[M+H]+", "[M-H]-", "[M+NH4]+", "[M+CH2O2-H]-", "[M+Na]+", "[M-H2O+H]+",
                   "[M-2H2O+H]+", "[M-H2O-H]-", "[M+K]+", "[M+Cl]-")
DEHYDRATED = ("[M-H2O+H]+", "[M-2H2O+H]+", "[M-H2O-H]-")
HAS_FLAGS = (("qa_cmp_has_mh", "[M+H]+"), ("qa_cmp_has_mnh4", "[M+NH4]+"), ("qa_cmp_has_mna", "[M+Na]+"),
             ("qa_cmp_has_mk", "[M+K]+"), ("qa_cmp_has_mh_neg", "[M-H]-"),
             ("qa_cmp_has_mfa", "[M+CH2O2-H]-"), ("qa_cmp_has_mcl", "[M+Cl]-"))
RATIOS = (("qa_sig_logratio_na_h", "[M+Na]+", "[M+H]+"), ("qa_sig_logratio_nh4_h", "[M+NH4]+", "[M+H]+"),
          ("qa_sig_logratio_fa_mh", "[M+CH2O2-H]-", "[M-H]-"), ("qa_sig_logratio_dehyd_h", "[M-H2O+H]+", "[M+H]+"))

NOMINAL_SHRINK = 0.00045            # typical mass excess per Da; see qa_prec_parity_odd
KENDRICK_CH2 = 14.0 / chem.formula_mass("CH2")
PRECURSOR_WINDOWS = 2.0             # precursor peak = within 2 * w of precursor_mz
MAX_MATCH_PEAKS = 150               # similarity uses at most this many strongest peaks
TIC_DECAY_PER_10EV = -0.09          # median log10 change of ion current per 10 eV on the sample (301 series)
LOW_EV, MID_EV, HIGH_EV = (10.0, 25.0, 20.0), (25.0, 45.0, 40.0), (45.0, 70.0, 60.0)   # (from, to, target)
NAN = float("nan")
_EMPTY = np.zeros(0)


# ----------------------------------------------------------------------------- small numerics
def _window(mz, tol: MassTol):
    """Fragment tolerance in Da for a scalar or an array of m/z."""
    return np.maximum(tol.fragment_abs, np.asarray(mz, dtype=np.float64) * tol.fragment_ppm * 1e-6)


def _log10(x: float) -> float:
    return math.log10(x) if (x is not None and np.isfinite(x) and x > 0) else NAN


def _slope_per10(x, y) -> float:
    """Least-squares slope of y on x, times 10; NaN with fewer than two distinct finite points."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 2 or np.ptp(x) <= 0:
        return NAN
    xc = x - x.mean()
    return float((xc * (y - y.mean())).sum() / (xc * xc).sum() * 10.0)


def _top(mz, it, n=MAX_MATCH_PEAKS):
    if mz.size <= n:
        return mz, it
    keep = np.sort(np.argpartition(it, -n)[-n:])
    return mz[keep], it[keep]


def _nearest(mz_a, mz_b, win_a):
    """For each a-peak the index of the nearest b-peak within its window, else -1. mz_b sorted."""
    if mz_a.size == 0 or mz_b.size == 0:
        return np.full(mz_a.size, -1, dtype=np.int64)
    j = np.searchsorted(mz_b, mz_a)
    j0 = np.clip(j - 1, 0, mz_b.size - 1)
    j1 = np.clip(j, 0, mz_b.size - 1)
    d0, d1 = np.abs(mz_b[j0] - mz_a), np.abs(mz_b[j1] - mz_a)
    best = np.where(d1 < d0, j1, j0)
    best[np.minimum(d0, d1) > win_a] = -1
    return best


def _one_to_one(idx_b, score):
    """Keep, for every b-peak claimed by several a-peaks, the claim with the highest score."""
    a = np.flatnonzero(idx_b >= 0)
    if a.size == 0:
        return a, idx_b[a]
    order = a[np.lexsort((-score[a], idx_b[a]))]
    first = np.r_[True, idx_b[order][1:] != idx_b[order][:-1]]
    a = order[first]
    return a, idx_b[a]


def match_cosine(mz_a, it_a, mz_b, it_b, tol: MassTol = DEFAULT_TOL, shift: float = 0.0) -> float:
    """Cosine on square-root intensities with one-to-one peak matching within w.

    With shift != 0 (m/z of a minus m/z of b for the same species, usually the
    precursor difference) an unmatched a-peak may also match a b-peak at
    mz_a - shift: the modified cosine. Inputs must be sorted by m/z.
    """
    if mz_a.size == 0 or mz_b.size == 0:
        return NAN
    mz_a, it_a = _top(mz_a, it_a)
    mz_b, it_b = _top(mz_b, it_b)
    sa, sb = np.sqrt(it_a), np.sqrt(it_b)
    norm = math.sqrt(float((sa * sa).sum()) * float((sb * sb).sum()))
    if norm <= 0:
        return NAN
    win = _window(mz_a, tol)
    idx = _nearest(mz_a, mz_b, win)
    score = np.where(idx >= 0, sa * sb[np.clip(idx, 0, None)], 0.0)
    a, b = _one_to_one(idx, score)
    total = float((sa[a] * sb[b]).sum())
    if abs(shift) > float(win.max()):
        free_a = np.setdiff1d(np.arange(mz_a.size), a, assume_unique=True)
        free_b = np.setdiff1d(np.arange(mz_b.size), b, assume_unique=True)
        if free_a.size and free_b.size:
            idx2 = _nearest(mz_a[free_a] - shift, mz_b[free_b], win[free_a])
            score2 = np.where(idx2 >= 0, sa[free_a] * sb[free_b][np.clip(idx2, 0, None)], 0.0)
            a2, b2 = _one_to_one(idx2, score2)
            total += float((sa[free_a][a2] * sb[free_b][b2]).sum())
    return min(1.0, total / norm)


def sum_spectra(parts, tol: MassTol = DEFAULT_TOL):
    """Sum weighted peak lists: peaks chained within w are added, m/z intensity-weighted."""
    parts = [(mz, it * wgt) for mz, it, wgt in parts if mz.size]
    if not parts:
        return _EMPTY, _EMPTY
    mz = np.concatenate([p[0] for p in parts])
    it = np.concatenate([p[1] for p in parts])
    order = np.argsort(mz, kind="stable")
    mz, it = mz[order], it[order]
    starts = np.flatnonzero(np.r_[True, np.diff(mz) > _window(mz[:-1], tol)])
    summed = np.add.reduceat(it, starts)
    centre = np.add.reduceat(mz * it, starts) / summed
    return centre, summed / summed.max()


# ----------------------------------------------------------------------------- one spectrum
class Spec:
    """One cleaned spectrum (preset raw: sorted, base peak 1, peaks <= precursor + 2 Da)."""
    __slots__ = ("adduct", "pol", "ces", "n_ce", "pmz", "bpi", "mz", "it", "tic")

    def __init__(self, row, tol: MassTol):
        adduct = row.adduct
        self.adduct = adduct.strip() if isinstance(adduct, str) else ""
        mode = row.ionization_mode.lower() if isinstance(row.ionization_mode, str) else ""
        if mode.startswith("pos"):
            self.pol = 1
        elif mode.startswith("neg"):
            self.pol = -1
        else:
            self.pol = 1 if self.adduct.endswith("+") else (-1 if self.adduct.endswith("-") else 0)
        try:
            ces = np.abs(ce_values(row.collision_energy_ev))
        except (TypeError, ValueError):
            ces = _EMPTY
        self.ces = np.unique(np.round(ces * 2.0) / 2.0)
        self.n_ce = int(self.ces.size)
        try:
            self.pmz = float(row.precursor_mz)
        except (TypeError, ValueError):
            self.pmz = NAN
        if not (np.isfinite(self.pmz) and self.pmz > 0):
            self.pmz = NAN
        try:
            self.bpi = float(row.base_peak_intensity)
        except (TypeError, ValueError):
            self.bpi = NAN
        if not (np.isfinite(self.bpi) and self.bpi > 0):
            self.bpi = NAN
        try:
            mzs = _EMPTY if row.ms2_mzs is None else row.ms2_mzs
            its = _EMPTY if row.ms2_normalized_intensities is None else row.ms2_normalized_intensities
            self.mz, self.it = clean_peaks(mzs, its, self.pmz, "raw")
        except (TypeError, ValueError):
            self.mz, self.it = _EMPTY, _EMPTY
        self.tic = self.bpi * float(self.it.sum()) / max(self.n_ce, 1) if self.it.size else NAN


def body(mz, it, pmz: float, tol: MassTol, floor: float = 0.0):
    """Peaks at or below the precursor window, renormalised to their own base peak, floored.

    Returns (mz, it, is_precursor). With a non-finite precursor every peak is
    body and none is the precursor peak.
    """
    if mz.size == 0:
        return mz, it, np.zeros(0, dtype=bool)
    if np.isfinite(pmz):
        pw = PRECURSOR_WINDOWS * float(_window(pmz, tol))
        keep = mz <= pmz + pw
        mz, it = mz[keep], it[keep]
        if mz.size == 0:
            return mz, it, np.zeros(0, dtype=bool)
    it = it / it.max()
    if floor > 0:
        keep = it >= floor
        mz, it = mz[keep], it[keep]
    is_prec = (np.abs(mz - pmz) <= pw) if np.isfinite(pmz) else np.zeros(mz.size, dtype=bool)
    return mz, it, is_prec


def shape_stats(mz, it, pmz: float, tol: MassTol) -> dict:
    """Shape statistics of one (single or composite) spectrum given as raw-preset peaks."""
    out = dict(n_peaks_f01=NAN, n_peaks_f05=NAN, entropy=NAN, entropy_norm=NAN, top1_share=NAN,
               wmz_frac=NAN, wmz_sd_frac=NAN, bp_mz_frac=NAN, band_lo=NAN, band_mid=NAN, band_hi=NAN,
               min_mz=NAN, max_gap_frac=NAN, survival=NAN, grass_share=NAN, bp_mz=NAN)
    raw_mz, raw_it, _ = body(mz, it, pmz, tol)
    if raw_mz.size == 0:
        return out
    out["grass_share"] = float(raw_it[raw_it < PRESETS["f01"]].sum() / raw_it.sum())
    keep = raw_it >= PRESETS["f01"]
    m, i = raw_mz[keep], raw_it[keep]
    is_prec = (np.abs(m - pmz) <= PRECURSOR_WINDOWS * float(_window(pmz, tol))) if np.isfinite(pmz) \
        else np.zeros(m.size, dtype=bool)
    total = float(i.sum())
    p = i / total
    entropy = float(-(p * np.log(p)).sum())
    out["n_peaks_f01"] = float(m.size)
    out["entropy"] = max(entropy, 0.0)
    out["entropy_norm"] = entropy / math.log(m.size) if m.size > 1 else NAN
    out["top1_share"] = float(p.max())
    out["survival"] = float(p[is_prec].sum()) if np.isfinite(pmz) else NAN
    out["bp_mz"] = float(m[int(np.argmax(i))])
    major = raw_it >= PRESETS["f05"]
    mm = raw_mz[major]
    out["n_peaks_f05"] = float(mm.size)
    out["min_mz"] = float(mm.min())
    if np.isfinite(pmz):
        frac = m / pmz
        mean = float((frac * p).sum())
        out["wmz_frac"] = mean
        out["wmz_sd_frac"] = math.sqrt(max(float((p * (frac - mean) ** 2).sum()), 0.0))
        out["bp_mz_frac"] = out["bp_mz"] / pmz
        frag = ~is_prec
        out["band_lo"] = float(p[frag & (frac < 1 / 3)].sum())
        out["band_mid"] = float(p[frag & (frac >= 1 / 3) & (frac < 2 / 3)].sum())
        out["band_hi"] = float(p[frag & (frac >= 2 / 3)].sum())
        ladder = np.sort(np.r_[mm[mm < pmz], pmz])
        out["max_gap_frac"] = float(np.diff(ladder).max() / pmz) if ladder.size > 1 else NAN
    return out


# ----------------------------------------------------------------------------- one molecule
def _priority(present, order):
    """Adducts in `present` sorted by the priority list, then by count (desc), then name."""
    rank = {a: k for k, a in enumerate(order)}
    return sorted(present, key=lambda a: (rank.get(a, len(order)), -present[a], a))


def _strength(spec: Spec):
    """Order-independent key for choosing between spectra of the same kind: strongest first."""
    return (spec.bpi if np.isfinite(spec.bpi) else -1.0, spec.mz.size, float(spec.it.sum()), float(spec.mz.sum()))


def _is_redundant(spec: Spec, single_energies: set) -> bool:
    return spec.n_ce >= 2 and all(float(e) in single_energies for e in spec.ces)


def composite(specs, tol: MassTol):
    """(mz, it, precursor_mz, energies) of the energy-integrated spectrum of one adduct."""
    specs = [s for s in specs if s.mz.size]
    if not specs:
        return _EMPTY, _EMPTY, NAN, _EMPTY
    pmzs = [s.pmz for s in specs if np.isfinite(s.pmz)]
    pmz = float(np.median(pmzs)) if pmzs else NAN
    merged = [s for s in specs if s.n_ce >= 2]
    if merged:
        best = max(merged, key=lambda s: (s.n_ce,) + _strength(s))
        return best.mz, best.it, pmz, best.ces
    energies = np.unique(np.concatenate([s.ces for s in specs])) if specs else _EMPTY
    if len(specs) == 1:
        return specs[0].mz, specs[0].it, pmz, energies
    weighted = all(np.isfinite(s.bpi) for s in specs)
    mz, it = sum_spectra([(s.mz, s.it, s.bpi if weighted else 1.0) for s in specs], tol)
    return mz, it, pmz, energies


def _series(specs):
    """{energy: spectrum} for the single-energy spectra of one adduct; strongest replicate wins."""
    out = {}
    for s in specs:
        if s.n_ce != 1 or s.mz.size == 0:
            continue
        e = float(s.ces[0])
        old = out.get(e)
        if old is None or _strength(s) > _strength(old):
            out[e] = s
    return dict(sorted(out.items()))


def _pick(energies, band):
    """Index of the energy nearest the band's target inside [from, to] (low) or (from, to]; None if none."""
    lo, hi, target = band
    inside = (energies >= lo) if band is LOW_EV else (energies > lo)
    k = np.flatnonzero(inside & (energies <= hi))
    return int(k[np.argmin(np.abs(energies[k] - target))]) if k.size else None


def survival_low(specs, tol: MassTol) -> float:
    """Survival yield near 20 eV for one adduct, from a single spectrum or, failing that, a merged one.

    Route 1: the single-energy spectrum nearest 20 eV within [10, 25] eV.
    Route 2: a merged spectrum whose lowest energy is in [10, 25] eV (fewest energies first). Its precursor
    peak comes almost entirely from that lowest energy, so SY_low = SY_merged * k_eff, where
    k_eff = sum over its energies of 10 ** (TIC_DECAY_PER_10EV * (E - E_low) / 10) is the summed ion
    current in units of the lowest energy's.
    """
    series = _series(specs)
    energies = np.array(list(series))
    k = _pick(energies, LOW_EV) if energies.size else None
    if k is not None:
        s = series[float(energies[k])]
        return shape_stats(s.mz, s.it, s.pmz, tol)["survival"]
    merged = [s for s in specs if s.n_ce >= 2 and s.mz.size and LOW_EV[0] <= s.ces.min() <= LOW_EV[1]]
    if not merged:
        return NAN
    s = min(merged, key=lambda m: (m.n_ce,) + tuple(-v for v in _strength(m)))
    k_eff = float((10.0 ** (TIC_DECAY_PER_10EV * (s.ces - s.ces.min()) / 10.0)).sum())
    sy = shape_stats(s.mz, s.it, s.pmz, tol)["survival"]
    return min(1.0, sy * k_eff) if np.isfinite(sy) else NAN


def _ce50(energies, sy):
    """(crossing energy, lower bound) of survival yield 0.5 with the anchor SY(0) = 1."""
    pts = [(e, y) for e, y in zip(energies, sy) if np.isfinite(y)]
    if not pts:
        return NAN, NAN
    if pts[0][0] > 0:
        pts = [(0.0, 1.0)] + pts
    if pts[0][1] < 0.5:
        return pts[0][0], pts[0][0]
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        if y0 >= 0.5 > y1:
            return x0 + (y0 - 0.5) / (y0 - y1) * (x1 - x0), x0
    return NAN, pts[-1][0]


def _molecule(specs, tol: MassTol) -> dict:
    f = dict.fromkeys(ALL_NAMES, NAN)
    by_adduct: dict[str, list[Spec]] = {}
    for s in specs:
        by_adduct.setdefault(s.adduct, []).append(s)
    counts = {a: len(v) for a, v in by_adduct.items()}

    # ---- composition
    single_e = {a: {float(s.ces[0]) for s in v if s.n_ce == 1} for a, v in by_adduct.items()}
    independent = [s for s in specs if not _is_redundant(s, single_e[s.adduct])]
    redundant = [s for s in specs if _is_redundant(s, single_e[s.adduct])]
    n_pos = sum(s.pol > 0 for s in specs)
    n_neg = sum(s.pol < 0 for s in specs)
    all_single = set().union(*single_e.values()) if single_e else set()
    all_ce = np.concatenate([s.ces for s in specs]) if specs else _EMPTY
    f["qa_cmp_n_spectra"] = len(specs)
    f["qa_cmp_n_independent"] = len(independent)
    f["qa_cmp_n_adducts"] = len(by_adduct)
    f["qa_cmp_n_pos"] = n_pos
    f["qa_cmp_n_neg"] = n_neg
    f["qa_cmp_both_polarities"] = float(n_pos > 0 and n_neg > 0)
    for name, adduct in HAS_FLAGS:
        f[name] = float(adduct in by_adduct)
    f["qa_cmp_n_dehydrated"] = float(sum(a in by_adduct for a in DEHYDRATED))
    if n_pos:
        f["qa_cmp_pos_no_protonated"] = float("[M+H]+" not in by_adduct)
    if n_neg:
        f["qa_cmp_neg_no_deprotonated"] = float("[M-H]-" not in by_adduct)
    f["qa_cmp_n_ce_distinct"] = len(all_single)
    f["qa_cmp_n_merged"] = sum(s.n_ce >= 2 for s in specs)
    f["qa_cmp_merged_only"] = float(bool(specs) and not any(s.n_ce == 1 for s in specs))
    if all_ce.size:
        f["qa_cmp_ce_min"] = float(all_ce.min())
        f["qa_cmp_ce_max"] = float(all_ce.max())

    # ---- precursor algebra
    scale = 1.0 + tol.precursor_offset_ppm * 1e-6
    est, within = [], []
    for adduct, group in by_adduct.items():
        pm = np.array([s.pmz for s in group if np.isfinite(s.pmz)])
        if pm.size >= 2:
            within.append(float(np.ptp(pm) / pm.min() * 1e6))
        if pm.size == 0:
            continue
        try:
            mass = chem.neutral_mass(float(np.median(pm)) / scale, adduct)
        except (ValueError, ZeroDivisionError):
            continue
        if np.isfinite(mass) and mass > 0:
            est.append(mass)
    if within:
        f["qa_prec_within_adduct_spread_ppm"] = max(within)
    if est:
        mass = float(np.median(est))
        nominal = float(round(mass * (1.0 - NOMINAL_SHRINK)))
        f["qa_prec_neutral_mass"] = mass
        if len(est) >= 2:
            f["qa_prec_mass_spread_ppm"] = (max(est) - min(est)) / mass * 1e6
        f["qa_prec_parity_odd"] = float(int(nominal) % 2)
        f["qa_prec_mass_defect"] = mass - nominal
        f["qa_prec_rmd_ppm"] = (mass - nominal) / mass * 1e6
        f["qa_prec_kmd_ch2"] = nominal - mass * KENDRICK_CH2

    # ---- signal level
    bpi = np.array([s.bpi for s in specs if np.isfinite(s.bpi)])
    if bpi.size:
        f["qa_sig_log_bpi_max"] = _log10(float(bpi.max()))
        f["qa_sig_log_bpi_min"] = _log10(float(bpi.min()))
    tic_by_adduct = {a: max([s.tic for s in v if np.isfinite(s.tic)], default=NAN) for a, v in by_adduct.items()}
    tics = [s.tic for s in specs if np.isfinite(s.tic)]
    f["qa_sig_log_tic_max"] = _log10(max(tics, default=NAN))
    f["qa_sig_log_tic_pos"] = _log10(max([s.tic for s in specs if s.pol > 0 and np.isfinite(s.tic)], default=NAN))
    f["qa_sig_log_tic_neg"] = _log10(max([s.tic for s in specs if s.pol < 0 and np.isfinite(s.tic)], default=NAN))
    f["qa_sig_logratio_neg_pos"] = f["qa_sig_log_tic_neg"] - f["qa_sig_log_tic_pos"]
    for name, num, den in RATIOS:
        f[name] = _log10(tic_by_adduct.get(num, NAN)) - _log10(tic_by_adduct.get(den, NAN))
    pos_tic = [t for a, t in tic_by_adduct.items() if by_adduct[a][0].pol > 0 and np.isfinite(t)]
    if pos_tic:
        own = tic_by_adduct.get("[M+H]+", NAN)
        f["qa_sig_protonated_share"] = (own if np.isfinite(own) else 0.0) / sum(pos_tic)
    floors = [float(s.it.min()) for s in specs if s.it.size]
    if floors:
        f["qa_sig_dyn_range_max"] = -math.log10(min(floors))
    raw_floor = [float(s.it.min()) * s.bpi for s in specs if s.it.size and np.isfinite(s.bpi)]
    if raw_floor:
        f["qa_sig_log_floor_counts"] = _log10(float(np.median(raw_floor)))
    f["qa_sig_n_peaks_raw_max"] = float(max([s.mz.size for s in specs], default=0))

    # ---- shape of the composite of each polarity's primary ion
    comp: dict[str, tuple] = {}

    def comp_of(adduct):
        if adduct not in comp:
            comp[adduct] = composite(by_adduct[adduct], tol)
        return comp[adduct]

    primary = {}
    for tag, sign, order in (("pos", 1, POS_PRIORITY), ("neg", -1, NEG_PRIORITY)):
        present = {a: counts[a] for a, v in by_adduct.items() if v[0].pol == sign}
        if not present:
            continue
        ranked = _priority(present, order)
        primary[tag] = (ranked[0], ranked[1:])
        mz, it, pmz, energies = comp_of(ranked[0])
        if energies.size:
            f[f"qa_shp_{tag}_ce_mean"] = float(energies.mean())
        stats = shape_stats(mz, it, pmz, tol)
        for key, value in stats.items():
            name = f"qa_shp_{tag}_{key}"
            if name in f:
                f[name] = value
        f[f"qa_shp_{tag}_survival_low"] = survival_low(by_adduct[ranked[0]], tol)

    # ---- breakdown series
    series_by_adduct = {a: _series(v) for a, v in by_adduct.items()}
    lengths = {a: len(v) for a, v in series_by_adduct.items() if v}
    f["qa_brk_n_energies"] = float(max(lengths.values(), default=0))
    if lengths:
        ref = _priority({a: n for a, n in lengths.items() if n == max(lengths.values())}, SERIES_PRIORITY)[0]
        series = series_by_adduct[ref]
        energies = np.array(list(series))
        members = list(series.values())
        f["qa_brk_ref_pos"] = float(members[0].pol > 0)
        f["qa_brk_ref_protic"] = float(ref in ("[M+H]+", "[M-H]-"))
        stats = [shape_stats(s.mz, s.it, s.pmz, tol) for s in members]
        sy = np.array([st["survival"] for st in stats])
        wmz = np.array([st["wmz_frac"] for st in stats])
        ent = np.array([st["entropy"] for st in stats])
        npk = np.array([st["n_peaks_f01"] for st in stats])
        low = np.flatnonzero((energies >= 10) & (energies <= 25))
        if low.size:
            f["qa_brk_sy_low"] = float(sy[low[np.argmin(np.abs(energies[low] - 20.0))]])
        ce50, lo = _ce50(energies, sy)
        f["qa_brk_ce50_ev"], f["qa_brk_ce50_lo_ev"] = ce50, lo
        pmz_ref = float(np.median([s.pmz for s in members if np.isfinite(s.pmz)])) \
            if any(np.isfinite(s.pmz) for s in members) else NAN
        f["qa_brk_ce50_per_100mz"] = ce50 / pmz_ref * 100.0
        k_low, k_mid, k_high = _pick(energies, LOW_EV), _pick(energies, MID_EV), _pick(energies, HIGH_EV)
        if k_low is not None:
            f["qa_brk_wmz_low"], f["qa_brk_entropy_low"] = float(wmz[k_low]), float(ent[k_low])
        if k_mid is not None:
            f["qa_brk_wmz_mid"], f["qa_brk_entropy_mid"] = float(wmz[k_mid]), float(ent[k_mid])
        if k_mid is not None and k_high is not None:
            pair = [k_mid, k_high]
            f["qa_brk_wmz_slope"] = _slope_per10(energies[pair], wmz[pair])
            f["qa_brk_entropy_slope"] = _slope_per10(energies[pair], ent[pair])
            f["qa_brk_tic_slope"] = _slope_per10(energies[pair], [_log10(members[k].tic) for k in pair])
            a, b = (body(members[k].mz, members[k].it, members[k].pmz, tol, PRESETS["f01"])[:2] for k in pair)
            f["qa_brk_cos_mid_high"] = match_cosine(*a, *b, tol)
        if energies.size >= 2:
            f["qa_brk_npeaks_slope"] = _slope_per10(energies, np.log(npk))
            bp = np.array([st["bp_mz"] for st in stats])
            near = np.abs(bp[:, None] - bp[None, :]) <= _window(bp, tol)[:, None]
            f["qa_brk_bp_persist"] = float(near.sum(axis=1).max() / bp.size)
            floored = [body(s.mz, s.it, s.pmz, tol, PRESETS["f01"])[:2] for s in members]
            cos = [match_cosine(*floored[k], *floored[k + 1], tol) for k in range(len(floored) - 1)]
            cos = [c for c in cos if np.isfinite(c)]
            if cos:
                f["qa_brk_cos_adjacent"] = float(np.mean(cos))

    # ---- agreement inside the molecule
    corrob = []
    for adduct, group in by_adduct.items():
        ind = [s for s in group if s.mz.size and not _is_redundant(s, single_e[adduct])]
        if len(ind) < 2:
            continue
        mz, it, pmz, _ = comp_of(adduct)
        m, i, is_prec = body(mz, it, pmz, tol, PRESETS["f05"])
        m, i = m[~is_prec], i[~is_prec]
        if m.size == 0:
            continue
        win = _window(m, tol)
        seen = sum((_nearest(m, s.mz, win) >= 0).astype(np.int64) for s in ind)
        corrob.append(float(i[seen >= 2].sum() / i.sum()))
    if corrob:
        f["qa_agr_corrob_frac"] = float(np.mean(corrob))

    floor01 = PRESETS["f01"]
    xadduct = []
    for tag, (first, others) in primary.items():
        mz_a, it_a, pmz_a, _ = comp_of(first)
        mz_a, it_a, _ = body(mz_a, it_a, pmz_a, tol, floor01)
        for other in others:
            mz_b, it_b, pmz_b, _ = comp_of(other)
            mz_b, it_b, _ = body(mz_b, it_b, pmz_b, tol, floor01)
            shift = pmz_a - pmz_b if np.isfinite(pmz_a) and np.isfinite(pmz_b) else 0.0
            c = match_cosine(mz_a, it_a, mz_b, it_b, tol, shift)
            if np.isfinite(c):
                xadduct.append(c)
    if xadduct:
        f["qa_agr_xadduct_modcos"] = float(np.mean(xadduct))

    best_sibling = []
    for sign in (1, -1):
        ind = [s for s in independent if s.pol == sign and s.mz.size]
        if len(ind) < 2:
            continue
        peaks = [body(s.mz, s.it, s.pmz, tol, floor01)[:2] for s in ind]
        sim = np.full((len(ind), len(ind)), NAN)
        for a in range(len(ind)):
            for b in range(a + 1, len(ind)):
                pa, pb = ind[a].pmz, ind[b].pmz
                shift = pa - pb if np.isfinite(pa) and np.isfinite(pb) else 0.0
                sim[a, b] = sim[b, a] = match_cosine(*peaks[a], *peaks[b], tol, shift)
        with np.errstate(all="ignore"):
            row_best = np.nanmax(np.where(np.isfinite(sim), sim, -np.inf), axis=1)
        best_sibling.extend(v for v in row_best if np.isfinite(v))
    if best_sibling:
        f["qa_agr_min_sibling_sim"] = float(min(best_sibling))

    if "[M+H]+" in by_adduct and "[M-H]-" in by_adduct:
        losses = []
        for adduct in ("[M+H]+", "[M-H]-"):
            mz, it, pmz, _ = comp_of(adduct)
            m, i, is_prec = body(mz, it, pmz, tol, floor01)
            m, i = m[~is_prec], i[~is_prec]
            losses.append(((pmz - m)[::-1], i[::-1], pmz))
        (la, ia, pa), (lb, ib, pb) = losses
        if la.size and lb.size and np.isfinite(pa) and np.isfinite(pb):
            sa, sb = np.sqrt(ia), np.sqrt(ib)
            idx = _nearest(la, lb, float(_window(max(pa, pb), tol)))
            score = np.where(idx >= 0, sa * sb[np.clip(idx, 0, None)], 0.0)
            a, b = _one_to_one(idx, score)
            norm = math.sqrt(float(ia.sum()) * float(ib.sum()))
            f["qa_agr_xpol_nl_cos"] = min(1.0, float((sa[a] * sb[b]).sum()) / norm) if norm > 0 else NAN

    recon = []
    for s in redundant:
        if s.mz.size == 0:
            continue
        parts = [m for m in by_adduct[s.adduct] if m.n_ce == 1 and float(m.ces[0]) in set(s.ces.tolist())]
        weighted = all(np.isfinite(m.bpi) for m in parts)
        mz, it = sum_spectra([(m.mz, m.it, m.bpi if weighted else 1.0) for m in parts], tol)
        c = match_cosine(s.mz, s.it, mz, it, tol)
        if np.isfinite(c):
            recon.append(c)
    if recon:
        f["qa_agr_merged_recon_cos"] = float(np.mean(recon))
    return f


REQUIRED = ("molecule_id", "ms2_mzs", "ms2_normalized_intensities", "base_peak_intensity", "adduct",
            "ionization_mode", "precursor_mz", "collision_energy_ev")


def compute(spectra: pd.DataFrame, tol: MassTol = DEFAULT_TOL, include_dropped: bool = False) -> pd.DataFrame:
    """Molecule-level qa_ features: float32, one row per molecule_id in first-appearance order."""
    missing = [c for c in REQUIRED if c not in spectra.columns]
    if missing:
        raise KeyError(f"spectra is missing test columns: {missing}")
    names = ALL_NAMES if include_dropped else FEATURE_NAMES
    ids, rows = [], []
    for mid, sub in spectra.groupby("molecule_id", sort=False):
        specs = [Spec(r, tol) for r in sub[list(REQUIRED)].itertuples(index=False)]
        feats = _molecule(specs, tol)
        ids.append(mid)
        rows.append([feats[n] for n in names])
    table = pd.DataFrame(np.asarray(rows, dtype=np.float64).reshape(len(ids), len(names)),
                         index=pd.Index(ids, name="molecule_id"), columns=names)
    return table.replace([np.inf, -np.inf], np.nan).astype("float32")


if __name__ == "__main__":
    import time

    from features.common import sample

    queries = sample.load_queries()
    t0 = time.time()
    out = compute(queries)
    dt = time.time() - t0
    print(f"{out.shape[0]} molecules x {out.shape[1]} features in {dt:.2f} s "
          f"({dt / out.shape[0] * 1e3:.2f} ms per molecule)")
    print(out.notna().mean().round(3).to_string())
