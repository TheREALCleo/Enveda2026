"""F2 features: chemical reading of fragment m/z, pooled per molecule.

    from features.f2_qc.compute import compute, FEATURE_NAMES
    table = compute(spectra)            # spectra in the 12-column test schema

Definitions are in specs.py (one FeatureSpec per column). Nothing here reads a
label, a candidate or a training row; RDKit is not needed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from features.common import chem, vocab
from features.common.chem import DEFAULT_TOL, MassTol
from features.common.spectrum import iter_molecules
from features.f2_qc import formula as sf
from features.f2_qc.detect import (PRECURSOR_GUARD, fragments_below, ion_intensities, loss_intensities,
                                   pool_strength, strongest, window_max_many, windows)
from features.f2_qc.peaks import (ADDUCT_COUNTER_ION, BR81, C13, LABILE_ADDUCT_LOSS, S34, SpecView,
                                  ion_mz_of, views_of, window_argmax, window_max)
from features.f2_qc.specs import SPECS

# ----------------------------------------------------------------------------------------------
# Dictionaries (masses come from the shared vocabulary and chem; nothing is redefined)
# ----------------------------------------------------------------------------------------------
LOSS_IDS = list(vocab.NEUTRAL_LOSSES)
LOSS_FORMULAS = [vocab.NEUTRAL_LOSSES[i] for i in LOSS_IDS]
LOSS_MASSES = np.array([chem.formula_mass(f) for f in LOSS_FORMULAS])
ION_IDS = list(vocab.DIAGNOSTIC_IONS)
ION_SIGN = np.array([1 if vocab.DIAGNOSTIC_IONS[i][1] == "+" else -1 for i in ION_IDS])
ION_MZ = np.array([ion_mz_of(vocab.DIAGNOSTIC_IONS[i][0], s) for i, s in zip(ION_IDS, ION_SIGN)])
_LI = {i: k for k, i in enumerate(LOSS_IDS)}
_II = {i: k for k, i in enumerate(ION_IDS)}

H2O = chem.formula_mass("H2O")
CO = chem.formula_mass("CO")
CH2 = chem.formula_mass("CH2")
H_ATOM = chem.MONO["H"]
SUGAR_RESIDUES = {"hexose": chem.formula_mass("C6H10O5"), "deoxyhexose": chem.formula_mass("C6H10O4"),
                  "pentose": chem.formula_mass("C5H8O4"), "hexuronic": chem.formula_mass("C6H8O6")}
_SUGAR_MASSES = np.array(list(SUGAR_RESIDUES.values()))
SUGAR_STEP_MIN = 0.03
AA_RESIDUES = np.array([chem.formula_mass(f) for f in (
    "C2H3NO", "C3H5NO", "C3H5NO2", "C5H7NO", "C5H9NO", "C4H7NO2", "C6H11NO", "C4H6N2O2", "C4H5NO3",
    "C5H8N2O2", "C6H12N2O", "C5H7NO3", "C5H9NOS", "C6H7N3O", "C9H9NO", "C6H12N4O", "C9H9NO2",
    "C11H10N2O")])
TERPENOID_IONS = np.array([ion_mz_of(f, 1) for f in (
    "C4H7", "C5H7", "C5H9", "C6H9", "C7H9", "C7H11", "C8H11", "C8H13", "C9H13", "C9H15", "C10H15")])
AROMATIC_IONS = np.array([ion_mz_of(f, 1) for f in ("C5H5", "C6H5", "C7H7", "C8H7", "C9H7", "C10H8")])
LOW_MASS_CUT = 140.0

N_LOSSES = ("nh3", "ch5n", "c2h7n", "c3h9n", "hcn", "ch3no")
N_IONS = ("hexnac_oxonium", "phosphocholine", "indole_c10h10n", "indole_c9h8n", "piperidine_c5h10n",
          "tropane_c8h14n", "isoquinoline_c11h14no2", "adenine", "guanine")
S_LOSSES, S_IONS = ("h2s", "ch4s", "so2", "so3", "h2so4"), ("hso4", "so3_rad")
P_LOSSES, P_IONS = ("hpo3", "h3po4"), ("po3", "h2po4", "phosphocholine")
HAL_LOSSES, HAL_IONS = ("hcl", "hbr"), ("bromide", "iodide")
GLY_LOSSES = ("hexose", "hexose_h2o", "deoxyhexose", "pentose", "hexuronic", "hexnac", "dihexose", "hex_dhex")
GLY_IONS = ("hex_oxonium", "hex_oxonium_2h2o", "sugar_c4h5o2", "dhex_oxonium", "dhex_oxonium_h2o",
            "pent_oxonium", "hexnac_oxonium", "hex_c6h9o5", "sugar_c5h5o3", "glucuronate_c6h7o6")
ACYL_LOSSES = ("c2h2o", "c2h4o2", "malonyl", "caffeoyl", "coumaroyl", "feruloyl", "galloyl")
ACYL_IONS = ("caffeoyl_acylium", "caffeate", "gallate")

ISO_MIN_REL, ISO_MIN_COUNTS = 0.02, 500.0
ISO_M1_HALF = 0.004
SF_TOP_N, SF_MIN_MZ, SF_STRONG = 8, 50.0, 0.10
SF_BOUND_COUNTS = 3000.0     # a fragment that sets an element bound needs this many raw counts
DOUBLET_MIN_RATIO = 0.15     # above what two sulfurs give (0.09), below one chlorine (0.32)
SUGAR_SINGLE_MIN = 0.10      # a one-residue chain needs a 10% product
CATION_SHIFT = {"[M+Na]+": chem.MONO["Na"] - chem.MONO["H"], "[M+K]+": chem.MONO["K"] - chem.MONO["H"]}

ALL_NAMES = [s.name for s in SPECS]
# every returned column: ranker features plus the interface columns F4 reads
FEATURE_NAMES = [s.name for s in SPECS if s.status != "dropped"]
# the columns proposed as ranker inputs
RANKER_FEATURES = [s.name for s in SPECS if s.status not in ("dropped", "interface")]
# adducts whose own atoms put a peak in the heavy M+2 window (41K is 7.2% of 39K, 37Cl 32% of 35Cl)
M2_EXCLUDED_ADDUCTS = ("[M+K]+", "[M+Cl]-")


# ----------------------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------------------
def _nanmax(values) -> float:
    v = np.asarray(list(values), dtype=np.float64)
    v = v[np.isfinite(v)]
    return float(v.max()) if v.size else float("nan")


def _nanmean(values) -> float:
    v = np.asarray(list(values), dtype=np.float64)
    v = v[np.isfinite(v)]
    return float(v.mean()) if v.size else float("nan")


def independent_mask(views: list) -> np.ndarray:
    """False for a merged spectrum whose energies are all covered by single-energy spectra of its adduct."""
    singles = {}
    for v in views:
        if v.ce.size == 1:
            singles.setdefault(v.adduct, set()).add(round(float(v.ce[0]), 1))
    keep = np.ones(len(views), dtype=bool)
    for k, v in enumerate(views):
        if v.ce.size > 1:
            have = singles.get(v.adduct, set())
            if have and all(round(float(e), 1) in have for e in v.ce):
                keep[k] = False
    return keep


# ----------------------------------------------------------------------------------------------
# Isotopes
# ----------------------------------------------------------------------------------------------
def precursor_isotopes(view: SpecView, tol: MassTol):
    """(M+1)/M and heavy (M+2)/M at the precursor from the raw view, or (nan, nan).

    The heavy ratio is NaN where the M+2 isotope cannot be read: negative-mode
    spectra (the isolation window passed it in 0 of 187 chlorinated or brominated
    timsTOF library spectra below m/z 400, against about 30% in positive mode)
    and adducts that carry their own A+2 element.
    """
    if view.raw_mz.size == 0 or not np.isfinite(view.precursor_mz):
        return float("nan"), float("nan")
    mz, it = view.raw_mz, view.raw_it
    w = tol.fragment_window(view.precursor_mz)
    j = window_argmax(mz, it, view.precursor_mz, w)
    if j < 0 or it[j] < ISO_MIN_REL:
        return float("nan"), float("nan")
    if np.isfinite(view.bpi) and it[j] * view.bpi < ISO_MIN_COUNTS:
        return float("nan"), float("nan")
    m0, i0 = mz[j], it[j]
    r1 = window_max(mz, it, m0 + C13, max(w, ISO_M1_HALF)) / i0
    if r1 > 1.5 * 0.0009 * m0 + 0.05:
        r1 = float("nan")
    lo = np.searchsorted(mz, m0 + S34 - w, side="left")
    hi = np.searchsorted(mz, m0 + BR81 + w, side="right")
    r2 = (float(it[lo:hi].max()) if hi > lo else 0.0) / i0
    if view.sign != 1 or view.adduct in M2_EXCLUDED_ADDUCTS:
        r2 = float("nan")
    return r1, r2


def fragment_doublets(view: SpecView, tol: MassTol) -> float:
    """Intensity share of strong fragments that carry an A+2 partner (ratio >= 0.15)."""
    fmz, fit = fragments_below(view, floor=0.10)
    if fmz.size == 0:
        return float("nan")
    fmz, fit = strongest(fmz, fit, 8)
    hit = total = 0.0
    partners = []                       # m/z of A+2 partners already assigned to a lighter fragment
    for m, i in zip(fmz, fit):
        w = tol.fragment_window(m)
        if any(abs(m - p) <= w for p in partners):
            continue                    # this peak is the heavy half of a doublet, not a fragment of its own
        total += i
        lo = np.searchsorted(view.raw_mz, m + S34 - w, side="left")
        hi = np.searchsorted(view.raw_mz, m + BR81 + w, side="right")
        if hi > lo and view.raw_it[lo:hi].max() >= DOUBLET_MIN_RATIO * i:
            hit += i
            partners.append(float(view.raw_mz[lo + int(np.argmax(view.raw_it[lo:hi]))]))
    return hit / total if total > 0 else float("nan")


# ----------------------------------------------------------------------------------------------
# Chains
# ----------------------------------------------------------------------------------------------
def _run_length(view: SpecView, start: float, step: float, kmax: int, tol: MassTol) -> int:
    targets = start - step * np.arange(1, kmax + 1)
    present = window_max_many(view.mz, view.it, targets, tol) > 0
    present &= targets >= 40.0
    return int(kmax if present.all() else np.argmin(present))


def water_chain(view: SpecView, tol: MassTol) -> float:
    if not view.usable:
        return float("nan")
    return float(max(_run_length(view, a, H2O, 6, tol) for a, _ in view.anchors))


def co_chain(view: SpecView, tol: MassTol) -> float:
    if not view.usable:
        return float("nan")
    fmz, fit = fragments_below(view, floor=0.10)
    fmz, _ = strongest(fmz, fit, 6)
    starts = [a for a, _ in view.anchors] + fmz.tolist()
    return float(max(_run_length(view, s, CO, 4, tol) for s in starts))


def sugar_chain(view: SpecView, tol: MassTol):
    """(n residues, total residue mass, radical ratio at the first step, weight) of the best chain."""
    if not view.usable:
        return float("nan"), float("nan"), float("nan"), 0.0
    mz, it = view.mz, view.it
    best = (0, 0.0, 0.0, None, None)        # depth, final intensity, mass, first product m/z, first intensity

    def walk(pos, depth, mass, first):
        nonlocal best
        if depth == 4:
            return
        targets = pos - _SUGAR_MASSES
        vals = window_max_many(mz, it, targets, tol)
        for t, v, m in zip(targets, vals, _SUGAR_MASSES):
            if t < 40.0 or v < SUGAR_STEP_MIN:
                continue
            f = first if first is not None else (t, v)
            if (depth + 1, v) > (best[0], best[1]):
                best = (depth + 1, v, mass + m, f[0], f[1])
            walk(t, depth + 1, mass + m, f)

    for a, _ in view.anchors:
        walk(a, 0, 0.0, None)
    if best[0] == 0 or (best[0] == 1 and best[1] < SUGAR_SINGLE_MIN):
        return 0.0, 0.0, float("nan"), 0.0
    y_mz = best[3]
    w = tol.fragment_window(y_mz)
    i_y = window_max(view.f_mz, view.f_it, y_mz, w)
    i_rad = window_max(view.f_mz, view.f_it, y_mz - H_ATOM, w)
    tot = i_y + i_rad
    return float(best[0]), float(best[2]), (i_rad / tot if tot > 0 else float("nan")), tot


def ch2_ladder(view: SpecView, tol: MassTol) -> float:
    if not view.usable:
        return float("nan")
    mz = view.mz
    length = np.ones(mz.size, dtype=np.int64)
    targets = mz - CH2
    half = windows(targets, tol)
    lo = np.searchsorted(mz, targets - half, side="left")
    hi = np.searchsorted(mz, targets + half, side="right")
    for j in range(mz.size):
        if hi[j] > lo[j]:
            length[j] = length[lo[j]:hi[j]].max() + 1
    return float(min(int(length.max()), 12))


# ----------------------------------------------------------------------------------------------
# Mass defect, parity, series shares
# ----------------------------------------------------------------------------------------------
def mass_defect_stats(view: SpecView):
    """(weighted mean RMD ppm, low-half minus high-half RMD, negative-defect share, even-m/z share)."""
    nan = float("nan")
    fmz, fit = fragments_below(view)
    keep = fmz >= 50.0
    fmz, fit = fmz[keep], fit[keep]
    if fmz.size == 0:
        return nan, nan, nan, nan
    rmd = (fmz - np.rint(fmz)) / fmz * 1e6
    wmean = float(np.average(rmd, weights=fit))
    half = view.precursor_mz / 2.0
    lo, hi = fmz < half, fmz >= half
    trend = (float(np.average(rmd[lo], weights=fit[lo]) - np.average(rmd[hi], weights=fit[hi]))
             if lo.any() and hi.any() else nan)
    m4 = fmz <= 400.0
    neg = float(fit[m4 & ((fmz - np.rint(fmz)) < -0.002)].sum() / fit[m4].sum()) if m4.any() else nan
    m8 = fmz <= 800.0
    nominal = np.rint(fmz * (1.0 - 0.00055))
    even = float(fit[m8 & (nominal % 2 == 0)].sum() / fit[m8].sum()) if m8.any() else nan
    return wmean, trend, neg, even


def series_share(view: SpecView, ions: np.ndarray, tol: MassTol) -> float:
    if view.sign != 1:
        return float("nan")
    fmz, fit = fragments_below(view)
    keep = fmz < LOW_MASS_CUT
    if keep.sum() < 3:
        return float("nan")
    fmz, fit = fmz[keep], fit[keep]
    return float(min(1.0, window_max_many(fmz, fit, ions, tol).sum() / fit.sum()))


# ----------------------------------------------------------------------------------------------
# Sub-formula decomposition
# ----------------------------------------------------------------------------------------------
def subformula_stats(view: SpecView, tol: MassTol):
    """Shares and bounds from the strongest fragments below 300 Da, plus unique-formula fragments."""
    nan = float("nan")
    out = dict(explained=nan, cho=nan, need_n=nan, need_sp=nan, min_n=nan, min_o=nan, min_c=nan, unique=[])
    if view.sign == 0:
        return out
    fmz, fit = fragments_below(view)
    keep = (fmz >= SF_MIN_MZ) & (fmz <= sf.MAX_MZ)
    fmz, fit = strongest(fmz[keep], fit[keep], SF_TOP_N)
    if fmz.size == 0:
        return out
    metal = {"[M+Na]+": "Na", "[M+K]+": "K"}.get(view.adduct, "")
    ex = [sf.explain(float(m), view.sign, tol.fragment_window(float(m)), metal) for m in fmz]
    tot = float(fit.sum())
    out["explained"] = sum(i for e, i in zip(ex, fit) if e.n_formulas) / tot
    out["cho"] = sum(i for e, i in zip(ex, fit) if e.cho) / tot
    out["need_n"] = sum(i for e, i in zip(ex, fit) if e.n_formulas and not e.n_free) / tot
    out["need_sp"] = sum(i for e, i in zip(ex, fit) if e.n_formulas and not e.sp_free) / tot
    counts_ok = (lambda i: i * view.bpi >= SF_BOUND_COUNTS) if np.isfinite(view.bpi) else (lambda i: True)
    strong = [e for e, i in zip(ex, fit) if e.min_n >= 0 and i >= SF_STRONG and counts_ok(i)]
    if strong:
        out["min_n"] = float(max(e.min_n for e in strong))
        out["min_o"] = float(max(e.min_o for e in strong))
        out["min_c"] = float(max(e.min_c for e in strong))
    out["unique"] = [(float(m), float(i), e.unique) for m, i, e in zip(fmz, fit, ex)
                     if e.unique and i >= SF_STRONG and m <= 200.0]
    return out


def transmission(view: SpecView, unique: list, tol: MassTol) -> float:
    """Isolation transmission of M+1 estimated from fragments of known formula (median of ratios)."""
    vals = []
    for m, i, (c, h, n, o, p, s) in unique:
        theo = chem.isotope_ratios({"C": c, "H": h, "N": n, "O": o, "S": s})[0]
        if theo < 0.03:
            continue
        sat = window_max(view.raw_mz, view.raw_it, m + C13, max(tol.fragment_window(m), ISO_M1_HALF))
        vals.append(sat / i / theo)
    return float(np.median(vals)) if vals else float("nan")


# ----------------------------------------------------------------------------------------------
# Pairwise differences
# ----------------------------------------------------------------------------------------------
def _pair_hits(upper: np.ndarray, lower: np.ndarray, masses: np.ndarray, tol: MassTol) -> np.ndarray:
    """Boolean (n_lower, n_masses): lower peak lies a dictionary mass below some upper peak."""
    diff = upper[None, :] - lower[:, None]                                  # (n_lower, n_upper)
    half = windows(lower, tol)[:, None, None]
    return (np.abs(diff[:, :, None] - masses[None, None, :]) <= half).any(axis=1)


def dict_share(view: SpecView, tol: MassTol) -> float:
    fmz, fit = fragments_below(view)
    if fmz.size == 0:
        return float("nan")
    fmz, fit = strongest(fmz, fit, 10)
    upper = np.concatenate([fmz, [a for a, _ in view.anchors]])
    linked = _pair_hits(upper, fmz, LOSS_MASSES, tol).any(axis=1)
    return float(fit[linked].sum() / fit.sum())


def residue_hits(view: SpecView, tol: MassTol) -> np.ndarray:
    """Boolean per amino-acid residue mass: found between two of the ten strongest peaks."""
    if not view.usable:
        return np.zeros(AA_RESIDUES.size, dtype=bool)
    fmz, fit = fragments_below(view)
    fmz, _ = strongest(fmz, fit, 10)
    if fmz.size == 0:
        return np.zeros(AA_RESIDUES.size, dtype=bool)
    upper = np.concatenate([fmz, [a for a, _ in view.anchors]])
    return _pair_hits(upper, fmz, AA_RESIDUES, tol).any(axis=0)


# ----------------------------------------------------------------------------------------------
# Adduct chemistry
# ----------------------------------------------------------------------------------------------
def cation_retained(views: list, tol: MassTol) -> float:
    prot = [v for v in views if v.adduct == "[M+H]+" and v.usable]
    best = float("nan")
    for v in views:
        shift = CATION_SHIFT.get(v.adduct)
        if shift is None or not v.usable:
            continue
        fmz, fit = fragments_below(v)
        keep = fmz >= 60.0
        fmz, fit = fmz[keep], fit[keep]
        if fmz.size == 0:
            continue
        for p in prot:
            share = float(fit[window_max_many(p.mz, p.it, fmz - shift, tol) > 0].sum() / fit.sum())
            if not (best >= share):
                best = share
    return best


# ----------------------------------------------------------------------------------------------
# One molecule
# ----------------------------------------------------------------------------------------------
def _best(strengths: np.ndarray, index: dict, ids) -> float:
    return _nanmax(strengths[index[i]] for i in ids)


def molecule_features(views: list, tol: MassTol) -> dict:
    f = {}
    n_spec = len(views)
    indep = independent_mask(views)

    # --- interface: losses and ions -----------------------------------------------------------
    loss_ps = (np.array([loss_intensities(v, LOSS_MASSES, LOSS_FORMULAS, tol) for v in views])
               if n_spec else np.zeros((0, len(LOSS_IDS))))
    counter = [ion_mz_of(*ADDUCT_COUNTER_ION[v.adduct]) if v.adduct in ADDUCT_COUNTER_ION else float("nan")
               for v in views]
    ion_ps = (np.array([ion_intensities(v, ION_MZ, ION_SIGN, tol, c) for v, c in zip(views, counter)])
              if n_spec else np.zeros((0, len(ION_IDS))))
    nl = pool_strength(loss_ps, len(LOSS_IDS))
    io = pool_strength(ion_ps, len(ION_IDS))
    for k, i in enumerate(LOSS_IDS):
        f[f"qc_nl_{i}"] = nl[k]
    for k, i in enumerate(ION_IDS):
        f[f"qc_ion_{i}"] = io[k]

    # --- isotopes -----------------------------------------------------------------------------
    iso = [precursor_isotopes(v, tol) for v in views]
    r1 = np.array([a for a, _ in iso], dtype=np.float64)
    r2 = np.array([b for _, b in iso], dtype=np.float64)
    f["qc_iso_m1_ratio"] = _nanmax(r1)      # isolation can only lose M+1, so the largest ratio is the best estimate
    f["qc_iso_m2_ratio"] = _nanmax(r2)
    f["qc_iso_m1_n"] = float(np.isfinite(r1).sum())
    f["qc_iso_frag_m2"] = _nanmax(fragment_doublets(v, tol) for v in views)

    # --- chains -------------------------------------------------------------------------------
    f["qc_chain_h2o_n"] = _nanmax(water_chain(v, tol) for v in views)
    f["qc_chain_co_n"] = _nanmax(co_chain(v, tol) for v in views)
    chains = [sugar_chain(v, tol) for v in views]
    usable = [c for c in chains if np.isfinite(c[0])]
    if usable:
        top = max(usable, key=lambda c: (c[0], c[3]))
        f["qc_chain_sugar_n"], f["qc_chain_sugar_mass"] = top[0], top[1]
        rad = [c for c in usable if c[0] > 0 and np.isfinite(c[2])]
        f["qc_chain_sugar_rad_ratio"] = max(rad, key=lambda c: c[3])[2] if rad else float("nan")
    else:
        f["qc_chain_sugar_n"] = f["qc_chain_sugar_mass"] = f["qc_chain_sugar_rad_ratio"] = float("nan")
    f["qc_chain_ch2_ladder"] = _nanmax(ch2_ladder(v, tol) for v in views)

    # --- mass defect, parity, series, sub-formulas (mean over independent spectra) ---------------
    md = [mass_defect_stats(v) for v, k in zip(views, indep) if k]
    for j, name in enumerate(("qc_md_rmd_wmean", "qc_md_rmd_low_minus_high", "qc_md_neg_share",
                              "qc_md_even_share")):
        f[name] = _nanmean(m[j] for m in md)
    f["qc_ev_terpenoid"] = _nanmean(series_share(v, TERPENOID_IONS, tol) for v, k in zip(views, indep) if k)
    f["qc_ev_aromatic"] = _nanmean(series_share(v, AROMATIC_IONS, tol) for v, k in zip(views, indep) if k)

    sfs = [subformula_stats(v, tol) for v in views]
    for key, name in (("explained", "qc_sf_explained_share"), ("cho", "qc_sf_cho_share"),
                      ("need_n", "qc_sf_need_n_share"), ("need_sp", "qc_sf_need_sp_share")):
        f[name] = _nanmean(s[key] for s, k in zip(sfs, indep) if k)
    for key, name in (("min_n", "qc_sf_min_n"), ("min_o", "qc_sf_min_o"), ("min_c", "qc_sf_min_c")):
        f[name] = _nanmax(s[key] for s in sfs)

    est = []
    for v, s, a in zip(views, sfs, r1):
        if np.isfinite(a) and a > 0 and len(s["unique"]) >= 2:
            t = transmission(v, s["unique"], tol)
            if np.isfinite(t) and t > 0.1:
                est.append(a / (0.010816 * min(t, 1.2)))
    f["qc_iso_c_est"] = float(np.clip(np.median(est), 0.0, 100.0)) if est else float("nan")

    # --- adduct chemistry ------------------------------------------------------------------------
    dead, cion = [], []
    for v in views:
        if not v.usable:
            continue
        if v.adduct in LABILE_ADDUCT_LOSS:
            t = v.precursor_mz - chem.formula_mass(LABILE_ADDUCT_LOSS[v.adduct])
            dead.append(window_max(v.mz, v.it, t, tol.fragment_window(t)))
        if v.adduct in ADDUCT_COUNTER_ION:
            t = ion_mz_of(*ADDUCT_COUNTER_ION[v.adduct])
            cion.append(window_max(v.mz, v.it, t, tol.fragment_window(t)))
    f["qc_add_deadduct"] = float(np.sqrt(max(dead))) if dead else float("nan")
    f["qc_add_counterion"] = float(np.sqrt(max(cion))) if cion else float("nan")
    f["qc_add_na_retained"] = cation_retained(views, tol)

    # --- energy behaviour --------------------------------------------------------------------------
    k_h2o = _LI["h2o"]
    low, high, onset = [], [], []
    for v, row in zip(views, loss_ps):
        e = v.single_ce
        if not np.isfinite(e):
            continue
        if np.isfinite(row[k_h2o]):
            (low if e <= 25.0 else high if e >= 50.0 else []).append(np.sqrt(row[k_h2o]))
        if np.nanmax(np.where(np.isnan(row), 0.0, row)) >= 0.05:
            onset.append(e)
    f["qc_ce_h2o_low_minus_high"] = float(np.mean(low) - np.mean(high)) if low and high else float("nan")
    f["qc_ce_first_loss_ev"] = float(min(onset)) if onset else float("nan")

    # --- pairwise differences ------------------------------------------------------------------------
    f["qc_pair_dict_share"] = _nanmean(dict_share(v, tol) for v, k in zip(views, indep) if k)
    any_usable = any(v.usable for v in views)
    f["qc_pair_n_losses"] = float(np.nansum(nl >= 0.2)) if any_usable else float("nan")

    # --- element and class evidence --------------------------------------------------------------------
    zero = lambda x: 0.0 if not np.isfinite(x) else x
    if any_usable:
        a = zero(_best(nl, _LI, N_LOSSES))
        b = zero(_best(io, _II, N_IONS))
        c = zero(f["qc_md_even_share"])
        d = zero(f["qc_sf_need_n_share"])
        f["qc_ev_nitrogen"] = 1.0 - (1.0 - a) * (1.0 - b) * (1.0 - c) * (1.0 - d)
        gl, gi = zero(_best(nl, _LI, GLY_LOSSES)), zero(_best(io, _II, GLY_IONS))
        f["qc_ev_glycoside"] = 1.0 - (1.0 - gl) * (1.0 - 0.7 * gi)
        hits = np.zeros(AA_RESIDUES.size, dtype=bool)
        for v in views:
            hits |= residue_hits(v, tol)
        f["qc_ev_peptide"] = min(1.0, hits.sum() / 3.0)
    else:
        f["qc_ev_nitrogen"] = f["qc_ev_glycoside"] = f["qc_ev_peptide"] = float("nan")
    f["qc_ev_sulfur"] = _nanmax([_best(nl, _LI, S_LOSSES), _best(io, _II, S_IONS)])
    f["qc_ev_phosphorus"] = _nanmax([_best(nl, _LI, P_LOSSES), _best(io, _II, P_IONS)])
    m2 = f["qc_iso_m2_ratio"]
    f["qc_ev_halogen"] = _nanmax([_best(nl, _LI, HAL_LOSSES), _best(io, _II, HAL_IONS),
                                  float(np.clip((m2 - 0.10) / 0.15, 0.0, 1.0)) if np.isfinite(m2) else float("nan"),
                                  f["qc_iso_frag_m2"]])
    cg = (nl[_LI["c4h8o4"]], nl[_LI["c3h6o3"]])
    f["qc_ev_c_glycoside"] = float(min(cg)) if np.isfinite(cg).all() else float("nan")
    f["qc_ev_acyl"] = _nanmax([_best(nl, _LI, ACYL_LOSSES), _best(io, _II, ACYL_IONS)])
    return f


def compute(spectra: pd.DataFrame, tol: MassTol = DEFAULT_TOL) -> pd.DataFrame:
    """One float32 row per molecule_id (first-appearance order), columns FEATURE_NAMES."""
    rows, index = [], []
    if len(spectra):
        for mid, sub in iter_molecules(spectra):
            feats = molecule_features(views_of(sub, tol), tol)
            rows.append([feats[name] for name in FEATURE_NAMES])
            index.append(mid)
    table = pd.DataFrame(np.array(rows, dtype=np.float64).reshape(len(rows), len(FEATURE_NAMES)),
                         index=pd.Index(index, name="molecule_id"), columns=FEATURE_NAMES)
    return table.replace([np.inf, -np.inf], np.nan).astype("float32")


def compute_all(spectra: pd.DataFrame, tol: MassTol = DEFAULT_TOL) -> pd.DataFrame:
    """Every specified column, including dropped ones (diagnostics and pruning only)."""
    rows, index = [], []
    for mid, sub in iter_molecules(spectra):
        feats = molecule_features(views_of(sub, tol), tol)
        rows.append([feats.get(name, np.nan) for name in ALL_NAMES])
        index.append(mid)
    return pd.DataFrame(np.array(rows, dtype=np.float64).reshape(len(rows), len(ALL_NAMES)),
                        index=pd.Index(index, name="molecule_id"), columns=ALL_NAMES).astype("float32")


if __name__ == "__main__":
    import time

    from features.common import sample
    from features.common.paths import SAMPLE_DIR

    q = sample.load_queries()
    t0 = time.time()
    table = compute_all(q)
    dt = time.time() - t0
    out = SAMPLE_DIR / "cache_f2"
    out.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out / "features_all.parquet")
    print(f"{table.shape[0]} molecules x {table.shape[1]} columns in {dt:.1f} s "
          f"({1000 * dt / table.shape[0]:.1f} ms per molecule, {1000 * dt / len(q):.2f} ms per spectrum)")
    ph = compute(sample.load_test_placeholder())
    print("placeholder test:", ph.shape, "all float32:", bool((ph.dtypes == "float32").all()))
