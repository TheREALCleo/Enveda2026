"""F4 (`pm_`): label-free consistency between a molecule's spectra and a candidate.

    compute(spectra, pairs, tol=DEFAULT_TOL, qc=None, cs=None, calibration=None, qa=None)

`spectra` is the test schema; `pairs` has molecule_id, cand_key, smiles (and
optionally formula). `qc` is F2's molecule frame, `cs` F3's candidate frame,
`qa` F1's molecule frame, `calibration` F1's per-adduct table (dict, or None to
read features/f1_qa/calibration.json when it exists). Every definition is in
specs.py; this module never reads labels and never breaks a bond.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from features.common import chem, vocab
from features.common.chem import DEFAULT_TOL, MassTol
from features.common.spectrum import clean_peaks, ce_values
from features.f4_pm import subformula as sf
from features.f4_pm.evmap import CHEMISTRIES, ENTRIES, SUGAR_TYPES
from features.f4_pm.specs import SPECS

ALL_NAMES = [s.name for s in SPECS]                                   # every ledger row, dropped ones too
FEATURE_NAMES = [s.name for s in SPECS if s.status != "dropped"]      # every returned column
RANKER_FEATURES = [s.name for s in SPECS if s.status not in ("dropped", "interface")]

C13 = 1.0033548378
C13_ABUNDANCE = chem.ISOTOPE_M1["C"][1]
# A+2 isotopes that fall inside F2's M+2 window [M+1.990, M+2.000] (CLAIMS.md, F2 -> F4):
# 34S, 37Cl, 81Br, 30Si and 41K from chem.ISOTOPE_M2; 18O at +2.0042 is outside it.
HEAVY_M2 = {el: ab for el, (_, ab) in chem.ISOTOPE_M2.items() if el != "O"}
_CAL_PATH = Path(__file__).resolve().parents[1] / "f1_qa" / "calibration.json"
_CATION_ADDUCTS = ("mna", "mk", "mnh4")
# typed sugar substructure -> the neutral-loss id whose formula is its residue
SUGAR_RESIDUES = {"hexoside_o": "hexose", "hexoside_c": "hexose", "deoxyhexoside": "deoxyhexose",
                  "pentoside": "pentose", "pentoside_n": "pentose", "glucuronide": "hexuronic",
                  "hexnac": "hexnac"}


@dataclass(frozen=True)
class Params:
    """Explicit parameters of the family. Defaults are stated in specs.py."""
    # 1.0: positive-mode m/z carry the electron-mass error seen in the sample (+0.5486 mDa on
    # precursors, frag_offset_mda_pos on fragments). 0.0: the data were corrected (Kaggle staff say
    # the rerun test was, discussion 746954). detect_electron_offset(spectra) decides label-free.
    electron_offset: float = 1.0
    mass_n_sigma: float = 3.0
    mass_sigma_floor_ppm: float = 0.3
    mass_sigma_default_ppm: float = 1.0
    mass_min_n: int = 20
    preset: str = "f01"
    precursor_guard_da: float = 0.5
    frag_offset_mda_pos: float = 0.45
    frag_offset_mda_neg: float = 0.0
    frag_sigma_mda: float = 0.6
    frag_sigma_ppm: float = 3.5
    # (raw-count floor, sigma in mDa), first row whose floor the peak reaches; 1.4826 x the MADs F2
    # measured on the sample (CLAIMS.md 2026-10-09). Used when base_peak_intensity is not null.
    frag_sigma_counts: tuple = ((1e5, 0.36), (1e4, 0.53), (3e3, 0.74), (1e3, 0.92), (5e2, 1.33), (0.0, 1.9))
    frag_sigma_ppm_counts: float = 2.5
    iso_transmitted: float = 0.9
    iso_heavy_min: float = 0.25
    strong_peak: float = 0.05
    top_k: int = 5
    decoy_shifts: tuple = (-3, -2, -1, 1, 2, 3)
    decoy_step: float = 2.5
    min_expl_for_mad: int = 3
    iso_floor: float = 0.05
    ev_count_min: float = 0.3
    ratio_clip: float = 3.0


DEFAULT_PARAMS = Params()


# ----------------------------------------------------------------------------- inputs
def _composition_from_smiles(smiles):
    """(composition, net formal charge) or None when the SMILES does not parse."""
    try:
        from rdkit import Chem
        from rdkit import RDLogger
        RDLogger.DisableLog("rdApp.*")
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    except Exception:
        mol = None
    if mol is None:
        return None
    comp: dict[str, int] = {}
    charge = 0
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        comp[sym] = comp.get(sym, 0) + 1
        nh = atom.GetTotalNumHs()
        if nh:
            comp["H"] = comp.get("H", 0) + nh
        charge += atom.GetFormalCharge()
    if not comp or any(el not in chem.MONO for el in comp):
        return None
    return comp, charge


def _composition(row_formula, smiles):
    if isinstance(row_formula, str) and row_formula:
        try:
            return dict(chem.parse_formula(row_formula)), 0
        except ValueError:
            pass
    return _composition_from_smiles(smiles)


class _Calibration:
    """Per-adduct precursor offset and sigma (ppm) with polarity and default fallbacks.

    Offsets are used as F1 calibrated them on the sample, where positive-mode m/z carry the
    electron-mass error. With Params.electron_offset = k < 1 the part (1 - k) * ELECTRON / m/z
    is taken back out of every positive-mode offset, at the m/z of the precursor at hand
    (the error is constant in Da, so it is 2.2 ppm at m/z 250 and 0.6 ppm at m/z 900).
    """

    def __init__(self, table, tol: MassTol, p: Params):
        self.tol, self.p = tol, p
        self.exact: dict[str, tuple[float, float]] = {}
        pooled = {1: [], -1: []}
        for name, rec in (table or {}).items():
            if not isinstance(rec, dict):
                continue
            off = rec.get("offset_ppm", rec.get("median_ppm", rec.get("median")))
            mad = rec.get("mad_ppm", rec.get("mad"))
            n = rec.get("n", 0) or 0
            try:
                sign = 1 if chem.parse_adduct(name).charge > 0 else -1
                off, mad, n = float(off), float(mad), float(n)
            except (TypeError, ValueError):
                continue
            ok = rec.get("reliable") if "reliable" in rec else n >= p.mass_min_n
            if not ok or not np.isfinite(off) or not np.isfinite(mad):
                continue
            self.exact[name] = (off, self._sigma(mad))
            pooled[sign].append((off, mad, n))
        self.pol: dict[int, tuple[float, float]] = {}
        for sign, rows in pooled.items():
            if rows:
                a = np.array(rows)
                w = a[:, 2] / a[:, 2].sum() if a[:, 2].sum() > 0 else np.full(len(a), 1 / len(a))
                self.pol[sign] = (float(a[:, 0] @ w), self._sigma(float(a[:, 1] @ w)))

    def _sigma(self, mad):
        return max(1.4826 * mad, self.p.mass_sigma_floor_ppm)

    def get(self, adduct: chem.Adduct, mz: float):
        """(offset in ppm at this m/z, sigma in ppm)."""
        hit = self.exact.get(adduct.name)
        if hit is None:
            hit = self.pol.get(1 if adduct.charge > 0 else -1)
        if hit is None:
            return self.tol.precursor_offset_ppm, self.p.mass_sigma_default_ppm
        off, sigma = hit
        if adduct.charge > 0 and self.p.electron_offset != 1.0:
            off -= (1.0 - self.p.electron_offset) * chem.ELECTRON / mz * 1e6
        return off, sigma


def detect_electron_offset(spectra: pd.DataFrame, min_molecules: int = 20) -> dict:
    """Label-free check for the positive-mode electron-mass error.

    For every molecule seen in both polarities: neutral mass from its positive adducts minus
    neutral mass from its negative adducts (per-polarity medians of per-adduct median m/z).
    The median of that gap is about +0.55 mDa when positive m/z carry the error and about 0
    when they do not. Returns gap_mda, n and electron_offset (1.0, 0.0, or None when fewer
    than min_molecules molecules have both polarities); pass it on as
    Params(electron_offset=...). Same quantity as features.f1_qa.calibrate.polarity_gap.
    """
    gaps = []
    for _, sub in spectra.groupby("molecule_id", sort=False):
        est = {1: [], -1: []}
        for adduct, pmz in sub.groupby("adduct").precursor_mz.median().items():
            try:
                ad = chem.parse_adduct(adduct)
            except (ValueError, AttributeError):
                continue
            if np.isfinite(pmz):
                est[1 if ad.charge > 0 else -1].append(ad.neutral_mass(float(pmz)))
        if est[1] and est[-1]:
            gaps.append((np.median(est[1]) - np.median(est[-1])) * 1e3)
    gap = float(np.median(gaps)) if gaps else float("nan")
    decided = None if len(gaps) < min_molecules else float(gap > chem.ELECTRON * 1e3 / 2)
    return dict(gap_mda=gap, n=len(gaps), electron_offset=decided)


def _load_calibration(calibration):
    if calibration is not None:
        return calibration
    try:
        return json.loads(_CAL_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


class _Spec:
    __slots__ = ("adduct", "sign", "precursor_mz", "independent", "mz", "it", "w", "ce", "bpi")


def _window(mz, tol: MassTol):
    return np.maximum(tol.fragment_abs, np.asarray(mz, dtype=np.float64) * tol.fragment_ppm * 1e-6)


def _drop_c13(mz, it, w):
    """Drop peaks that sit one 13C spacing above a more intense peak."""
    if len(mz) < 2:
        return mz, it, w
    lo = np.searchsorted(mz, mz - C13 - w, side="left")
    hi = np.searchsorted(mz, mz - C13 + w, side="right")
    keep = np.ones(len(mz), dtype=bool)
    for i in np.nonzero(hi > lo)[0]:
        if it[lo[i]:hi[i]].max() > it[i]:
            keep[i] = False
    return mz[keep], it[keep], w[keep]


def _prepare_molecule(sub: pd.DataFrame, tol: MassTol, p: Params) -> list:
    """Usable spectra of one molecule with cleaned fragment peaks."""
    specs = []
    for r in sub.itertuples(index=False):
        try:
            adduct = chem.parse_adduct(r.adduct)
            pmz = float(r.precursor_mz)
        except (ValueError, TypeError, AttributeError):
            continue
        if not np.isfinite(pmz) or pmz <= 0:
            continue
        s = _Spec()
        s.adduct, s.sign, s.precursor_mz = adduct, (1 if adduct.charge > 0 else -1), pmz
        s.ce = tuple(sorted({round(float(x) * 2) / 2 for x in ce_values(r.collision_energy_ev)}))
        try:
            s.bpi = float(r.base_peak_intensity)
        except (TypeError, ValueError, AttributeError):
            s.bpi = np.nan
        try:
            mzs = r.ms2_mzs if r.ms2_mzs is not None else []
            its = r.ms2_normalized_intensities if r.ms2_normalized_intensities is not None else []
            mz, it = clean_peaks(mzs, its, pmz, p.preset)
        except (ValueError, TypeError):
            mz, it = np.zeros(0), np.zeros(0)
        keep = mz < pmz - p.precursor_guard_da
        mz, it = mz[keep], it[keep]
        s.mz, s.it, s.w = _drop_c13(mz, it, _window(mz, tol))
        specs.append(s)
    singles: dict[str, set] = {}
    for s in specs:
        if len(s.ce) == 1:
            singles.setdefault(s.adduct.name, set()).add(s.ce[0])
    for s in specs:
        s.independent = not (len(s.ce) >= 2 and set(s.ce) <= singles.get(s.adduct.name, set()))
    return specs


# ----------------------------------------------------------------------------- formula level
def _mass_features(specs, mass, cal: _Calibration, tol: MassTol, p: Params) -> dict:
    out = {}
    if not specs:
        return out
    groups: dict[str, list] = {}
    raw = []
    for s in specs:
        groups.setdefault(s.adduct.name, []).append(s)
        raw.append(chem.ppm(s.precursor_mz, s.adduct.ion_mz(mass)))
    e, sig, sign, core = [], [], [], []
    for name, members in groups.items():
        adduct = members[0].adduct
        pmz = float(np.median([m.precursor_mz for m in members]))
        off, sg = cal.get(adduct, pmz)
        e.append(chem.ppm(pmz, adduct.ion_mz(mass)) - off)
        sig.append(sg)
        sign.append(members[0].sign)
        core.append(name in ("[M+H]+", "[M-H]-"))
    e, sig, sign, core = np.array(e), np.array(sig), np.array(sign), np.array(core)
    z = e / sig

    def pooled_abs_z(mask):
        if not mask.any():
            return np.nan
        wt = 1.0 / sig[mask] ** 2
        return float(abs((e[mask] * wt).sum()) / np.sqrt(wt.sum()))

    wt = 1.0 / sig ** 2
    within = (np.abs(z) <= p.mass_n_sigma) & (np.abs(e) <= tol.precursor_ppm)
    out["pm_mass_ppm"] = float((e * wt).sum() / wt.sum())
    out["pm_mass_abs_ppm"] = abs(out["pm_mass_ppm"])
    out["pm_mass_ppm_raw"] = float(np.median(raw))
    out["pm_mass_abs_z"] = pooled_abs_z(np.ones(len(e), bool))
    out["pm_mass_chi2"] = float(np.mean(z ** 2))
    out["pm_mass_z_max"] = float(np.abs(z).max())
    out["pm_mass_frac_within"] = float(within.mean())
    out["pm_mass_n_within"] = float(within.sum())
    zp, zn = pooled_abs_z(sign > 0), pooled_abs_z(sign < 0)
    out["pm_mass_abs_z_pos"], out["pm_mass_abs_z_neg"] = zp, zn
    if np.isfinite(zp) and np.isfinite(zn):
        out["pm_mass_pol_agree"] = float(zp <= p.mass_n_sigma and zn <= p.mass_n_sigma)
    out["pm_mass_abs_z_core"] = pooled_abs_z(core)
    return out


def _iso_features(ions, m1, m2, p: Params, c_est=np.nan, frag_m2=np.nan, m2_ions=None) -> dict:
    """ions: valid ion compositions of the usable spectra; m2_ions: those F2 reads M+2 from
    (positive mode, no potassium); m1, m2, c_est, frag_m2: F2's values."""
    out = {}
    if not ions:
        return out
    t1 = float(np.mean([chem.isotope_ratios(c)[0] for c in ions]))
    heavy_of = lambda c: sum(n * HEAVY_M2[el] for el, n in c.items() if el in HEAVY_M2 and n > 0)
    heavy = float(np.mean([heavy_of(c) for c in (m2_ions or ions)]))
    if np.isfinite(m1):
        out["pm_iso_m1_err"] = m1 - t1
        out["pm_iso_m1_abs_err"] = abs(m1 - t1)
        if m1 > 0 and t1 > 0:
            out["pm_iso_m1_abs_logratio"] = abs(float(np.log(m1 / t1)))
    if np.isfinite(m2):
        out["pm_iso_m2_err"] = m2 - heavy
        out["pm_iso_m2_abs_err"] = abs(m2 - heavy)
        out["pm_iso_heavy_match"] = 1.0 - min(1.0, abs(m2 - heavy) / max(p.iso_floor, heavy, m2))
        if np.isfinite(m1) and m1 > 0 and t1 > 0:
            out["pm_iso_m2m1_err"] = m2 / m1 - heavy / t1
        if np.isfinite(m1):
            passed = m1 >= p.iso_transmitted * t1 and heavy >= p.iso_heavy_min
            out["pm_iso_heavy_missing"] = max(0.0, heavy - m2) if passed else 0.0
    if np.isfinite(m1) and np.isfinite(m2):
        out["pm_iso_pattern_dist"] = float(np.hypot(m1 - t1, m2 - heavy))
    if np.isfinite(c_est):
        out["pm_iso_c_est_err"] = c_est - t1 / C13_ABUNDANCE
        out["pm_iso_c_est_abs_err"] = abs(out["pm_iso_c_est_err"])
    if np.isfinite(frag_m2):
        has = any(c.get("Cl", 0) + c.get("Br", 0) > 0 for c in ions)
        out["pm_iso_frag_heavy_net"] = frag_m2 if has else -frag_m2
    return out


def _frag_sigma(mz, counts, p: Params):
    """Standard deviation (mDa) of the fragment mass error for peaks at mz with raw counts."""
    if np.all(np.isfinite(counts)) and len(p.frag_sigma_counts):
        sc = np.full(len(mz), p.frag_sigma_counts[-1][1])
        for floor, sig in reversed(p.frag_sigma_counts):
            sc = np.where(counts >= floor, sig, sc)
        return np.sqrt(sc ** 2 + (p.frag_sigma_ppm_counts * mz * 1e-3) ** 2)
    return np.sqrt(p.frag_sigma_mda ** 2 + (p.frag_sigma_ppm * mz * 1e-3) ** 2)


def _fx_features(specs, comp, tol: MassTol, p: Params) -> dict:
    rows = []          # per-spectrum scalars
    all_i, all_ppm, all_d, all_n = [], [], [], []
    shifts = np.asarray(p.decoy_shifts, dtype=np.float64)
    for s in specs:
        if not s.independent or len(s.mz) == 0:
            continue
        grid = sf.grid_for(s.adduct.ion_composition(comp), s.sign)
        if grid is None:
            continue
        a = sf.assign(grid, s.mz, s.w)
        it, e = s.it, a.explained
        tot = it.sum()
        ie = it[e]
        resid_mda = a.resid[e] * 1e3
        off = p.electron_offset * p.frag_offset_mda_pos if s.sign > 0 else p.frag_offset_mda_neg
        d = resid_mda - off
        sigma = _frag_sigma(s.mz[e], ie * s.bpi, p)
        soft = float((ie * np.exp(-0.5 * (d / sigma) ** 2)).sum() / tot)
        order = np.argsort(-it, kind="stable")[: p.top_k]
        hi = s.mz >= 0.5 * s.precursor_mz
        dec = (s.mz[:, None] + shifts[None, :] * p.decoy_step * s.w[:, None]).ravel()
        dec_ok = sf.explained_only(grid, dec, _window(dec, tol)).reshape(len(s.mz), len(shifts))
        row = dict(
            sign=s.sign,
            int_share=float(ie.sum() / tot), peak_share=float(e.mean()), soft=soft,
            ee=float(it[a.tier <= sf.TIER_EE_OTHER].sum() / tot),
            oe=float(it[a.tier == sf.TIER_OE].sum() / tot),
            sens=float(it[a.tier == sf.TIER_EE_SENSIBLE].sum() / tot),
            max_unexpl=float(it[~e].max()) if (~e).any() else 0.0,
            n_strong=float(((~e) & (it >= p.strong_peak)).sum()),
            top_unexpl=float((~e[order]).mean()),
            chance=float((it[:, None] * dec_ok).sum() / (len(shifts) * tot)),
            hi=float(it[hi & e].sum() / it[hi].sum()) if hi.any() else np.nan,
            rdbe_over=float(ie[a.rdbe[e] > grid.total_rdbe + 1.0 + 1e-9].sum() / ie.sum()) if e.any() else np.nan,
            mad=np.nan,
        )
        for cls in sf.ELEMENT_CLASSES:
            row["need_" + cls] = float(it[a.need[cls]].sum() / tot)
        if e.sum() >= p.min_expl_for_mad:
            row["mad"] = float(np.median(np.abs(resid_mda - np.median(resid_mda))))
        rows.append(row)
        all_i.append(ie)
        all_ppm.append(np.abs(a.resid[e] / s.mz[e]) * 1e6)
        all_d.append(np.abs(d))
        all_n.append(a.n_expl[e])
    if not rows:
        return {}
    t = pd.DataFrame(rows)

    def stat(series, how):
        v = series.to_numpy(dtype=np.float64)
        v = v[np.isfinite(v)]
        return float(getattr(np, how)(v)) if v.size else np.nan

    out = {
        "pm_fx_int_share": t.int_share.mean(), "pm_fx_peak_share": t.peak_share.mean(),
        "pm_fx_int_share_min": t.int_share.min(), "pm_fx_soft_share": t.soft.mean(),
        "pm_fx_soft_share_min": t.soft.min(),
        "pm_fx_soft_share_pos": stat(t.soft[t.sign > 0], "mean"),
        "pm_fx_soft_share_neg": stat(t.soft[t.sign < 0], "mean"),
        "pm_fx_ee_share": t.ee.mean(), "pm_fx_oe_share": t.oe.mean(),
        "pm_fx_sensible_loss_share": t.sens.mean(), "pm_fx_max_unexpl": t.max_unexpl.max(),
        "pm_fx_n_unexpl_strong": t.n_strong.mean(), "pm_fx_top5_unexpl": t.top_unexpl.mean(),
        "pm_fx_mda_mad": stat(t["mad"], "median"), "pm_fx_chance_share": t.chance.mean(),
        "pm_fx_excess_share": t.int_share.mean() - t.chance.mean(),
        "pm_fx_int_share_hi": stat(t.hi, "mean"), "pm_fx_rdbe_over_share": stat(t.rdbe_over, "mean"),
    }
    wi = np.concatenate(all_i)
    if wi.size and wi.sum() > 0:
        out["pm_fx_abs_ppm"] = float((np.concatenate(all_ppm) * wi).sum() / wi.sum())
        out["pm_fx_abs_mda"] = float((np.concatenate(all_d) * wi).sum() / wi.sum())
        out["pm_fx_n_expl_per_peak"] = float(np.concatenate(all_n).mean())
    has = {"hetero": any(el not in ("C", "H", "O") for el, n in comp.items() if n > 0),
           "n": comp.get("N", 0) > 0, "sp": comp.get("S", 0) + comp.get("P", 0) > 0,
           "hal": sum(comp.get(x, 0) for x in ("F", "Cl", "Br", "I")) > 0}
    names = {"hetero": "pm_fx_need_hetero_share", "n": "pm_fx_need_n_share",
             "sp": "pm_fx_need_sp_share", "hal": "pm_fx_need_halogen_share"}
    for cls, name in names.items():
        if has[cls]:
            out[name] = t["need_" + cls].mean()
    return {k: float(v) for k, v in out.items()}


_LOSS_COMPS = None
_ION_COMPS = None


def _vocab_comps():
    global _LOSS_COMPS, _ION_COMPS
    if _LOSS_COMPS is None or len(_LOSS_COMPS) != len(vocab.NEUTRAL_LOSSES):
        _LOSS_COMPS = {k: chem.parse_formula(f) for k, f in vocab.NEUTRAL_LOSSES.items()}
    if _ION_COMPS is None or len(_ION_COMPS) != len(vocab.DIAGNOSTIC_IONS):
        _ION_COMPS = {k: (chem.parse_formula(f), 1 if pol == "+" else -1)
                      for k, (f, pol) in vocab.DIAGNOSTIC_IONS.items()}
    return _LOSS_COMPS, _ION_COMPS


def _contained(part, wholes):
    return any(all(w.get(el, 0) >= n for el, n in part.items()) for w in wholes)


def _formula_evidence(ions_signed, qc_row) -> dict:
    """ions_signed: [(ion composition, sign)] of usable spectra; qc_row: dict of F2 columns."""
    out = {}
    if qc_row is None or not ions_signed:
        return out
    losses, dions = _vocab_comps()
    every = [c for c, _ in ions_signed]
    tot = ok = worst = 0.0
    seen = False
    for k, lc in losses.items():
        s = qc_row.get("qc_nl_" + k, np.nan)
        if not np.isfinite(s):
            continue
        seen = True
        tot += s
        if _contained(lc, every):
            ok += s
        else:
            worst = max(worst, s)
    if seen:
        out["pm_ev_loss_formula_conflict"] = worst
        if tot > 0:
            out["pm_ev_loss_formula_share"] = ok / tot
    worst, seen = 0.0, False
    for k, (ic, sign) in dions.items():
        s = qc_row.get("qc_ion_" + k, np.nan)
        if not np.isfinite(s):
            continue
        seen = True
        if not _contained(ic, [c for c, sg in ions_signed if sg == sign]):
            worst = max(worst, s)
    if seen:
        out["pm_ev_ion_formula_conflict"] = worst
    return out


# ----------------------------------------------------------------------------- pair level (vectorised)
def _col(frame, name, n):
    if frame is not None and name in frame.columns:
        return frame[name].to_numpy(dtype=np.float64)
    return np.full(n, np.nan)


def _nansum_cols(frame, names, n):
    """Row-wise sum over the columns that exist; NaN where none exists or all are NaN."""
    cols = [frame[c].to_numpy(dtype=np.float64) for c in names if frame is not None and c in frame.columns]
    if not cols:
        return np.full(n, np.nan)
    a = np.vstack(cols)
    return np.where(np.isfinite(a).any(axis=0), np.nansum(a, axis=0), np.nan)


def _nanmax_rows(arrs, n):
    if not arrs:
        return np.full(n, np.nan)
    a = np.vstack(arrs)
    valid = np.isfinite(a).any(axis=0)
    return np.where(valid, np.max(np.where(np.isfinite(a), a, -np.inf), axis=0), np.nan)


def _entry_state(key, qcf, csf, n):
    """(s, present, neutral, valid) arrays for one entry."""
    ent = ENTRIES[key]
    s = _col(qcf, "qc_" + key, n)
    names = ["cs_n_" + x for x in ent.producers]
    if ent.mode == "all":
        if csf is None or any(c not in csf.columns for c in names):
            cnt = np.full(n, np.nan)
        else:
            cnt = np.min(np.vstack([csf[c].to_numpy(dtype=np.float64) for c in names]), axis=0)
    else:
        cnt = _nansum_cols(csf, names, n)
    present = np.isfinite(cnt) & (cnt >= ent.min_count)
    also = _nansum_cols(csf, ["cs_n_" + x for x in ent.also], n) if ent.also else np.full(n, np.nan)
    neutral = ~present & np.isfinite(also) & (also >= ent.also_min)
    return s, present, neutral, np.isfinite(cnt)


def _evidence_features(qcf, csf, n, p: Params) -> dict:
    out = {}
    if qcf is None or csf is None:
        return out
    aw, cw, ag, cf, misses = [], [], [], [], []
    for chemi in CHEMISTRIES:
        A, C, AW, CW, S_present = [], [], [], [], []
        any_present = np.zeros(n, bool)
        any_valid = np.zeros(n, bool)
        for key in chemi.keys:
            ent = ENTRIES[key]
            s, present, neutral, valid = _entry_state(key, qcf, csf, n)
            ok = valid & np.isfinite(s)
            a = np.where(ok, np.where(present, s, 0.0), np.nan)
            c = np.where(ok, np.where(~present & ~neutral, s, 0.0), np.nan)
            A.append(a); C.append(c)
            AW.append(a * ent.w_agree); CW.append(c * ent.w_conflict)
            any_valid |= valid
            any_present |= present
            S_present.append(np.where(present & np.isfinite(s), s, np.nan))
        agree, conflict = _nanmax_rows(A, n), _nanmax_rows(C, n)
        if chemi.net_col:
            out[f"pm_ev_{chemi.name}_net"] = agree - conflict
        ag.append(agree); cf.append(conflict)
        aw.append(_nanmax_rows(AW, n)); cw.append(_nanmax_rows(CW, n))
        if chemi.miss_col or chemi.w_miss > 0:
            smax = _nanmax_rows(S_present, n)
            miss = np.where(~any_valid, np.nan, np.where(~any_present, 0.0, 1.0 - smax))
            if chemi.miss_col:
                out[f"pm_ev_{chemi.name}_miss"] = miss
            if chemi.w_miss > 0:
                misses.append(miss * chemi.w_miss)
    AW, CW, AG, CF = np.vstack(aw), np.vstack(cw), np.vstack(ag), np.vstack(cf)
    valid = np.isfinite(AW).any(axis=0)
    at = np.where(valid, np.nansum(AW, axis=0), np.nan)
    ct = np.where(valid, np.nansum(CW, axis=0), np.nan)
    out["pm_ev_agree_total"], out["pm_ev_conflict_total"] = at, ct
    out["pm_ev_conflict_max"] = np.where(valid, np.nanmax(np.where(np.isfinite(CW), CW, 0.0), axis=0), np.nan)
    out["pm_ev_n_conflict"] = np.where(valid, (np.nan_to_num(CF) >= p.ev_count_min).sum(axis=0), np.nan)
    out["pm_ev_n_agree"] = np.where(valid, (np.nan_to_num(AG) >= p.ev_count_min).sum(axis=0), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["pm_ev_agree_share"] = np.where((at + ct) > 0, at / (at + ct), np.nan)
    if misses:
        M = np.vstack(misses)
        out["pm_ev_miss_total"] = np.where(np.isfinite(M).any(axis=0), np.nansum(M, axis=0), np.nan)
    ev_n, pr_n = np.zeros(n), np.zeros(n)
    ev_ok, pr_ok = np.zeros(n, bool), np.zeros(n, bool)
    for keys, prods in SUGAR_TYPES.values():
        s = _nanmax_rows([_col(qcf, "qc_" + k, n) for k in keys], n)
        g = _nansum_cols(csf, ["cs_n_" + x for x in prods], n)
        ev_ok |= np.isfinite(s); pr_ok |= np.isfinite(g)
        ev_n += np.nan_to_num(s) >= p.ev_count_min
        pr_n += np.nan_to_num(g) > 0
    out["pm_ev_sugar_type_gap"] = np.where(ev_ok & pr_ok, ev_n - pr_n, np.nan)
    return out


def _cross_features(qcf, csf, n) -> dict:
    """F2's chain counts and series shares against F3's counts and skeleton descriptors."""
    out = {}
    if qcf is None or csf is None:
        return out
    with np.errstate(invalid="ignore"):
        w_sites = _nansum_cols(csf, ["cs_n_oh_aliphatic", "cs_n_cooh"], n)
        out["pm_ev_water_chain_deficit"] = np.maximum(0.0, _col(qcf, "qc_chain_h2o_n", n) - w_sites)
        out["pm_ev_sugar_chain_gap"] = _col(qcf, "qc_chain_sugar_n", n) - _col(csf, "cs_n_sugar_any", n)
        typed = np.zeros(n)
        glycan = np.zeros(n)
        seen = np.zeros(n, bool)
        for sub, loss in SUGAR_RESIDUES.items():
            c = _col(csf, "cs_n_" + sub, n)
            seen |= np.isfinite(c)
            typed += np.nan_to_num(c)
            glycan += np.nan_to_num(c) * chem.formula_mass(vocab.NEUTRAL_LOSSES[loss])
        extra = np.maximum(0.0, np.nan_to_num(_col(csf, "cs_n_sugar_any", n)) - typed)
        glycan += extra * chem.formula_mass(vocab.NEUTRAL_LOSSES["pentose"])
        gap = (_col(qcf, "qc_chain_sugar_mass", n) - glycan) / chem.formula_mass(vocab.NEUTRAL_LOSSES["hexose"])
        out["pm_ev_sugar_mass_gap"] = np.where(seen, gap, np.nan)
        n_def = np.maximum(0.0, _col(qcf, "qc_sf_min_n", n) - _col(csf, "cs_f_n_n", n))
        o_def = np.maximum(0.0, _col(qcf, "qc_sf_min_o", n) - _col(csf, "cs_f_n_o", n))
        out["pm_ev_floor_deficit"] = n_def + o_def
        co_sites = _nansum_cols(csf, ["cs_n_" + x for x in ("ketone", "aldehyde", "lactone", "oh_phenol",
                                                              "cooh", "ester", "amide")], n)
        out["pm_ev_co_chain_deficit"] = np.maximum(0.0, _col(qcf, "qc_chain_co_n", n) - co_sites)
        arom = _col(csf, "cs_sk_n_arom_rings", n)
        s = _col(qcf, "qc_ev_aromatic", n)
        out["pm_ev_aromatic_net"] = np.where(np.isfinite(arom), np.where(arom > 0, s, -s), np.nan)
        out["pm_ev_terpenoid_fsp3"] = _col(qcf, "qc_ev_terpenoid", n) * (2.0 * _col(csf, "cs_sk_fsp3", n) - 1.0)
        amide = _col(csf, "cs_n_amide", n)
        s = _col(qcf, "qc_ev_peptide", n)
        out["pm_ev_peptide_net"] = np.where(np.isfinite(amide), np.where(amide >= 2, s, -s), np.nan)
    return out


def _adduct_features(qaf, csf, k_pos, k_all, n, p: Params) -> dict:
    out = {}
    base = _col(csf, "cs_ion_n_basic_n", n)
    acid = _col(csf, "cs_ion_acid_class", n)
    hbd = _col(csf, "cs_ion_n_hbd", n)
    chel = _col(csf, "cs_ion_n_chelate", n)
    clip = p.ratio_clip

    def gate(cond, value, *needs):
        """value where cond is true and every needed array is finite; NaN elsewhere."""
        ok = np.asarray(cond, dtype=bool)
        for a in needs:
            ok &= np.isfinite(a)
        return np.where(ok, np.asarray(value, dtype=np.float64), np.nan)

    if csf is not None:
        sites = _nansum_cols(csf, ["cs_n_oh_aliphatic", "cs_n_cooh"], n)
        with np.errstate(invalid="ignore", divide="ignore"):
            out["pm_ad_dehyd_site_deficit"] = gate(k_all > 0, np.maximum(0.0, k_all - sites) / k_all, sites)
    if qaf is None or csf is None:
        return out
    q = lambda name: _col(qaf, "qa_" + name, n)
    cat = _nanmax_rows([q("cmp_has_" + a) for a in _CATION_ADDUCTS], n)
    alkali = _nanmax_rows([q("cmp_has_mna"), q("cmp_has_mk")], n)
    anion = _nanmax_rows([q("cmp_has_mfa"), q("cmp_has_mcl")], n)
    n_neg, n_pos = q("cmp_n_neg"), q("cmp_n_pos")
    # F1 dropped qa_cmp_pos_no_protonated / _neg_no_deprotonated as exact functions of these.
    no_h = (n_pos > 0) & (q("cmp_has_mh") == 0) & (k_pos == 0)
    no_deprot = (n_neg > 0) & (q("cmp_has_mh_neg") == 0)
    out["pm_ad_cat_noh_base"] = gate(cat == 1, no_h & (base > 0), base)
    r = _nanmax_rows([q("sig_logratio_na_h"), q("sig_logratio_nh4_h")], n)
    out["pm_ad_cat_ratio_base"] = gate(np.isfinite(r), np.where(base > 0, (np.clip(r, -clip, clip) + clip) / (2 * clip), 0.0), base)
    out["pm_ad_cat_no_chelate"] = gate(alkali == 1, chel == 0, chel)
    out["pm_ad_deprot_acid_gap"] = gate(q("cmp_has_mh_neg") == 1, 1.0 - np.minimum(acid, 3.0) / 3.0, acid)
    out["pm_ad_anion_noh_acid"] = gate(anion == 1, no_deprot & (acid >= 3), acid)
    r = q("sig_logratio_fa_mh")
    out["pm_ad_anion_ratio_acid"] = gate(np.isfinite(r), np.where(acid >= 3, (np.clip(r, -clip, clip) + clip) / (2 * clip), 0.0), acid)
    out["pm_ad_anion_no_donor"] = gate(anion == 1, hbd == 0, hbd)
    out["pm_ad_neg_seen_base_only"] = gate(n_neg > 0, (base > 0) & (acid < 2), base, acid)
    out["pm_ad_neg_absent_acid"] = gate(n_neg == 0, acid >= 3, acid)
    out["pm_ad_pos_absent_base"] = gate(n_pos == 0, base > 0, base)
    r = q("sig_logratio_neg_pos")
    cls = np.where((acid >= 2) & (base == 0), 1.0, np.where((base > 0) & (acid < 2), -1.0, 0.0))
    out["pm_ad_polarity_ratio_site"] = gate(np.isfinite(r), np.clip(r, -clip, clip) / clip * cls, base, acid)
    return out


def _by_key(frame, key, values):
    """Reindex an optional frame (indexed by key or carrying it as a column) onto values."""
    if frame is None:
        return None
    f = frame
    if key in f.columns:
        f = f.set_index(key)
    elif isinstance(f.index, pd.MultiIndex) and key in f.index.names:
        f = f.reset_index().set_index(key)
    f = f[~f.index.duplicated(keep="first")]
    num = f.select_dtypes(include=[np.number, bool])
    return num.reindex(values).reset_index(drop=True)


# ----------------------------------------------------------------------------- entry point
def compute(spectra: pd.DataFrame, pairs: pd.DataFrame, tol: MassTol = DEFAULT_TOL, qc=None, cs=None,
            calibration=None, qa=None, params: Params = DEFAULT_PARAMS,
            include_dropped: bool = False) -> pd.DataFrame:
    """Float32 frame indexed by (molecule_id, cand_key) with the columns FEATURE_NAMES.

    include_dropped=True returns every ledger row instead (ALL_NAMES); rows that were folded
    into another column before being implemented come back as NaN. Diagnostics only.
    """
    p = params
    names = ALL_NAMES if include_dropped else FEATURE_NAMES
    n = len(pairs)
    index = pd.MultiIndex.from_arrays([pairs["molecule_id"].to_numpy(), pairs["cand_key"].to_numpy()],
                                      names=["molecule_id", "cand_key"])
    data = {name: np.full(n, np.nan) for name in ALL_NAMES}
    if n == 0:
        return pd.DataFrame(data, index=index, dtype="float32")[names]
    cal = _Calibration(_load_calibration(calibration), tol, p)
    mids = pairs["molecule_id"].to_numpy()
    smiles = pairs["smiles"].to_numpy() if "smiles" in pairs.columns else np.full(n, None)
    formulas = pairs["formula"].to_numpy() if "formula" in pairs.columns else np.full(n, None)

    # candidate compositions, cached by (formula, smiles)
    comp_cache: dict = {}
    comps, comp_keys = [], []
    for f, smi in zip(formulas, smiles):
        ck = (f if isinstance(f, str) else None, smi if isinstance(smi, str) else None)
        if ck not in comp_cache:
            comp_cache[ck] = _composition(*ck)
        got = comp_cache[ck]
        comps.append(got)
        comp_keys.append(None if got is None else (sf.hill(got[0]), got[1]))

    qc_rows = None
    if qc is not None:
        f = qc.set_index("molecule_id") if "molecule_id" in qc.columns else qc
        f = f[~f.index.duplicated(keep="first")]
        qc_rows = {k: v for k, v in zip(f.index, f.to_dict("records"))}

    by_mol = dict(tuple(spectra.groupby("molecule_id", sort=False))) if len(spectra) else {}
    rows_of: dict = {}
    for i, m in enumerate(mids):
        rows_of.setdefault(m, []).append(i)
    k_pos, k_all = np.zeros(n), np.zeros(n)

    for m, rows in rows_of.items():
        specs = _prepare_molecule(by_mol[m], tol, p) if m in by_mol else []
        waters = [(-dict(s.adduct.delta).get("O", 0), s.sign) for s in specs]
        kp = max([w for w, sg in waters if sg > 0 and w > 0], default=0)
        ka = max([w for w, _ in waters if w > 0], default=0)
        qrow = qc_rows.get(m) if qc_rows is not None else None
        m1 = qrow.get("qc_iso_m1_ratio", np.nan) if qrow else np.nan
        m2 = qrow.get("qc_iso_m2_ratio", np.nan) if qrow else np.nan
        m1 = float(m1) if m1 is not None else np.nan
        m2 = float(m2) if m2 is not None else np.nan
        c_est = float(qrow.get("qc_iso_c_est", np.nan)) if qrow else np.nan
        frag_m2 = float(qrow.get("qc_iso_frag_m2", np.nan)) if qrow else np.nan
        # pool context
        keys = [comp_keys[i] for i in rows]
        known = [k for k in keys if k is not None]
        counts = pd.Series(known).value_counts() if known else pd.Series(dtype=float)
        done: dict = {}
        for i in rows:
            k_pos[i], k_all[i] = kp, ka
            data["pm_pool_log_size"][i] = np.log10(len(rows))
            data["pm_pool_n_formulas"][i] = len(counts)
            ck = comp_keys[i]
            if ck is None:
                continue
            data["pm_pool_formula_share"][i] = counts[ck] / len(rows)
            data["pm_pool_formula_count"][i] = np.log10(counts[ck])
            if ck not in done:
                comp, charge = comps[i]
                vals: dict = {}
                if specs:
                    mass = chem.composition_mass(comp) - charge * chem.ELECTRON
                    ions = [(s.adduct.ion_composition(comp), s.sign) for s in specs]
                    valid = [(c, sg) for c, sg in ions if all(v >= 0 for v in c.values())]
                    vals.update(_mass_features(specs, mass, cal, tol, p))
                    m2_ions = [c for (c, sg), sp in zip(ions, specs)
                               if sg > 0 and all(v >= 0 for v in c.values()) and "K" not in dict(sp.adduct.delta)]
                    vals.update(_iso_features([c for c, _ in valid], m1, m2, p, c_est, frag_m2, m2_ions))
                    vals.update(_fx_features(specs, comp, tol, p))
                    vals.update(_formula_evidence(valid, qrow))
                    vals["pm_ad_ion_impossible"] = 1.0 - len(valid) / len(ions)
                done[ck] = vals
            for name, v in done[ck].items():
                data[name][i] = v

    qcf = _by_key(qc, "molecule_id", mids)
    qaf = _by_key(qa, "molecule_id", mids)
    csf = _by_key(cs, "cand_key", pairs["cand_key"].to_numpy())
    for name, arr in _evidence_features(qcf, csf, n, p).items():
        data[name] = np.asarray(arr, dtype=np.float64)
    for name, arr in _cross_features(qcf, csf, n).items():
        data[name] = np.asarray(arr, dtype=np.float64)
    for name, arr in _adduct_features(qaf, csf, k_pos, k_all, n, p).items():
        data[name] = np.asarray(arr, dtype=np.float64)

    out = pd.DataFrame({k: data[k] for k in ALL_NAMES}, index=index)
    out = out.replace([np.inf, -np.inf], np.nan).astype("float32")
    return out[names]
