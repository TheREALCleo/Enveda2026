"""F3-cf: which of the query's peaks can a candidate's bonds produce.

    from features.f3_cf.compute import compute, FEATURE_NAMES
    table = compute(spectra, pairs)          # spectra: test schema; pairs: molecule_id, cand_key, smiles
    table = compute(spectra, pairs, electron_offset=1.0)     # as build_all calls it; see compute()

Returns float32 indexed by (molecule_id, cand_key), one row per row of `pairs`,
with exactly FEATURE_NAMES. Terms and definitions: specs.py docstring.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

from features.common import chem
from features.common.chem import DEFAULT_TOL, MassTol
from features.common.spectrum import ce_values, clean_peaks
from features.f3_cf import fragmenter as fr
from features.common.spec import NOT_RANKER
from features.f3_cf.specs import SPECS

RDLogger.DisableLog("rdApp.*")

ALL_NAMES = [s.name for s in SPECS]                                           # every implemented column
FEATURE_NAMES = [s.name for s in SPECS if s.status != "dropped"]              # every returned column
RANKER_FEATURES = [s.name for s in SPECS if s.status not in NOT_RANKER]       # proposed ranker inputs
OPP_NAMES = ("cf_opp_n_frag_d1", "cf_opp_n_frag_d2")

PRESET = "f01"
PRECURSOR_MARGIN = 0.5          # Da below precursor m/z; peaks at or above are not considered
# Matching constants. Sample record (auc_isomer; python -m features.f3_cf.diagnose_cf --variants):
# H_MAX 1 instead of 2 moved cf_exp_int_d1 from 0.865 to 0.859 and cf_sc_metfrag from 0.873 to 0.880 (no clear
# winner; 2 kept, as natural-product queries preferred it: 0.792 against 0.759). Capping MAX_NB at 2 lifted
# cf_exp_int_d2 from 0.814 to 0.850 but lowered cf_dep_nbonds_mean and cf_ce_depth_concord, so the cap is not
# applied here; the two-bond view is its own set of columns (b2) and the cost-weighted scores keep all four bonds.
# Tolerance (MassTol): 5 ppm / 2 mDa and 20 ppm / 5 mDa changed no column by more than 0.03.
H_MAX = 2                       # largest |hydrogen shift|
MAX_NB = 4                      # most bonds a fragment may have cut (4 = two ring openings)
MISSING_COST = 10.0             # MAGMa missing-fragment penalty
# Positive-mode fragment m/z of the training sources sit about one electron mass high: +0.45 mDa is the
# median residual of true-formula assignments on the sample (F4's Params.frag_offset_mda_pos; F2 measured
# +0.44 to +0.47), 0.0 in negative mode. Origin, read 2026-10-10: the published Enveda-180 processing code builds
# its positive-mode calibrants with the mass of a neutral sodium atom (ms_prepper/calibration.py, SODIUM_MAYBE_MZ =
# 22.989769; Na+ is 22.989221) and applies one calibrator to MS1 signals, MS2 fragments and precursor values
# (ms_prepper/pipeline.py), so precursor and fragment m/z carry the error together (participant analysis in Kaggle
# thread 743395, where a host answered that some test spectra were processed with that version). Kaggle staff then
# announced that the rerun test data were updated to fix an electron-mass error in some peak masses (thread 746954).
# compute(electron_offset=k) takes k times this value out of the REPORTED error of positive-mode matches.
FRAG_OFFSET_MDA_POS = 0.45
_H = chem.MONO["H"]
_H2O = chem.formula_mass("H2O")
_P = chem.PROTON
_NA = chem.MONO["Na"] - chem.ELECTRON
_K = chem.MONO["K"] - chem.ELECTRON


# --------------------------------------------------------------------------
# query side: spectra of one molecule
# --------------------------------------------------------------------------
@dataclass
class Spec:
    mz: np.ndarray
    inten: np.ndarray
    win: np.ndarray
    precursor: float
    cls: str                    # 'pos' (proton carrier), 'metal', 'neg'
    carriers: tuple             # ((carrier mass, metal retained?), ...)
    free_w: int                 # waters already lost in source
    adduct: str
    ce: float                   # single collision energy, NaN when merged or unknown
    err_shift: np.ndarray = None    # per peak: ppm to take out of a reported match error (0 unless corrected)


def ion_setup(adduct, mode):
    """(class, carriers, free water losses) for an adduct, or None when the polarity cannot be told."""
    try:
        a = chem.parse_adduct(str(adduct))
        delta = dict(a.delta)
        positive = a.charge > 0
        free_w = max(0, -delta.get("O", 0))
    except Exception:
        m = str(mode).strip().lower() if mode is not None else ""
        if m.startswith("pos"):
            positive, delta, free_w = True, {}, 0
        elif m.startswith("neg"):
            positive, delta, free_w = False, {}, 0
        else:
            return None
    if not positive:
        return "neg", ((-_P, False),), min(free_w, 2)
    if delta.get("Na", 0) > 0:
        return "metal", ((_NA, True), (_P, False)), min(free_w, 2)
    if delta.get("K", 0) > 0:
        return "metal", ((_K, True), (_P, False)), min(free_w, 2)
    return "pos", ((_P, False),), min(free_w, 2)


def prepare(sub: pd.DataFrame, tol: MassTol, frag_offset_da: float = 0.0) -> list[Spec]:
    """Used spectra of one molecule (rows of the test schema).

    frag_offset_da: systematic (observed - theoretical) fragment m/z in positive mode, in Da. It only
    sets Spec.err_shift, the amount taken out of the reported error; matching windows do not move.
    """
    rows = []
    for r in sub.itertuples(index=False):
        setup = ion_setup(getattr(r, "adduct", None), getattr(r, "ionization_mode", None))
        if setup is None:
            continue
        try:
            prec = float(r.precursor_mz)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(prec):
            continue
        try:
            mz, it = clean_peaks(r.ms2_mzs if r.ms2_mzs is not None else [],
                                 r.ms2_normalized_intensities if r.ms2_normalized_intensities is not None else [],
                                 prec, PRESET)
        except Exception:
            continue
        keep = mz < prec - PRECURSOR_MARGIN
        mz, it = mz[keep], it[keep]
        if mz.size == 0:
            continue
        ce = ce_values(getattr(r, "collision_energy_ev", None))
        rows.append((mz, it, prec, setup, str(getattr(r, "adduct", "")), ce))
    singles: dict[str, set] = {}
    for _, _, _, _, adduct, ce in rows:
        if len(ce) == 1:
            singles.setdefault(adduct, set()).add(float(ce[0]))
    out = []
    for mz, it, prec, (cls, carriers, free_w), adduct, ce in rows:
        if len(ce) > 1 and set(map(float, ce)) <= singles.get(adduct, set()):
            continue                                   # merged spectrum fully covered by its singles (F1)
        win = np.maximum(tol.fragment_abs, mz * tol.fragment_ppm * 1e-6)
        shift = (frag_offset_da / mz * 1e6) if (cls != "neg" and frag_offset_da) else np.zeros(len(mz))
        out.append(Spec(mz, it, win, prec, cls, carriers, free_w, adduct, float(ce[0]) if len(ce) == 1 else np.nan,
                        shift))
    return out


# --------------------------------------------------------------------------
# matching one candidate's fragments to one spectrum
# --------------------------------------------------------------------------
@dataclass
class Match:
    d1: np.ndarray              # per peak: explained by a depth-1 fragment
    b2: np.ndarray              # ... by a fragment with at most two bonds cut
    d2: np.ndarray              # ... by any fragment of depth <= 2 (up to four bonds)
    d2w: np.ndarray             # ... or by a depth-2 fragment that also lost one H2O
    ee: np.ndarray              # ... by an even-electron ion with at most two bonds cut
    metal: np.ndarray           # ... by a metal-retaining ion with at most two bonds cut
    min_nb: np.ndarray
    min_cost: np.ndarray
    min_cost1: np.ndarray       # lowest bond cost among depth-1 explanations
    best_h: np.ndarray
    best_rad: np.ndarray
    best_err: np.ndarray
    pieces: np.ndarray          # piece index of every depth-1 match
    piece_peak: np.ndarray      # peak index of those matches
    d2_peak: np.ndarray         # peak index of every depth-2 match
    d2_par_a: np.ndarray
    d2_par_b: np.ndarray


def explain(frag: fr.Fragments, sp: Spec) -> Match:
    K = len(sp.mz)
    hs = np.arange(-H_MAX, H_MAX + 1, dtype=np.float64)
    wopts = [(w, False) for w in range(sp.free_w + 1)] + [(sp.free_w + 1, True)]
    t_parts, meta = [], []
    for carrier, metal in sp.carriers:
        for w, ext in wopts:
            # base (fragment) mass needed for each peak and hydrogen shift
            t_parts.append((sp.mz[None, :] - carrier + w * _H2O - hs[:, None] * _H).ravel())
            meta.append((metal, w, ext))
    t = np.concatenate(t_parts)
    block = len(hs) * K
    qp = np.tile(np.arange(K), len(hs) * len(meta))
    qh = np.tile(np.repeat(hs, K), len(meta))
    win = sp.win[qp]
    lo = np.searchsorted(frag.mass, t - win, side="left")
    hi = np.searchsorted(frag.mass, t + win, side="right")
    cnt = hi - lo
    sel = np.nonzero(cnt > 0)[0]
    empty_i, empty_f, empty_b = np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros(K, dtype=bool)
    nanK = np.full(K, np.nan)
    if sel.size == 0:
        return Match(empty_b, empty_b.copy(), empty_b.copy(), empty_b.copy(), empty_b.copy(), empty_b.copy(),
                     nanK, nanK.copy(), nanK.copy(), nanK.copy(), empty_b.copy(), nanK.copy(),
                     empty_i, empty_i, empty_i, empty_i, empty_i)
    c = cnt[sel]
    q = np.repeat(sel, c)
    f = lo[q] + (np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c))
    blk = q // block
    m_metal = np.array([m[0] for m in meta], dtype=bool)[blk]
    m_w = np.array([m[1] for m in meta], dtype=np.int64)[blk]
    m_ext = np.array([m[2] for m in meta], dtype=bool)[blk]
    h = qh[q]
    nb = frag.nb[f].astype(np.int64)
    ok = np.abs(h) <= np.minimum(nb, H_MAX)
    ok &= nb <= MAX_NB
    ok &= frag.n_oh[f] >= m_w
    ok &= ~m_ext | (frag.depth[f] == 2)
    if sp.cls == "neg":
        ok &= frag.n_het[f] >= 1
    else:
        ok &= ~m_metal | (frag.n_het[f] >= 1)
    q, f, h, nb, m_metal, m_ext = q[ok], f[ok], h[ok], nb[ok], m_metal[ok], m_ext[ok]
    p = qp[q]
    depth = frag.depth[f]
    cost = frag.cost[f].astype(np.float64)
    err = (t[q] - frag.mass[f]) / sp.mz[p] * 1e6
    core = ~m_ext

    def flag(mask):
        out = np.zeros(K, dtype=bool)
        out[p[mask]] = True
        return out

    one = core & (depth == 1)
    two = core & (depth == 2)
    few = core & (nb <= 2)
    d1 = flag(one)
    b2 = flag(few)
    d2 = flag(core)
    d2w = flag(np.ones(len(p), dtype=bool))
    ee = flag(few & ((h.astype(np.int64) - nb) % 2 == 0))
    metal = flag(few & m_metal)
    min_nb = np.full(K, np.inf)
    min_cost = np.full(K, np.inf)
    min_cost1 = np.full(K, np.inf)
    np.minimum.at(min_nb, p[core], nb[core])
    np.minimum.at(min_cost, p[core], cost[core])
    np.minimum.at(min_cost1, p[one], cost[one])
    min_nb[~d2] = np.nan
    min_cost[~d2] = np.nan
    min_cost1[~d1] = np.nan
    best_h, best_err, best_rad = nanK.copy(), nanK.copy(), np.zeros(K, dtype=bool)
    ci = np.nonzero(core)[0]
    if ci.size:
        order = ci[np.lexsort((np.abs(err[ci]), np.abs(h[ci]), cost[ci], p[ci]))]
        first = order[np.unique(p[order], return_index=True)[1]]
        best_h[p[first]] = np.abs(h[first])
        # the explanation is chosen on the raw error (so no other column depends on the correction);
        # the known systematic offset is taken out of the value that is reported
        best_err[p[first]] = err[first] - (sp.err_shift[p[first]] if sp.err_shift is not None else 0.0)
        best_rad[p[first]] = (h[first].astype(np.int64) - nb[first]) % 2 != 0
    return Match(d1, b2, d2, d2w, ee, metal, min_nb, min_cost, min_cost1, best_h, best_rad, best_err,
                 frag.piece[f[one]].astype(np.int64), p[one],
                 p[two], frag.par_a[f[two]].astype(np.int64), frag.par_b[f[two]].astype(np.int64))


# --------------------------------------------------------------------------
# features for one (molecule, candidate)
# --------------------------------------------------------------------------
def _mean(values):
    v = [x for x in values if x is not None and math.isfinite(x)]
    return float(np.mean(v)) if v else np.nan


def _credit(d1: bool, d2: bool) -> float:
    return 1.0 if d1 else (0.5 if d2 else 0.0)


def pair_features(frag: fr.Fragments, specs: list[Spec], matches: list[Match]) -> dict:
    out = {n: np.nan for n in ALL_NAMES}
    d1_masses = frag.mass[frag.depth == 1]
    out["cf_opp_n_frag_d1"] = math.log1p(len(np.unique(np.round(d1_masses, 3))))
    out["cf_opp_n_frag_d2"] = math.log1p(frag.n_depth2)
    if not specs:
        return out
    per = {k: [] for k in ("e1", "eb", "e2", "c1", "cb", "ee", "up", "e2w", "nb", "share", "cost", "magma", "metfrag",
                           "metfrag1", "pars", "base", "top3", "unexpl", "unexplb", "habs", "rad", "both", "sup")}
    err_i, err_v = [], []
    obs_pol = {"+": np.zeros(frag.n_pieces, dtype=bool), "-": np.zeros(frag.n_pieces, dtype=bool)}
    for sp, m in zip(specs, matches):
        if m.pieces.size:
            obs_pol["-" if sp.cls == "neg" else "+"][m.pieces] = True
    ev_cls: dict[str, set] = {}
    ev_all: set = set()
    cls_e2: dict[str, list] = {}
    metal_share = []
    for sp, m in zip(specs, matches):
        I, K = sp.inten, len(sp.inten)
        W = I.sum()
        has = m.d2.any()
        e1, e2 = I[m.d1].sum() / W, I[m.d2].sum() / W
        eb = I[m.b2].sum() / W
        per["e1"].append(e1)
        per["eb"].append(eb)
        per["e2"].append(e2)
        per["c1"].append(m.d1.mean())
        per["cb"].append(m.b2.mean())
        per["ee"].append(I[m.ee].sum() / W)
        per["e2w"].append(I[m.d2w].sum() / W)
        up = sp.mz > 0.5 * sp.precursor
        per["up"].append(I[up & m.d1].sum() / I[up].sum() if up.any() else np.nan)
        w2 = I[m.d2].sum()
        per["nb"].append((I[m.d2] * m.min_nb[m.d2]).sum() / w2 if has else np.nan)
        per["cost"].append((I[m.d2] * m.min_cost[m.d2]).sum() / w2 if has else np.nan)
        per["share"].append((e2 - e1) / e2 if has else np.nan)
        cst = np.where(m.d2, np.minimum(np.nan_to_num(m.min_cost, nan=MISSING_COST), MISSING_COST), MISSING_COST)
        per["magma"].append((I * cst).sum() / W)
        wt = (sp.mz / sp.precursor) ** 1.84 * I ** 0.59
        per["metfrag"].append((wt[m.d2] / m.min_cost[m.d2] ** 0.47).sum() / wt.sum())
        per["metfrag1"].append((wt[m.d1] / m.min_cost1[m.d1] ** 0.47).sum() / wt.sum())
        per["pars"].append((I[m.d2] * 2.0 ** (1.0 - m.min_nb[m.d2])).sum() / W)
        top = np.argsort(-I, kind="stable")[:3]
        per["base"].append(_credit(m.d1[top[0]], m.d2[top[0]]))
        per["top3"].append(float(np.mean([_credit(m.d1[i], m.d2[i]) for i in top])))
        per["unexpl"].append(float(I[~m.d2].max()) if (~m.d2).any() else 0.0)
        per["unexplb"].append(float(I[~m.b2].max()) if (~m.b2).any() else 0.0)
        per["habs"].append((I[m.d2] * m.best_h[m.d2]).sum() / w2 if has else np.nan)
        per["rad"].append(I[m.d2 & m.best_rad].sum() / w2 if has else np.nan)
        if has:
            err_i.append(I[m.d2])
            err_v.append(m.best_err[m.d2])
        # complementary pieces of one event in this spectrum
        both = 0.0
        if m.pieces.size:
            best_piece = np.zeros(frag.n_pieces)
            np.maximum.at(best_piece, m.pieces, I[m.piece_peak])
            pair_min = np.minimum(best_piece[0::2], best_piece[1::2])
            both = float(pair_min.max()) if pair_min.size else 0.0
            events = set(np.unique(m.pieces // 2).tolist())
            ev_all |= events
            ev_cls.setdefault(sp.cls, set()).update(events)
        else:
            ev_cls.setdefault(sp.cls, set())
        per["both"].append(both)
        # depth-2-only intensity whose parent fragment is observed somewhere in the same polarity
        only2 = m.d2 & ~m.d1
        if only2.any():
            obs = obs_pol["-" if sp.cls == "neg" else "+"]
            sup = np.zeros(K, dtype=bool)
            if m.d2_peak.size:
                good = obs[m.d2_par_a] | obs[m.d2_par_b]
                sup[m.d2_peak[good]] = True
            per["sup"].append(I[only2 & sup].sum() / I[only2].sum())
        cls_e2.setdefault(sp.cls, []).append(eb)
        if sp.cls == "metal":
            metal_share.append(I[m.metal].sum() / W)

    out.update(cf_exp_int_d1=_mean(per["e1"]), cf_exp_int_b2=_mean(per["eb"]), cf_exp_int_d2=_mean(per["e2"]),
               cf_exp_cnt_d1=_mean(per["c1"]), cf_exp_cnt_b2=_mean(per["cb"]), cf_exp_int_ee=_mean(per["ee"]),
               cf_exp_int_upper=_mean(per["up"]), cf_exp_int_d2w=_mean(per["e2w"]),
               cf_sc_metfrag_d1=_mean(per["metfrag1"]), cf_top_unexpl_b2=_mean(per["unexplb"]),
               cf_dep_nbonds_mean=_mean(per["nb"]),
               cf_dep_d2_share=_mean(per["share"]), cf_dep_cost_mean=_mean(per["cost"]),
               cf_sc_magma=_mean(per["magma"]), cf_sc_metfrag=_mean(per["metfrag"]),
               cf_sc_parsimony=_mean(per["pars"]), cf_top_base=_mean(per["base"]), cf_top_3=_mean(per["top3"]),
               cf_top_unexpl_max=_mean(per["unexpl"]), cf_h_abs_mean=_mean(per["habs"]),
               cf_h_radical_share=_mean(per["rad"]), cf_cut_both_sides=_mean(per["both"]),
               cf_cut_d2_supported=_mean(per["sup"]))
    if err_v:
        ev, ei = np.concatenate(err_v), np.concatenate(err_i)
        out["cf_err_ppm_abs"] = float((ei * np.abs(ev)).sum() / ei.sum())
        if len(ev) >= 3:
            out["cf_err_ppm_sd"] = float(np.std(ev))
    out["cf_cut_n_used"] = float(len(ev_all))
    cheap = np.nonzero(frag.event_cheap)[0]
    if cheap.size:
        out["cf_cut_cheap_recall"] = float(np.mean([e in ev_all for e in cheap.tolist()]))
    # energy coherence: single-energy spectra only
    singles = [(sp.ce, sp.adduct, i) for i, sp in enumerate(specs) if math.isfinite(sp.ce)]
    if singles:
        ces = sorted({c for c, _, _ in singles})
        low = [i for c, _, i in singles if c == ces[0]]
        out["cf_ce_low_d1"] = _mean([per["e1"][i] for i in low])
        if len(ces) >= 2:
            high = [i for c, _, i in singles if c == ces[-1]]
            gain = lambda idx: _mean([per["e2"][i] - per["e1"][i] for i in idx])
            out["cf_ce_high_d2_gain"] = gain(high) - gain(low)
        signs = []
        for a in range(len(singles)):
            for b in range(a + 1, len(singles)):
                (ca, aa, ia), (cb, ab, ib) = singles[a], singles[b]
                if aa != ab or ca == cb:
                    continue
                da, db = per["nb"][ia], per["nb"][ib]
                if math.isfinite(da) and math.isfinite(db):
                    signs.append(float(np.sign((db - da) * (cb - ca))))
        if signs:
            out["cf_ce_depth_concord"] = float(np.mean(signs))
    # adduct coherence
    if "pos" in cls_e2:
        out["cf_add_pos_b2"] = float(np.mean(cls_e2["pos"]))
    if "neg" in cls_e2:
        out["cf_add_neg_b2"] = float(np.mean(cls_e2["neg"]))
    if metal_share:
        out["cf_add_metal_b2"] = float(np.mean(metal_share))
    if len(cls_e2) >= 2:
        out["cf_add_min_class"] = float(min(np.mean(v) for v in cls_e2.values()))
    sets = [s for s in ev_cls.values() if s]
    if len(sets) >= 2:
        jac = [len(sets[a] & sets[b]) / len(sets[a] | sets[b]) for a in range(len(sets)) for b in range(a + 1, len(sets))]
        out["cf_add_cut_jaccard"] = float(np.mean(jac))
    return out


# --------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------
def _parse(smiles):
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumAtoms() == 0:
            return None
        Chem.RemoveStereochemistry(mol)
        return mol
    except Exception:
        return None


def fragments_for(smiles):
    mol = _parse(smiles)
    if mol is None:
        return None
    try:
        return fr.fragment(mol)
    except Exception:
        return None


def compute(spectra: pd.DataFrame, pairs: pd.DataFrame, tol: MassTol = DEFAULT_TOL, names=None,
            electron_offset: float | None = None, frag_offset_mda_pos: float = FRAG_OFFSET_MDA_POS) -> pd.DataFrame:
    """Float32 frame indexed by (molecule_id, cand_key) with the columns `names` (default FEATURE_NAMES).

    electron_offset: None (default) reports raw mass errors, exactly as the first pass did. A number k
    says how much of the positive-mode electron-mass error the data carry (1.0: the training sources;
    0.0: corrected data) and takes k * frag_offset_mda_pos mDa out of the error of every positive-mode
    match before cf_err_ppm_abs and cf_err_ppm_sd are formed. k = 0.0 equals None. Nothing else
    changes: matching windows and the choice of explanation use the raw m/z.

    The pipeline default is the corrected state: features.tools.build_features.build_all always passes
    the k it measured on the spectra at hand (label-free), the same k it gives F4. Training rows
    (k = 1) and corrected test rows (k = 0) are then on one scale, centred on zero. Call compute
    directly with electron_offset=None only to reproduce first-pass numbers.
    """
    names = list(FEATURE_NAMES if names is None else names)
    frag_offset_da = 0.0 if electron_offset is None else float(electron_offset) * frag_offset_mda_pos * 1e-3
    by_mol = {mid: sub for mid, sub in spectra.groupby("molecule_id", sort=False)} if len(spectra) else {}
    rows = [None] * len(pairs)
    mids = pairs["molecule_id"].to_numpy()
    smiles = pairs["smiles"].tolist()
    order: dict = {}
    for i, mid in enumerate(mids):
        order.setdefault(mid, []).append(i)
    blank = {n: np.nan for n in ALL_NAMES}
    for mid, idxs in order.items():
        specs = prepare(by_mol[mid], tol, frag_offset_da) if mid in by_mol else []
        done = []                                   # (row index, per-spectrum d2 flags)
        cache: dict = {}
        for i in idxs:
            smi = smiles[i]
            if smi not in cache:
                frag = fragments_for(smi)
                if frag is None:
                    cache[smi] = (dict(blank), None)
                else:
                    matches = [explain(frag, sp) for sp in specs]
                    cache[smi] = (pair_features(frag, specs, matches), [(m.b2, m.d1) for m in matches])
            feats, flags = cache[smi]
            rows[i] = dict(feats)
            if flags is not None:
                done.append((i, flags))
        # rarity-weighted explained intensity, relative to this molecule's candidate pool
        if specs and len(done) >= 2:
            n_cand = len(done)
            for view, name in ((0, "cf_exp_idf"), (1, "cf_exp_idf_d1")):
                weights = []
                for s in range(len(specs)):
                    n_p = np.sum([flags[s][view] for _, flags in done], axis=0)
                    weights.append(np.log((n_cand + 1.0) / (n_p + 1.0)))
                for i, flags in done:
                    vals = []
                    for s, sp in enumerate(specs):
                        den = (sp.inten * weights[s]).sum()
                        if den > 0:
                            vals.append((sp.inten * weights[s])[flags[s][view]].sum() / den)
                    rows[i][name] = float(np.mean(vals)) if vals else np.nan
    index = pd.MultiIndex.from_arrays([mids, pairs["cand_key"].to_numpy()], names=["molecule_id", "cand_key"])
    table = pd.DataFrame(rows, columns=ALL_NAMES, index=index)
    return table[names].astype("float32")
