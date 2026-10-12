"""Peak preparation and spectrum-similarity kernels for library matching (numpy only).

Nothing here is copied from a package. The definitions follow
  - spectral entropy similarity and its intensity weighting: Li et al., Nat Methods 2021
    (reference implementation ms_entropy, Apache-2.0);
  - modified (precursor-shift-aware) cosine on square-root intensities: Watrous et al., PNAS 2012 / GNPS
    (the square root is theirs; matchms's default is intensity_power 1);
  - greedy assignment of direct and shifted partners by descending product: as matchms (Apache-2.0)
    does it (CosineGreedy page read 2026-10-09; Watrous 2012 maximises the cosine instead).
Sources re-read at their origin on 2026-10-09 and 2026-10-10; see the source fields in specs.py.

One query spectrum is scored against many reference spectra in one vectorised
call. That works because every prepared spectrum has its peaks more than
2 * match_da apart (closer peaks are merged), so a peak can have at most one
partner within match_da and no assignment problem is left.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from features.common.spectrum import clean_peaks

PRESET = "f001"             # shared preset read first: 0.1 % of the base peak, precursor + 2 Da ceiling
FRAG_FLOOR = 0.01           # then 1 % of the largest remaining fragment peak
PRECURSOR_GUARD_DA = 1.6    # peaks at or above precursor - 1.6 Da are not fragments: the precursor matches for
                            # every candidate of the right mass and says nothing about isomers. The value is the
                            # ms_entropy / Flash entropy search setting (Li & Fiehn 2023, who took it from NIST MS
                            # Search 3.0's settings); Li 2021, cited here in the first pass, gives no cutoff
MAX_PEAKS = 100             # most intense fragment peaks kept
TOP_K = 5                   # "strongest peaks only" variant

# Peak-to-peak tolerance between two MEASURED spectra. Measured on the sample 2026-10-09, same-adduct pairs
# of a timsTOF query and a reference of its true structure, peaks >= 5 %: the nearest reference peak within
# 0.1 Da lay within 2 / 5 / 10 / 20 mDa in 84.7 / 91.6 / 93.5 / 95.4 % of 62,379 cases against Orbitrap
# references and in 62.0 / 83.6 / 90.3 / 94.2 % of 37,782 cases against other QTOF references. A control with
# the query shifted by 7.3137 Da found 94 chance matches within 10 mDa, so 10 mDa costs nothing.
# MassTol.fragment_window (3 mDa at m/z 200) is a measured-against-theory tolerance and would miss a quarter
# of the true QTOF matches. timsTOF queries sit 0.55 mDa above Orbitrap references in the median.
MATCH_DA = 0.01

_EMPTY = np.zeros(0)


def merge_close(mz: np.ndarray, it: np.ndarray, gap: float):
    """Single-linkage merge of sorted peaks closer than `gap`: summed intensity, weighted m/z."""
    if mz.size < 2:
        return mz, it
    brk = np.flatnonzero(np.diff(mz) > gap) + 1
    if brk.size == mz.size - 1:
        return mz, it
    starts = np.concatenate(([0], brk))
    s = np.add.reduceat(it, starts)
    return np.add.reduceat(mz * it, starts) / s, s


def prep_peaks(mzs, ints, precursor_mz, match_da: float = MATCH_DA, max_peaks: int = MAX_PEAKS):
    """Fragment peaks of one spectrum: (m/z ascending, intensity with largest fragment = 1).

    clean_peaks(preset f001) -> drop peaks >= precursor - 1.6 Da -> merge peaks
    within 2 * match_da -> renormalise to the largest fragment -> drop peaks
    under 1 % of it -> keep the max_peaks most intense. Empty arrays when
    nothing is left or the input is unusable.
    """
    if mzs is None or ints is None:
        return _EMPTY, _EMPTY
    try:
        pmz = float(precursor_mz) if precursor_mz is not None else np.nan
        mz, it = clean_peaks(mzs, ints, pmz, PRESET)
    except (ValueError, TypeError):
        return _EMPTY, _EMPTY
    if mz.size and np.isfinite(pmz):
        keep = mz < pmz - PRECURSOR_GUARD_DA
        mz, it = mz[keep], it[keep]
    if mz.size == 0:
        return _EMPTY, _EMPTY
    mz, it = merge_close(mz, it, 2.0 * match_da + 1e-6)
    it = it / it.max()
    keep = it >= FRAG_FLOOR
    mz, it = mz[keep], it[keep]
    if mz.size > max_peaks:
        top = np.sort(np.argpartition(it, -max_peaks)[-max_peaks:])
        mz, it = mz[top], it[top]
    return mz, it


def spectral_entropy(it: np.ndarray) -> float:
    """Shannon entropy (natural log) of the intensities normalised to sum 1."""
    if it.size == 0:
        return 0.0
    p = it / it.sum()
    return float(-(p * np.log(p)).sum())


def entropy_weight(it: np.ndarray) -> np.ndarray:
    """Li 2021 weighting: intensity ** (0.25 + 0.25 * S) when spectral entropy S < 3."""
    if it.size == 0:
        return it
    s = spectral_entropy(it)
    return it ** (0.25 + 0.25 * s) if s < 3.0 else it.copy()


def intensity_rank(it: np.ndarray) -> np.ndarray:
    """0 for the most intense peak, 1 for the next, ..."""
    rank = np.empty(it.size, dtype=np.int16)
    rank[np.argsort(-it, kind="stable")] = np.arange(it.size, dtype=np.int16)
    return rank


def consensus(mz_list, it_list, match_da: float = MATCH_DA, max_peaks: int = MAX_PEAKS):
    """Merge prepared spectra into one: mean intensity per merged peak, then the usual floor and cap."""
    mz_list = [m for m in mz_list if m.size]
    if not mz_list:
        return _EMPTY, _EMPTY
    it_list = [i for i in it_list if i.size]
    mz, it = np.concatenate(mz_list), np.concatenate(it_list).astype(np.float64)
    order = np.argsort(mz, kind="stable")
    mz, it = merge_close(mz[order], it[order], 2.0 * match_da + 1e-6)
    it = it / it.max()
    keep = it >= FRAG_FLOOR
    mz, it = mz[keep], it[keep]
    if mz.size > max_peaks:
        top = np.sort(np.argpartition(it, -max_peaks)[-max_peaks:])
        mz, it = mz[top], it[top]
    return mz, it


@dataclass
class Block:
    """Peaks of n prepared spectra laid flat; `owner` says which spectrum a peak belongs to."""
    n: int
    owner: np.ndarray     # int64 [P], ascending
    mz: np.ndarray        # float64 [P], ascending inside each spectrum
    it: np.ndarray        # float64 [P]
    w: np.ndarray         # float64 [P], entropy-weighted intensity
    rank: np.ndarray      # int16 [P], intensity rank inside the spectrum
    pmz: np.ndarray       # float64 [n], precursor m/z (nan = unknown)

    @staticmethod
    def from_spectra(spectra, pmz):
        """spectra: list of (mz, it) prepared arrays."""
        n = len(spectra)
        if n == 0 or sum(m.size for m, _ in spectra) == 0:
            z = np.zeros(0)
            return Block(n, np.zeros(0, np.int64), z, z, z, np.zeros(0, np.int16),
                         np.asarray(pmz, dtype=np.float64).reshape(n))
        owner = np.concatenate([np.full(m.size, i, np.int64) for i, (m, _) in enumerate(spectra)])
        return Block(n, owner, np.concatenate([m for m, _ in spectra]),
                     np.concatenate([i for _, i in spectra]).astype(np.float64),
                     np.concatenate([entropy_weight(i) for _, i in spectra]).astype(np.float64),
                     np.concatenate([intensity_rank(i) for _, i in spectra]),
                     np.asarray(pmz, dtype=np.float64).reshape(n))


def _xlog2x(x):
    out = np.zeros_like(x)
    pos = x > 0
    out[pos] = x[pos] * np.log2(x[pos])
    return out


def _nearest(q_mz, x):
    """Index of the query peak nearest to each x, and the absolute distance."""
    idx = np.searchsorted(q_mz, x)
    lo = np.clip(idx - 1, 0, q_mz.size - 1)
    hi = np.clip(idx, 0, q_mz.size - 1)
    dlo, dhi = np.abs(q_mz[lo] - x), np.abs(q_mz[hi] - x)
    use_lo = dlo <= dhi
    return np.where(use_lo, lo, hi), np.where(use_lo, dlo, dhi)


SCORE_KEYS = ("ent", "entw", "cos", "wcos", "nmatch", "qshare", "rshare", "nq", "nr")
HYBRID_KEYS = ("cos", "hcos", "hentw", "hnmatch", "shift_share")


def score_block(q_mz, q_it, q_pmz, blk: Block, match_da: float = MATCH_DA, top: int = 0,
                q_w=None, restrict: bool = True, range_cut: bool = False):
    """One prepared query spectrum against every spectrum of a block. Arrays of length blk.n.

    ent     unweighted entropy similarity, 1 - JSD(query, reference) / ln 2
    entw    the same on entropy-weighted intensities (Li 2021)
    cos     cosine on square-root intensities
    wcos    cosine with peak weight m/z * sqrt(intensity)
    nmatch  matched peak pairs
    qshare  share of the query's intensity that found a partner
    rshare  share of the reference's intensity that found a partner
    nq, nr  fragment peaks that took part on each side

    With restrict=True both spectra are cut at min(query precursor, reference
    precursor) - 1.6 Da, so a comparison across adducts does not count the
    lighter ion's precursor region as unmatched fragments. top > 0 keeps the
    `top` most intense peaks of each side (ranks taken on the whole spectrum).
    range_cut=True also cuts each pair from below at max(lowest query peak,
    lowest reference peak) - match_da.
    A similarity is nan when either side has no peak left; 0 when both have
    peaks and none match.
    """
    n = blk.n
    nan = np.full(n, np.nan)
    if n == 0:
        return {k: nan.copy() for k in SCORE_KEYS}
    q_mz = np.asarray(q_mz, dtype=np.float64)
    q_it = np.asarray(q_it, dtype=np.float64)
    q_w = entropy_weight(q_it) if q_w is None else np.asarray(q_w, dtype=np.float64)
    if top and q_mz.size > top:
        keep = intensity_rank(q_it) < top
        q_mz, q_it, q_w = q_mz[keep], q_it[keep], q_w[keep]

    ref_pmz = np.where(np.isfinite(blk.pmz), blk.pmz, np.inf)
    qp = q_pmz if (q_pmz is not None and np.isfinite(q_pmz)) else np.inf
    cut = (np.minimum(qp, ref_pmz) - PRECURSOR_GUARD_DA) if restrict else np.full(n, np.inf)

    lo = np.full(n, -np.inf)
    if range_cut and q_mz.size and blk.mz.size:
        first = np.full(n, np.inf)
        fo = np.flatnonzero(np.concatenate(([True], blk.owner[1:] != blk.owner[:-1])))
        first[blk.owner[fo]] = blk.mz[fo]
        lo = np.maximum(q_mz[0], first) - match_da
    rmask = (blk.mz < cut[blk.owner]) & (blk.mz >= lo[blk.owner])
    if top:
        rmask &= blk.rank < top
    owner, rm, ri, rw = blk.owner[rmask], blk.mz[rmask], blk.it[rmask], blk.w[rmask]
    kq = np.searchsorted(q_mz, cut, side="left")            # query peaks [kq_lo, kq) usable per reference
    kq_lo = np.minimum(np.searchsorted(q_mz, lo, side="left"), kq)
    cs_it = np.concatenate(([0.0], np.cumsum(q_it)))
    cs_w = np.concatenate(([0.0], np.cumsum(q_w)))
    cs_m2 = np.concatenate(([0.0], np.cumsum(q_mz * q_mz * q_it)))
    sq_it, sq_w, sq_m2 = cs_it[kq] - cs_it[kq_lo], cs_w[kq] - cs_w[kq_lo], cs_m2[kq] - cs_m2[kq_lo]
    sr_it = np.bincount(owner, ri, n)
    sr_w = np.bincount(owner, rw, n)
    sr_m2 = np.bincount(owner, rm * rm * ri, n)
    nr = np.bincount(owner, minlength=n).astype(np.float64)
    nq = (kq - kq_lo).astype(np.float64)
    ok_pair = (nq > 0) & (nr > 0)

    res = {k: np.where(ok_pair, 0.0, np.nan) for k in SCORE_KEYS}
    res["nq"], res["nr"] = nq, nr
    if q_mz.size == 0 or rm.size == 0:
        return res
    j, dist = _nearest(q_mz, rm)
    hit = (dist <= match_da) & (j < kq[owner]) & (j >= kq_lo[owner])
    o, j = owner[hit], j[hit]
    if o.size == 0:
        return res
    a_it, b_it = q_it[j], ri[hit]
    with np.errstate(divide="ignore", invalid="ignore"):
        res["cos"] = np.where(ok_pair, np.bincount(o, np.sqrt(a_it * b_it), n) / np.sqrt(sq_it * sr_it), np.nan)
        res["wcos"] = np.where(ok_pair, np.bincount(o, q_mz[j] * rm[hit] * np.sqrt(a_it * b_it), n)
                               / np.sqrt(sq_m2 * sr_m2), np.nan)
        res["qshare"] = np.where(ok_pair, np.bincount(o, a_it, n) / sq_it, np.nan)
        res["rshare"] = np.where(ok_pair, np.bincount(o, b_it, n) / sr_it, np.nan)
        a, b = a_it / sq_it[o], b_it / sr_it[o]
        res["ent"] = np.where(ok_pair, np.bincount(o, _xlog2x(a + b) - _xlog2x(a) - _xlog2x(b), n) / 2.0, np.nan)
        a, b = q_w[j] / sq_w[o], rw[hit] / sr_w[o]
        res["entw"] = np.where(ok_pair, np.bincount(o, _xlog2x(a + b) - _xlog2x(a) - _xlog2x(b), n) / 2.0, np.nan)
    res["nmatch"] = np.where(ok_pair, np.bincount(o, minlength=n).astype(np.float64), np.nan)
    for k in ("ent", "entw", "cos", "wcos", "qshare", "rshare"):
        np.clip(res[k], 0.0, 1.0, out=res[k])
    return res


def _partner(keys_a, keys_b):
    """For each key in a, the index of the equal key in b (keys in b are unique), or -1."""
    if keys_b.size == 0 or keys_a.size == 0:
        return np.full(keys_a.size, -1, dtype=np.int64)
    order = np.argsort(keys_b, kind="stable")
    pos = np.clip(np.searchsorted(keys_b[order], keys_a), 0, keys_b.size - 1)
    return np.where(keys_b[order][pos] == keys_a, order[pos], -1)


def _rival(alive, prod, idx):
    """Product of the still-alive competing pair, or -1 when there is none."""
    out = np.full(idx.size, -1.0)
    ok = idx >= 0
    out[ok] = np.where(alive[idx[ok]], prod[idx[ok]], -1.0)
    return out


def hybrid_block(q_mz, q_it, q_pmz, blk: Block, match_da: float = MATCH_DA, q_w=None):
    """Plain and precursor-shift-aware similarity of one query against a block.

    cos          square-root cosine, direct partners only, no pair-specific cut
    hcos         modified cosine. Candidate pairs are the direct partners and, when
                 the precursors differ by more than match_da, the partners found
                 after shifting the reference peak by (query precursor - reference
                 precursor). Pairs are accepted in descending order of
                 sqrt(intensity product), each peak used once: the greedy
                 assignment matchms uses (ModifiedCosineGreedy and
                 score_best_matches, read 2026-10-10). A tie goes to the direct
                 pair here; that rule is F5's own (in matchms's code an exact tie
                 goes to the shifted pair, through a reversed stable sort).
    hentw        weighted entropy similarity over the accepted pairs
    hnmatch      accepted pairs
    shift_share  share of hcos contributed by shifted pairs
    """
    n = blk.n
    nan = np.full(n, np.nan)
    if n == 0:
        return {k: nan.copy() for k in HYBRID_KEYS}
    q_mz = np.asarray(q_mz, dtype=np.float64)
    q_it = np.asarray(q_it, dtype=np.float64)
    q_w = entropy_weight(q_it) if q_w is None else np.asarray(q_w, dtype=np.float64)
    owner, rm, ri, rw = blk.owner, blk.mz, blk.it, blk.w
    sr_it = np.bincount(owner, ri, n)
    sr_w = np.bincount(owner, rw, n)
    ok_pair = (sr_it > 0) & (q_mz.size > 0)
    res = {k: np.where(ok_pair, 0.0, np.nan) for k in HYBRID_KEYS}
    if q_mz.size == 0 or rm.size == 0:
        return res
    sq_it, sq_w = q_it.sum(), q_w.sum()
    nq = q_mz.size

    j, dist = _nearest(q_mz, rm)
    d_idx = np.flatnonzero(dist <= match_da)                 # reference peaks with a direct partner
    d_q, d_o = j[d_idx], owner[d_idx]
    d_prod = np.sqrt(q_it[d_q] * ri[d_idx])

    qp = float(q_pmz) if q_pmz is not None else np.nan
    delta = np.where(np.isfinite(blk.pmz), qp - blk.pmz, np.nan)
    can_shift = np.isfinite(delta) & (np.abs(delta) > match_da)
    s_idx = np.flatnonzero(can_shift[owner])
    if s_idx.size:
        j2, dist2 = _nearest(q_mz, rm[s_idx] + delta[owner[s_idx]])
        keep = dist2 <= match_da
        s_idx, s_q = s_idx[keep], j2[keep]
    else:
        s_q = np.zeros(0, np.int64)
    s_o = owner[s_idx]
    s_prod = np.sqrt(q_it[s_q] * ri[s_idx])

    acc_d = np.ones(d_idx.size, dtype=bool)
    acc_s = np.zeros(s_idx.size, dtype=bool)
    if s_idx.size:
        d_key, s_key = d_o * nq + d_q, s_o * nq + s_q
        d_sq, d_sr = _partner(d_key, s_key), _partner(d_idx, s_idx)
        s_dq, s_dr = _partner(s_key, d_key), _partner(s_idx, d_idx)
        alive_d = np.ones(d_idx.size, dtype=bool)
        alive_s = np.ones(s_idx.size, dtype=bool)
        acc_d[:] = False
        while alive_d.any() or alive_s.any():
            new_d = alive_d & (d_prod >= _rival(alive_s, s_prod, d_sq)) & (d_prod >= _rival(alive_s, s_prod, d_sr))
            new_s = alive_s & (s_prod > _rival(alive_d, d_prod, s_dq)) & (s_prod > _rival(alive_d, d_prod, s_dr))
            if not (new_d.any() or new_s.any()):
                break
            acc_d |= new_d
            acc_s |= new_s
            alive_d &= ~new_d
            alive_s &= ~new_s
            for idx in (d_sq[new_d], d_sr[new_d]):
                alive_s[idx[idx >= 0]] = False
            for idx in (s_dq[new_s], s_dr[new_s]):
                alive_d[idx[idx >= 0]] = False

    plain = np.bincount(d_o, d_prod, n)
    direct = np.bincount(d_o[acc_d], d_prod[acc_d], n)
    shifted = np.bincount(s_o[acc_s], s_prod[acc_s], n)
    with np.errstate(divide="ignore", invalid="ignore"):
        norm = np.sqrt(sq_it * sr_it)
        res["cos"] = np.where(ok_pair, plain / norm, np.nan)
        res["hcos"] = np.where(ok_pair, (direct + shifted) / norm, np.nan)
        res["shift_share"] = np.where(ok_pair, np.where(direct + shifted > 0, shifted / (direct + shifted), 0.0), np.nan)
        ent = np.zeros(n)
        for o, qq, rr in ((d_o[acc_d], d_q[acc_d], d_idx[acc_d]), (s_o[acc_s], s_q[acc_s], s_idx[acc_s])):
            if o.size:
                a, b = q_w[qq] / sq_w, rw[rr] / sr_w[o]
                ent = ent + np.bincount(o, _xlog2x(a + b) - _xlog2x(a) - _xlog2x(b), n)
        res["hentw"] = np.where(ok_pair, ent / 2.0, np.nan)
    res["hnmatch"] = np.where(ok_pair, np.bincount(d_o[acc_d], minlength=n) + np.bincount(s_o[acc_s], minlength=n),
                              np.nan).astype(np.float64)
    for k in ("cos", "hcos", "hentw", "shift_share"):
        np.clip(res[k], 0.0, 1.0, out=res[k])
    return res
