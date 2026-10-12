"""F5 pair features: evidence transferred from labelled training rows (prefix pl_).

    compute(spectra, pairs, library, exclude=None, tol=DEFAULT_TOL) -> float32 DataFrame
        spectra   test-schema rows (the 12 columns of test.parquet)
        pairs     molecule_id, cand_key (official metric key), smiles
        library   features.f5_pl.library.Library, a saved .npz, or training-schema rows
        exclude   {molecule_id: iterable of metric keys and/or (metric key, ingest_lib)}:
                  library rows that are invisible for that molecule

Leakage contract. `exclude` is applied as a row mask before anything is read, so
no feature can see a hidden row. On top of that, the analog (pl_ana_) and count
table (pl_te_) groups are leave-candidate-out: the candidate's own structure is
removed from the neighbours and from the counts, so only pl_ref_, pl_own_ and
pl_hit_ ever read the candidate's own reference spectra.

Definitions are in specs.py; the vocabulary at the top of that file applies here.

Merged spectra (F1's finding): a merged spectrum whose energies all exist as single-energy
spectra of the same adduct is their sum. QSpec.indep is False for it; maxima read every
spectrum, while means, shares, minima, votes, the merged query and the evidence units read
the independent ones only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

from features.common import chem
from features.common.chem import DEFAULT_TOL
from features.f5_pl import similarity as sim
from features.f5_pl import structs
from features.f5_pl.library import (BIN_DA, INST_LOW, INST_TIMS, TE_MIN_REL, Library, as_library, ce_list,
                                    ce_summary, gather_index, polarity_code, redundant_merged)
from features.f5_pl.specs import SPECS

ALL_NAMES = [s.name for s in SPECS]                                           # includes dropped rows
FEATURE_NAMES = [s.name for s in SPECS if s.status != "dropped"]             # every column compute() returns
RANKER_FEATURES = [s.name for s in SPECS if s.status not in ("interface", "dropped")]   # F5 has no interface columns

HIT_LEVEL = 0.7        # entropy similarity TIMS-Bench calls an annotation
CLOSE_DELTA = 0.05     # "within a small distance of the best"
MIN_MATCHED = 3        # TIMS-Bench minimum matched fragments
N_SHORT = 48           # structures per query spectrum rescored exactly in the open search
N_NEI = 30             # neighbours kept per molecule
N_TOP = 10             # neighbours used by the top-k summaries
N_UNITS = 40           # evidence units per polarity and table
TE_ALPHA = 5.0         # pseudo-count pulling P(k|u) to the prior
TE_MAX_STRUCTS = 200   # a unit shown by more structures is too common for pl_te_bin_tanimoto
TE_MIN_SUPPORT = 5
TE_KEY_LEVEL = 0.1     # nats
N_MACCS = structs.MACCS_BITS - 1


# ----------------------------------------------------------------------------- small helpers
def _num(x) -> float:
    try:
        return float(x) if x is not None else np.nan
    except (TypeError, ValueError):
        return np.nan


def _nmax(a, axis=0):
    fin = np.isfinite(a)
    return np.where(fin.any(axis=axis), np.where(fin, a, -np.inf).max(axis=axis, initial=-np.inf), np.nan)


def _nmin(a, axis=0):
    fin = np.isfinite(a)
    return np.where(fin.any(axis=axis), np.where(fin, a, np.inf).min(axis=axis, initial=np.inf), np.nan)


def _nmean(a, axis=0, weights=None):
    fin = np.isfinite(a)
    w = fin.astype(np.float64) if weights is None else fin * weights
    den = w.sum(axis=axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (np.where(fin, a, 0.0) * w).sum(axis=axis) / den, np.nan)


def _distinct(group, code, n) -> np.ndarray:
    """Number of distinct codes per group."""
    if group.size == 0:
        return np.zeros(n)
    code = np.asarray(code, dtype=np.int64)
    span = int(code.max() - code.min()) + 1
    pairs = np.unique(group.astype(np.int64) * span + (code - code.min()))
    return np.bincount(pairs // span, minlength=n).astype(np.float64)


class _Groups:
    """Reductions over columns that are sorted by a group id."""

    def __init__(self, gid: np.ndarray):
        change = np.concatenate(([True], gid[1:] != gid[:-1])) if gid.size else np.zeros(0, bool)
        self.starts = np.flatnonzero(change)
        self.present = gid[self.starts]
        self.inv = np.cumsum(change) - 1 if gid.size else np.zeros(0, np.int64)

    def gmax(self, a):
        """Max per group along the last axis; nan where the group has no finite value."""
        r = np.maximum.reduceat(np.where(np.isfinite(a), a, -np.inf), self.starts, axis=-1)
        return np.where(np.isfinite(r), r, np.nan)

    def gmin(self, a):
        r = np.minimum.reduceat(np.where(np.isfinite(a), a, np.inf), self.starts, axis=-1)
        return np.where(np.isfinite(r), r, np.nan)

    def at_best(self, key, value):
        """value at the column(s) attaining the group max of key (ties: largest value)."""
        best = self.gmax(key)
        with np.errstate(invalid="ignore"):
            hit = key == best[..., self.inv]
        return self.gmax(np.where(hit, value, np.nan))


@dataclass
class QSpec:
    mz: np.ndarray
    it: np.ndarray
    w: np.ndarray
    pmz: float
    pol: int
    adduct: str
    ce: float
    indep: bool
    qual: float


def _prep_queries(sub, match_da):
    """Usable query spectra (F5 peaks, known polarity) and the neutral masses implied by all rows."""
    out, masses, groups, energies = [], [], [], []
    recs = sub.to_dict("records") if sub is not None and len(sub) else []
    for rec in recs:
        adduct = rec.get("adduct") if isinstance(rec.get("adduct"), str) else ""
        pmz = _num(rec.get("precursor_mz"))
        try:
            m = chem.neutral_mass(pmz, adduct)
            if np.isfinite(m) and m > 0:
                masses.append(m)
        except (ValueError, ZeroDivisionError):
            pass
        mz, it = sim.prep_peaks(rec.get("ms2_mzs"), rec.get("ms2_normalized_intensities"), pmz, match_da)
        ce, _ = ce_summary(rec.get("collision_energy_ev"))
        groups.append(adduct)
        energies.append(ce_list(rec.get("collision_energy_ev")))
        out.append(QSpec(mz, it, sim.entropy_weight(it), pmz, polarity_code(rec.get("ionization_mode"), adduct),
                         adduct, ce, True, min(mz.size, 10) / 10.0))
    for q, red in zip(out, redundant_merged(groups, energies) if out else ()):
        q.indep = not bool(red)
    return [q for q in out if q.mz.size and q.pol != 0], masses


def describe_candidates(smiles, n_proc: int = 0) -> dict:
    """RDKit descriptors of the distinct candidate SMILES (see structs.describe)."""
    uniq = list(dict.fromkeys(s if isinstance(s, str) else "" for s in smiles))
    ok, m2, m1, maccs, el, scaf = structs.describe_many(uniq, n_proc)
    return dict(index={s: i for i, s in enumerate(uniq)}, ok=ok, m2=m2, m1=m1, maccs=maccs, el=el, scaf=scaf,
                fid=structs.formula_id(el))


# ----------------------------------------------------------------------------- public entry
def compute(spectra: pd.DataFrame, pairs: pd.DataFrame, library, exclude=None, tol=DEFAULT_TOL,
            match_da: float | None = None, n_proc: int = 0, all_features: bool = False,
            cand_desc: dict | None = None) -> pd.DataFrame:
    lib = as_library(library, n_proc)
    match_da = lib.match_da if match_da is None else match_da
    pairs = pairs.reset_index(drop=True)
    smiles = pairs["smiles"].tolist() if "smiles" in pairs.columns else [""] * len(pairs)
    desc = cand_desc if cand_desc is not None else describe_candidates(smiles, n_proc)
    didx = np.array([desc["index"][s if isinstance(s, str) else ""] for s in smiles], dtype=np.int64)
    keys = pairs["cand_key"].to_numpy()
    out = np.full((len(pairs), len(ALL_NAMES)), np.nan)
    groups = {mid: sub for mid, sub in spectra.groupby("molecule_id", sort=False)} if len(spectra) else {}
    all_visible = np.ones(lib.n_rows, dtype=bool)
    for mid, idx in pairs.groupby("molecule_id", sort=False).indices.items():
        idx = np.asarray(idx)
        hidden = exclude.get(mid) if exclude else None
        vis = lib.visible(hidden) if hidden else all_visible
        gone = _hidden_structs(lib, hidden, vis)
        feats = _molecule(groups.get(mid), keys[idx], didx[idx], desc, lib, vis, gone, tol, match_da)
        for j, name in enumerate(ALL_NAMES):
            out[idx, j] = feats[name]
    out[~np.isfinite(out)] = np.nan
    index = pd.MultiIndex.from_arrays([pairs["molecule_id"].to_numpy(), keys], names=["molecule_id", "cand_key"])
    frame = pd.DataFrame(out, columns=ALL_NAMES, index=index)
    return frame[ALL_NAMES if all_features else FEATURE_NAMES].astype("float32")


def _hidden_structs(lib, hidden, vis) -> np.ndarray:
    """Structures named in `hidden` that have no visible row left."""
    out = []
    for item in hidden or ():
        key = item[0] if isinstance(item, (tuple, list)) else item
        s = lib.key_to_struct.get(key)
        if s is not None and not vis[lib.struct_ptr[s]:lib.struct_ptr[s + 1]].any():
            out.append(s)
    return np.unique(np.asarray(out, dtype=np.int64))


# ----------------------------------------------------------------------------- one molecule
def _molecule(sub, cand_keys, didx, desc, lib: Library, vis, gone, tol, match_da) -> dict:
    n_c = len(cand_keys)
    F = {name: np.full(n_c, np.nan) for name in ALL_NAMES}
    Q, masses = _prep_queries(sub, match_da)
    for name in ("pl_ref_n_spectra", "pl_ref_n_sources", "pl_ref_n_adducts", "pl_ref_n_matchable",
                 "pl_hit_n_window_structs"):
        F[name] = np.zeros(n_c)
    if Q:
        F["pl_own_frac_q_compared"] = np.zeros(n_c)
    if lib.n_struct == 0:
        return F
    cs = np.array([lib.key_to_struct.get(k, -1) for k in cand_keys], dtype=np.int64)
    mass = float(np.median(masses)) / (1.0 + tol.precursor_offset_ppm * 1e-6) if masses else np.nan
    ws = np.unique(np.concatenate([lib.structs_in_window(mass, tol.precursor_ppm), cs[cs >= 0]])).astype(np.int64)
    cpos = np.where(cs >= 0, np.searchsorted(ws, np.maximum(cs, 0)), -1)
    cand = dict(ok=desc["ok"][didx], fid=desc["fid"][didx], el=desc["el"][didx], m2=desc["m2"][didx],
                m1=desc["m1"][didx], maccs=desc["maccs"][didx], scaf=desc["scaf"][didx])
    # a candidate whose SMILES does not parse borrows the formula of its library structure, if it has one
    cand_fid = np.where(cand["ok"], cand["fid"], np.where(cs >= 0, lib.struct_formula_id[np.maximum(cs, 0)], 0))
    fid_ok = cand["ok"] | ((cs >= 0) & lib.struct_ok[np.maximum(cs, 0)])

    own = _ref_features(F, Q, lib, vis, ws, cpos)
    tab = _pair_tables(Q, lib, own, ws, match_da)
    _own_features(F, Q, tab, cpos)
    _hit_features(F, Q, tab, lib, ws, cs, cpos, cand, cand_fid, fid_ok)
    _open_features(F, Q, lib, vis, gone, cs, cand, cand_fid, fid_ok, match_da)
    return F


def _pick(vec, cpos, default=np.nan):
    """Per-candidate values from a per-window-structure vector."""
    if vec.size == 0:
        return np.full(cpos.size, default, dtype=np.float64)
    return np.where(cpos >= 0, vec[np.maximum(cpos, 0)], default)


# ----------------------------------------------------------------------------- ref group
def _ref_features(F, Q, lib, vis, ws, cpos):
    n_w = ws.size
    rows = lib.rows_of(ws)
    rows = rows[vis[rows]]
    g = np.searchsorted(ws, lib.row_struct[rows])
    n_all = np.bincount(g, minlength=n_w).astype(np.float64)
    F["pl_ref_n_spectra"] = _pick(n_all, cpos, 0.0)
    F["pl_ref_n_sources"] = _pick(_distinct(g, lib.row_src[rows], n_w), cpos, 0.0)
    F["pl_ref_n_adducts"] = _pick(_distinct(g, lib.row_adduct[rows], n_w), cpos, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        F["pl_ref_frac_mass_ok"] = _pick(np.bincount(g, lib.row_mass_ok[rows], n_w) / n_all, cpos)

    qpols = sorted({q.pol for q in Q})
    is_own = np.isin(lib.row_pol[rows], qpols) & (lib.row_inst[rows] != INST_LOW) & (lib.row_nfrag[rows] > 0)
    ro, go = rows[is_own], g[is_own]
    n_own = np.bincount(go, minlength=n_w).astype(np.float64)
    has = n_own > 0
    nan_if_none = lambda v: np.where(has, v, np.nan)
    F["pl_ref_n_matchable"] = _pick(np.bincount(go, ~lib.row_redundant[ro], n_w).astype(np.float64), cpos, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        tims = np.bincount(go, lib.row_inst[ro] == INST_TIMS, n_w)
        F["pl_ref_has_tims"] = _pick(nan_if_none((tims > 0).astype(np.float64)), cpos)
        F["pl_ref_frac_tims"] = _pick(nan_if_none(tims / n_own), cpos)
        F["pl_ref_frac_monomer"] = _pick(nan_if_none(np.bincount(go, lib.row_nmol[ro] == 1, n_w) / n_own), cpos)
    ce = lib.row_ce[ro].astype(np.float64)
    known = np.isfinite(ce)
    F["pl_ref_n_energies"] = _pick(nan_if_none(_distinct(go[known], np.round(ce[known] / 5.0), n_w)), cpos)
    med = np.full(n_w, np.nan)
    nfrag = lib.row_nfrag[ro]
    for p in np.unique(cpos[cpos >= 0]):
        sel = go == p
        if sel.any():
            med[p] = np.median(nfrag[sel])
    F["pl_ref_median_nfrag"] = _pick(med, cpos)

    # query-dependent: adduct coverage and the best available energy gap
    radd, rpol = lib.row_adduct[ro], lib.row_pol[ro]
    same_n, same_d, gap = np.zeros(n_w), 0, np.full(n_w, np.inf)
    for q in Q:
        code = lib.adduct_index.get(q.adduct, -2)
        sel = (radd == code) & (rpol == q.pol)
        if q.indep:
            same_d += 1
            same_n += np.bincount(go[sel], minlength=n_w) > 0
        if np.isfinite(q.ce):
            s2 = sel & known
            np.minimum.at(gap, go[s2], np.abs(ce[s2] - q.ce))
    if same_d:
        F["pl_ref_frac_q_same_adduct"] = _pick(nan_if_none(same_n / same_d), cpos)
    F["pl_ref_ce_gap_min"] = _pick(np.where(np.isfinite(gap), gap, np.nan), cpos)
    return ro, go


# ----------------------------------------------------------------------------- pair tables
_PAIR = ("entw", "ent", "cos", "wcos", "rev", "rng", "top5", "m3", "nmatch", "nm_b", "qs_b", "rs_b", "jac_b",
         "low_b", "ceg_b", "sa", "cee", "ceg", "tims", "xinst", "hyb", "second", "qtop3", "mqrow", "qcons")
_POL = ("cons_entw", "cons_cos", "cons_qs", "cons_rs", "mqrow", "reftop3", "confus")


def _consensus_block(lib, br, bg, match_da):
    """Consensus reference per window structure from its independent monomer rows.

    Returns (Block over the structures that have one, their positions in ws) or (None, empty)."""
    ok = ~lib.row_redundant[br] & (lib.row_nmol[br] == 1)
    rows, gg = br[ok], bg[ok]
    lens = lib.pk_ptr[rows + 1] - lib.pk_ptr[rows]
    idx = gather_index(lib.pk_ptr[rows], lens)
    if idx.size == 0:
        return None, np.zeros(0, np.int64)
    pg = np.repeat(gg, lens)
    mz, it = lib.pk_mz[idx], lib.pk_it[idx].astype(np.float64)
    order = np.lexsort((mz, pg))
    mz, it, pg = mz[order], it[order], pg[order]
    st = np.flatnonzero(np.concatenate(([True], (np.diff(mz) > 2.0 * match_da + 1e-6) | (pg[1:] != pg[:-1]))))
    s_it = np.add.reduceat(it, st)
    s_mz = np.add.reduceat(mz * it, st) / s_it
    ug, inv = np.unique(pg[st], return_inverse=True)
    top = np.zeros(ug.size)
    np.maximum.at(top, inv, s_it)
    rel = s_it / top[inv]
    keep = rel >= sim.FRAG_FLOOR
    s_mz, rel, inv = s_mz[keep], rel[keep], inv[keep]
    first = np.flatnonzero(np.concatenate(([True], inv[1:] != inv[:-1])))
    by_int = np.lexsort((-rel, inv))
    rank = np.empty(rel.size, dtype=np.int64)
    rank[by_int] = np.arange(rel.size) - first[inv[by_int]]
    keep = rank < sim.MAX_PEAKS
    s_mz, rel, inv, rank = s_mz[keep], rel[keep], inv[keep], rank[keep]
    tot = np.bincount(inv, rel, ug.size)
    p = rel / tot[inv]
    ent = -np.bincount(inv, p * np.log(p), ug.size)
    w = np.where(ent[inv] < 3.0, rel ** (0.25 + 0.25 * ent[inv]), rel)
    pmz = np.full(ug.size, np.inf)
    np.minimum.at(pmz, np.searchsorted(ug, gg), np.where(np.isfinite(lib.row_pmz[rows]), lib.row_pmz[rows], np.inf))
    pmz = np.where(np.isfinite(pmz), pmz, np.nan)
    return sim.Block(ug.size, inv.astype(np.int64), s_mz, rel, w, rank.astype(np.int16), pmz), ug


def _pair_tables(Q, lib, own, ws, match_da) -> dict:
    """Similarities of every query spectrum to every window structure, reduced over rows.

    T[name] is [n_query, n_window]; P[name] is [2, n_window] (row 0 positive, 1 negative);
    R holds per-row best scores for the replicate summaries."""
    ro, go = own
    n_q, n_w = len(Q), ws.size
    T = {k: np.full((n_q, n_w), np.nan) for k in _PAIR}
    P = {k: np.full((2, n_w), np.nan) for k in _POL}
    R = dict(g=[], best=[], src=[], red=[])
    for pi, pol in enumerate((1, -1)):
        qi = [i for i, q in enumerate(Q) if q.pol == pol]
        sel = lib.row_pol[ro] == pol
        br, bg = ro[sel], go[sel]
        if not qi or br.size == 0:
            continue
        blk = lib.block(br)
        grp = _Groups(bg)
        cols = grp.present
        radd, rinst = lib.row_adduct[br], lib.row_inst[br]
        rce, rred = lib.row_ce[br].astype(np.float64), lib.row_redundant[br]
        by_mz = np.argsort(blk.mz, kind="stable")
        sorted_mz = blk.mz[by_mz]
        peak_group = grp.inv[blk.owner[by_mz]]
        n_rows = br.size
        M = {k: np.full((len(qi), n_rows), np.nan) for k in
             ("entw", "ent", "cos", "wcos", "nmatch", "qshare", "rshare", "nq", "nr", "rng", "top5", "hyb")}
        qadd = np.array([lib.adduct_index.get(Q[i].adduct, -2) for i in qi])
        qce = np.array([Q[i].ce for i in qi])
        for k, i in enumerate(qi):
            q = Q[i]
            r = sim.score_block(q.mz, q.it, q.pmz, blk, match_da, q_w=q.w)
            for name in ("entw", "ent", "cos", "wcos", "nmatch", "qshare", "rshare", "nq", "nr"):
                M[name][k] = r[name]
            M["rng"][k] = sim.score_block(q.mz, q.it, q.pmz, blk, match_da, q_w=q.w, range_cut=True)["entw"]
            M["top5"][k] = sim.score_block(q.mz, q.it, q.pmz, blk, match_da, top=sim.TOP_K, q_w=q.w)["entw"]
            M["hyb"][k] = sim.hybrid_block(q.mz, q.it, q.pmz, blk, match_da, q_w=q.w)["hcos"]
            # the spectrum's three strongest peaks, looked up in every structure's rows
            if q.indep:
                top = q.mz[sim.intensity_rank(q.it) < 3]
                found = np.zeros(cols.size)
                for m in top:
                    lo, hi = np.searchsorted(sorted_mz, [m - match_da, m + match_da + 1e-12])
                    found[np.unique(peak_group[lo:hi])] += 1.0
                T["qtop3"][i, cols] = found / top.size
        e = M["entw"]
        put = lambda name, val: T[name].__setitem__((np.ix_(qi, cols)), val)
        put("entw", grp.gmax(e))
        put("ent", grp.gmax(M["ent"]))
        put("cos", grp.gmax(M["cos"]))
        put("wcos", grp.gmax(M["wcos"]))
        with np.errstate(invalid="ignore", divide="ignore"):
            put("rev", grp.gmax(np.where(M["qshare"] > 0, M["cos"] / np.sqrt(M["qshare"]), np.nan)).clip(0, 1))
            jac = M["nmatch"] / (M["nq"] + M["nr"] - M["nmatch"])
        put("rng", grp.gmax(M["rng"]))
        put("top5", grp.gmax(M["top5"]))
        m3 = grp.gmax(np.where(M["nmatch"] >= MIN_MATCHED, e, np.nan))
        put("m3", np.where(np.isfinite(grp.gmax(e)), np.nan_to_num(m3, nan=0.0), np.nan))
        put("nmatch", grp.gmax(M["nmatch"]))
        put("nm_b", grp.at_best(e, M["nmatch"]))
        put("qs_b", grp.at_best(e, M["qshare"]))
        put("rs_b", grp.at_best(e, M["rshare"]))
        put("jac_b", grp.at_best(e, jac))
        put("low_b", grp.at_best(e, np.minimum(M["nq"], M["nr"])))
        gap = np.abs(qce[:, None] - rce[None, :])                       # nan when either energy is unknown
        put("ceg_b", -grp.at_best(e, -gap))                              # ties: the smaller gap
        same = (radd[None, :] == qadd[:, None]) & np.isfinite(e)
        put("sa", grp.gmax(np.where(same, e, np.nan)))
        gap_sa = np.where(same, gap, np.nan)
        gmin = grp.gmin(gap_sa)
        with np.errstate(invalid="ignore"):
            closest = gap_sa <= gmin[:, grp.inv] + 1e-9
        put("cee", grp.gmax(np.where(closest, e, np.nan)))
        put("ceg", gmin)
        put("tims", grp.gmax(np.where(rinst[None, :] == INST_TIMS, e, np.nan)))
        put("xinst", grp.gmax(np.where(rinst[None, :] != INST_TIMS, e, np.nan)))
        put("hyb", grp.gmax(np.where((radd[None, :] != qadd[:, None]), M["hyb"], np.nan)))
        e_ind = np.where(rred[None, :], np.nan, e)
        best_ind = grp.gmax(e_ind)
        with np.errstate(invalid="ignore"):
            put("second", grp.gmax(np.where(e_ind < best_ind[:, grp.inv], e_ind, np.nan)))
        R["g"].append(bg)
        R["best"].append(_nmax(e, 0))
        R["src"].append(lib.row_src[br])
        R["red"].append(rred)

        # ---- energy-integrated spectra: merged query against consensus references
        qind = [i for i in qi if Q[i].indep] or qi
        mq_mz, mq_it = sim.consensus([Q[i].mz for i in qind], [Q[i].it for i in qind], match_da)
        pm = [Q[i].pmz for i in qind if np.isfinite(Q[i].pmz)]
        mq_pmz = min(pm) if pm else np.nan
        P["mqrow"][pi, cols] = grp.gmax(sim.score_block(mq_mz, mq_it, mq_pmz, blk, match_da)["entw"][None, :])[0]
        cons, cg = _consensus_block(lib, br, bg, match_da)
        if cons is None:
            continue
        r = sim.score_block(mq_mz, mq_it, mq_pmz, cons, match_da)
        P["cons_entw"][pi, cg], P["cons_cos"][pi, cg] = r["entw"], r["cos"]
        P["cons_qs"][pi, cg], P["cons_rs"][pi, cg] = r["qshare"], r["rshare"]
        for i in qind:
            T["qcons"][i, cg] = sim.score_block(Q[i].mz, Q[i].it, Q[i].pmz, cons, match_da, q_w=Q[i].w)["entw"]
        union = np.sort(np.concatenate([Q[i].mz for i in qi]))
        strong = cons.rank < 3
        _, dist = sim._nearest(union, cons.mz[strong])
        P["reftop3"][pi, cg] = (np.bincount(cons.owner[strong], dist <= match_da, cons.n)
                                / np.bincount(cons.owner[strong], minlength=cons.n))
        confus = np.full(cons.n, np.nan)
        if cons.n > 1:
            first = np.flatnonzero(np.concatenate(([True], cons.owner[1:] != cons.owner[:-1])))
            last = np.concatenate((first[1:], [cons.owner.size]))
            for k in range(cons.n):
                lo, hi = first[k], last[k]
                s = sim.score_block(cons.mz[lo:hi], cons.it[lo:hi], cons.pmz[k], cons, match_da, q_w=cons.w[lo:hi])["entw"]
                s[k] = np.nan
                confus[k] = _nmax(s, 0)
        P["confus"][pi, cg] = confus
    R = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in R.items()}
    return dict(T=T, P=P, R=R)


# ----------------------------------------------------------------------------- own group
def _own_features(F, Q, tab, cpos):
    T, P, R = tab["T"], tab["P"], tab["R"]
    n_q, n_w = T["entw"].shape
    if n_q == 0 or n_w == 0:
        return
    indep = np.array([q.indep for q in Q])
    qual = np.array([q.qual for q in Q])
    pol = np.array([q.pol for q in Q])
    E = T["entw"]
    Ei = E[indep]
    fin_i = np.isfinite(Ei)
    emax = _nmax(E, 0)
    have = np.isfinite(emax)
    argq = np.where(np.isfinite(E), E, -np.inf).argmax(axis=0)
    cols = np.arange(n_w)
    at = lambda name: np.where(have, T[name][argq, cols], np.nan)

    def give(name, vec):
        F[name] = _pick(vec, cpos)

    give("pl_own_entw_max", emax)
    give("pl_own_entw_mean", _nmean(Ei, 0))
    give("pl_own_entw_qwmean", _nmean(Ei, 0, weights=qual[indep][:, None]))
    give("pl_own_entw_min", _nmin(Ei, 0))
    with np.errstate(invalid="ignore", divide="ignore"):
        give("pl_own_frac_q_ge07", np.where(fin_i.any(0), ((Ei >= HIT_LEVEL) & fin_i).sum(0) / fin_i.sum(0), np.nan))
    give("pl_own_ent_max", _nmax(T["ent"], 0))
    give("pl_own_cos_max", _nmax(T["cos"], 0))
    give("pl_own_cos_mean", _nmean(T["cos"][indep], 0))
    give("pl_own_wcos_max", _nmax(T["wcos"], 0))
    give("pl_own_revcos_max", _nmax(T["rev"], 0))
    give("pl_own_range_entw_max", _nmax(T["rng"], 0))
    give("pl_own_top5_entw", _nmax(T["top5"], 0))
    give("pl_own_m3_entw_max", _nmax(T["m3"], 0))
    give("pl_own_nmatch_best", at("nm_b"))
    give("pl_own_nmatch_max", _nmax(T["nmatch"], 0))
    give("pl_own_qshare_best", at("qs_b"))
    give("pl_own_rshare_best", at("rs_b"))
    give("pl_own_qshare_mean", _nmean(T["qs_b"][indep], 0))
    give("pl_own_rshare_mean", _nmean(T["rs_b"][indep], 0))
    give("pl_own_jaccard_best", at("jac_b"))
    give("pl_own_low_info", at("low_b"))
    give("pl_own_sameadd_entw_max", _nmax(T["sa"], 0))
    give("pl_own_sameadd_entw_mean", _nmean(T["sa"][indep], 0))
    give("pl_own_ce_entw_mean", _nmean(T["cee"][indep], 0))
    give("pl_own_ce_gap_best", at("ceg_b"))
    give("pl_own_ce_gap_closest", _nmean(np.where(np.isfinite(T["cee"][indep]), T["ceg"][indep], np.nan), 0))
    give("pl_own_tims_entw_max", _nmax(T["tims"], 0))
    give("pl_own_xinst_entw_max", _nmax(T["xinst"], 0))
    e_pos = _nmax(E[pol == 1], 0) if (pol == 1).any() else np.full(n_w, np.nan)
    e_neg = _nmax(E[pol == -1], 0) if (pol == -1).any() else np.full(n_w, np.nan)
    give("pl_own_pos_entw_max", e_pos)
    give("pl_own_neg_entw_max", e_neg)
    give("pl_own_pol_min", np.minimum(e_pos, e_neg))
    adducts = sorted({q.adduct for q in Q})
    per_add = np.stack([_nmax(E[[q.adduct == a for q in Q]], 0) for a in adducts])
    n_add = np.isfinite(per_add).sum(0)
    give("pl_own_adduct_min", np.where(n_add >= 2, _nmin(per_add, 0), np.nan))
    with np.errstate(invalid="ignore"):
        give("pl_own_n_adducts_ge07", np.where(have, (per_add >= HIT_LEVEL).sum(0), np.nan))
    give("pl_own_2nd_ref", _nmax(T["second"], 0))
    give("pl_own_hyb_xadd_max", _nmax(T["hyb"], 0))

    # replicate summaries need the rows themselves; only candidates are evaluated
    med, nsrc = np.full(n_w, np.nan), np.full(n_w, np.nan)
    for p in np.unique(cpos[cpos >= 0]):
        sel = (R["g"] == p) & np.isfinite(R["best"])
        if not sel.any():
            continue
        ind = sel & ~R["red"].astype(bool)
        med[p] = np.median(R["best"][ind]) if ind.any() else np.median(R["best"][sel])
        nsrc[p] = np.unique(R["src"][sel & (R["best"] >= HIT_LEVEL)]).size
    give("pl_own_ref_median", np.where(have, med, np.nan))
    give("pl_own_n_sources_ge07", np.where(have, nsrc, np.nan))

    ce = P["cons_entw"]
    best_pol = np.where(np.isfinite(ce), ce, -np.inf).argmax(axis=0)
    has_cons = np.isfinite(ce).any(0)
    from_pol = lambda name: np.where(has_cons, P[name][best_pol, cols], np.nan)
    give("pl_own_cons_entw", from_pol("cons_entw"))
    give("pl_own_cons_cos", from_pol("cons_cos"))
    give("pl_own_cons_qshare", from_pol("cons_qs"))
    give("pl_own_cons_rshare", from_pol("cons_rs"))
    give("pl_own_ref_top3_found", from_pol("reftop3"))
    give("pl_own_mq_ref_max", _nmax(P["mqrow"], 0))
    give("pl_own_q_cons_mean", _nmean(T["qcons"][indep], 0))
    give("pl_own_q_top3_found", np.where(have, _nmean(T["qtop3"][indep], 0), np.nan))
    frac = np.isfinite(Ei).sum(0) / max(int(indep.sum()), 1)
    F["pl_own_frac_q_compared"] = _pick(frac, cpos, 0.0)


# ----------------------------------------------------------------------------- hit group
def _hit_features(F, Q, tab, lib, ws, cs, cpos, cand, cand_fid, fid_ok):
    T, P = tab["T"], tab["P"]
    n_q, n_w = T["entw"].shape
    n_c = cpos.size
    if n_q == 0 or n_w == 0:
        return
    indep = np.array([q.indep for q in Q])
    pol = np.array([q.pol for q in Q])
    E = T["entw"]
    emax = _nmax(E, 0)
    valid = np.isfinite(emax)
    F["pl_hit_n_window_structs"] = np.full(n_c, float(valid.sum()))
    if not valid.any():
        return
    argq = np.where(np.isfinite(E), E, -np.inf).argmax(axis=0)
    nm_best = T["nm_b"][argq, np.arange(n_w)]
    emean = _nmean(E[indep], 0)
    sa, xi = _nmax(T["sa"], 0), _nmax(T["xinst"], 0)
    ce = P["cons_entw"]
    cons = _nmax(ce, 0)
    confus = _nmax(P["confus"], 0)
    best_any = float(np.nanmax(emax))
    srt = np.sort(emax[valid])[::-1]
    F["pl_hit_best_any"] = np.full(n_c, best_any)
    if srt.size >= 2:
        F["pl_hit_top_gap"] = np.full(n_c, srt[0] - srt[1])
    fid_w = lib.struct_formula_id[ws]

    # votes: each independent spectrum (then each adduct, each polarity) names its top structure
    def share(mat):
        top = _nmax(mat, 1)
        rows = np.isfinite(top)
        if not rows.any():
            return np.full(n_w, np.nan), 0
        with np.errstate(invalid="ignore"):
            win = (mat[rows] == top[rows][:, None]).astype(np.float64)
        return (win / win.sum(1, keepdims=True)).mean(0), int(rows.sum())

    vote_q, _ = share(E[indep])
    adducts = sorted({q.adduct for q in Q})
    vote_a, _ = share(np.stack([_nmax(E[[q.adduct == a for q in Q]], 0) for a in adducts]))
    pol_rows = [_nmax(E[pol == p], 0) for p in (1, -1) if (pol == p).any()]
    pol_rows = [r for r in pol_rows if np.isfinite(r).any()]
    both = np.full(n_w, np.nan)
    if len(pol_rows) == 2:
        both = np.ones(n_w)
        for r in pol_rows:
            with np.errstate(invalid="ignore"):
                both *= (r == np.nanmax(r)).astype(np.float64)
    F["pl_hit_vote_share"] = _pick(vote_q, cpos, 0.0 if np.isfinite(vote_q).any() else np.nan)
    F["pl_hit_vote_adducts"] = _pick(vote_a, cpos, 0.0 if np.isfinite(vote_a).any() else np.nan)
    F["pl_hit_pol_both_top"] = _pick(both, cpos, 0.0 if np.isfinite(both).any() else np.nan)
    F["pl_hit_ref_confus"] = _pick(confus, cpos)

    morgan_w = None
    for i in range(n_c):
        p = cpos[i]
        others = np.ones(n_w, dtype=bool)
        own = dict(e=np.nan, mean=np.nan, sa=np.nan, xi=np.nan, cons=np.nan)
        if p >= 0:
            others[p] = False
            own = dict(e=emax[p], mean=emean[p], sa=sa[p], xi=xi[p], cons=cons[p])
        ov = others & valid
        if ov.any():
            s_star = np.flatnonzero(ov)[np.argmax(emax[ov])]
            F["pl_hit_best_other"][i] = emax[s_star]
            F["pl_hit_margin"][i] = own["e"] - emax[s_star]
            F["pl_hit_best_other_nmatch"][i] = nm_best[s_star]
            F["pl_hit_n_close"][i] = float((emax[ov] >= best_any - CLOSE_DELTA).sum())
            if cand["ok"][i] and lib.struct_ok[ws[s_star]]:
                if morgan_w is None:
                    morgan_w = structs.unpack(lib.struct_morgan[ws], structs.MORGAN_BITS)
                x = structs.unpack(cand["m2"][i:i + 1], structs.MORGAN_BITS)[0]
                inter = float(x @ morgan_w[s_star])
                union = float(x.sum() + morgan_w[s_star].sum() - inter)
                F["pl_hit_other_tanimoto"][i] = inter / union if union > 0 else np.nan
        else:
            F["pl_hit_n_close"][i] = 0.0
        for name, vec, mine in (("pl_hit_margin_mean", emean, own["mean"]), ("pl_hit_margin_sameadd", sa, own["sa"]),
                                ("pl_hit_margin_xinst", xi, own["xi"]), ("pl_hit_cons_margin", cons, own["cons"])):
            m = others & np.isfinite(vec)
            if m.any():
                F[name][i] = mine - vec[m].max()
        if fid_ok[i]:
            same = valid & (fid_w == cand_fid[i]) & lib.struct_ok[ws]
            F["pl_hit_n_isomer_structs"][i] = float(same.sum())      # the candidate itself included: no self-exclusion
            iso = same & others
            if iso.any():
                F["pl_hit_best_isomer"][i] = emax[iso].max()
                F["pl_hit_margin_isomer"][i] = own["e"] - emax[iso].max()


# ----------------------------------------------------------------------------- open search: tail, analogs, tables
def _query_bins(values, weights, nb):
    """Each value goes to its own bin and to the neighbouring bin on the nearer side."""
    b1 = np.floor((values - BIN_DA / 2.0) / BIN_DA).astype(np.int64)
    cols = np.concatenate((b1, b1 + 1))
    vals = np.concatenate((weights, weights))
    ok = (cols >= 0) & (cols < nb)
    return cols[ok], vals[ok]


def _open_search(Q, qi, lib, pol, vis, match_da):
    """Binned open search of one polarity; exact rescoring of the best N_SHORT structures per spectrum."""
    B = lib.binned(pol)
    n = B["rows"].size
    if n == 0 or not qi:
        return None
    nb = B["LT"].shape[0]
    visb = vis[B["rows"]]
    srow, inv = B["srow"], B["inv"]
    svis = np.add.reduceat(visb.astype(np.int64), srow) > 0
    r_d, c_d, v_d, r_n, c_n, v_n = [], [], [], [], [], []
    for k, i in enumerate(qi):
        q = Q[i]
        val = np.sqrt(q.it / q.it.sum()).astype(np.float32)
        c, v = _query_bins(q.mz, val, nb)
        r_d.append(np.full(c.size, k)); c_d.append(c); v_d.append(v)
        if np.isfinite(q.pmz):
            c, v = _query_bins(q.pmz - q.mz, val, nb)
            r_n.append(np.full(c.size, k)); c_n.append(c); v_n.append(v)
    cat = lambda parts, dt: np.concatenate(parts).astype(dt) if parts else np.zeros(0, dt)
    Qd = sp.csr_matrix((cat(v_d, np.float32), (cat(r_d, np.int64), cat(c_d, np.int64))), shape=(len(qi), nb))
    Qn = sp.csr_matrix((cat(v_n, np.float32), (cat(r_n, np.int64), cat(c_n, np.int64))), shape=(len(qi), nb))
    D = np.asarray((Qd @ B["LT"]).todense(), dtype=np.float32)
    N = np.asarray((Qn @ B["LNT"]).todense(), dtype=np.float32)
    D[:, ~visb] = 0.0
    Ds = np.maximum.reduceat(D, srow, axis=1)
    row_pmz = lib.row_pmz[B["rows"]]
    arange = np.arange(n)
    nei_s, nei_h, nei_c, nei_sh = [], [], [], []
    for k, i in enumerate(qi):
        q = Q[i]
        with np.errstate(invalid="ignore"):
            shiftable = np.abs(q.pmz - row_pmz) > match_da
        H = D[k] + np.where(shiftable, N[k], 0.0)
        H[~visb] = -1.0
        Hs = np.maximum.reduceat(H, srow)
        brow = np.maximum.reduceat(np.where(H == Hs[inv], arange, -1), srow)
        cand_s = np.flatnonzero(Hs > 0)
        if cand_s.size > N_SHORT:
            cand_s = cand_s[np.argpartition(-Hs[cand_s], N_SHORT)[:N_SHORT]]
        if cand_s.size == 0:
            continue
        rows = B["rows"][brow[cand_s]]
        hy = sim.hybrid_block(q.mz, q.it, q.pmz, lib.block(rows), match_da, q_w=q.w)
        nei_s.append(B["sidx"][cand_s]); nei_h.append(hy["hcos"]); nei_c.append(hy["cos"]); nei_sh.append(hy["shift_share"])
    nei = None
    if nei_s:
        s, h, c, sh = (np.concatenate(x) for x in (nei_s, nei_h, nei_c, nei_sh))
        order = np.lexsort((-h, s))
        s, h, c, sh = s[order], h[order], c[order], sh[order]
        first = np.flatnonzero(np.concatenate(([True], s[1:] != s[:-1])))
        nei = dict(s=s[first], h=h[first], sh=sh[first], c=np.maximum.reduceat(c, first))
    return dict(B=B, Ds=Ds, svis=svis, visb=visb, nei=nei)


def _merge_neighbours(parts):
    parts = [p for p in parts if p is not None]
    if not parts:
        return None
    s, h, c, sh = (np.concatenate([p[k] for p in parts]) for k in ("s", "h", "c", "sh"))
    order = np.lexsort((-h, s))
    s, h, c, sh = s[order], h[order], c[order], sh[order]
    first = np.flatnonzero(np.concatenate(([True], s[1:] != s[:-1])))
    return dict(s=s[first], h=h[first], sh=sh[first], c=np.maximum.reduceat(c, first))


def _top_neighbours(nei, by, n):
    """The n best neighbours by `by` ('h' or 'c'), descending."""
    if nei is None or nei["s"].size == 0:
        return None
    order = np.argsort(-nei[by], kind="stable")[:n]
    order = order[nei[by][order] > 0]
    return dict(s=nei["s"][order], w=nei[by][order], sh=nei["sh"][order]) if order.size else None


def _prop(lib, top, cs, xc, n_bits_c):
    """Tanimoto of every candidate to a neighbour list; own structure masked. Returns (T, mask, inter, nbits)."""
    xn = np.asarray(lib.morgan_sparse[top["s"]].todense(), dtype=np.float32)
    nb = xn.sum(1)
    inter = xc @ xn.T
    with np.errstate(invalid="ignore", divide="ignore"):
        tani = inter / (n_bits_c[:, None] + nb[None, :] - inter)
    mask = (top["s"][None, :] != cs[:, None]) & lib.struct_ok[top["s"]][None, :]
    return tani, mask, inter, nb


def _open_features(F, Q, lib, vis, gone, cs, cand, cand_fid, fid_ok, match_da):
    n_c = cs.size
    if not Q:
        return
    res = {}
    for pol in (1, -1):
        qi = [i for i, q in enumerate(Q) if q.pol == pol]
        res[pol] = _open_search(Q, qi, lib, pol, vis, match_da) if qi else None

    # ---- empirical tail of the candidate's own best binned cosine against the whole library
    tail = np.full(n_c, np.nan)
    for pol in (1, -1):
        r = res[pol]
        if r is None:
            continue
        sidx, svis, Ds = r["B"]["sidx"], r["svis"], r["Ds"]
        p = np.searchsorted(sidx, np.maximum(cs, 0))
        okc = (cs >= 0) & (p < sidx.size)
        okc[okc] &= (sidx[p[okc]] == cs[okc]) & svis[p[okc]]
        if not okc.any() or not svis.any():
            continue
        pool = np.sort(Ds[:, svis], axis=1)
        n_pool = pool.shape[1]
        best = np.full(n_c, np.inf)
        for k in range(Ds.shape[0]):
            v = Ds[k, p[okc]]
            cnt = n_pool - np.searchsorted(pool[k], v, side="left")
            best[okc] = np.minimum(best[okc], np.where(v > 0, cnt, n_pool) / n_pool)
        tail = np.where(okc, np.fmin(tail, best), tail)
    with np.errstate(divide="ignore", invalid="ignore"):
        F["pl_hit_open_tail"] = np.log10(tail)

    _analog_features(F, lib, res, gone, cs, cand, cand_fid, fid_ok)
    _te_features(F, Q, lib, res, cs, cand)


def _analog_features(F, lib, res, gone, cs, cand, cand_fid, fid_ok):
    n_c = cs.size
    nei_pol = {pol: (res[pol]["nei"] if res[pol] is not None else None) for pol in (1, -1)}
    nei = _merge_neighbours([nei_pol[1], nei_pol[-1]])
    F["pl_ana_n_ge06"] = np.zeros(n_c)
    if nei is None:
        return
    okc = cand["ok"]
    xc = structs.unpack(cand["m2"], structs.MORGAN_BITS)
    nbc = xc.sum(1)

    def prop_max(top):
        out = np.full(n_c, np.nan)
        if top is None:
            return out
        tani, mask, _, _ = _prop(lib, top, cs, xc, nbc)
        for i in range(n_c):
            keep = np.flatnonzero(mask[i])[:N_NEI]
            if keep.size and okc[i]:
                out[i] = np.max(tani[i, keep] * top["w"][keep] ** 3)
        return out

    F["pl_ana_plain_prop_max"] = prop_max(_top_neighbours(nei, "c", N_NEI + 1))
    F["pl_ana_pos_prop_max"] = prop_max(_top_neighbours(nei_pol[1], "h", N_NEI + 1))
    F["pl_ana_neg_prop_max"] = prop_max(_top_neighbours(nei_pol[-1], "h", N_NEI + 1))

    top = _top_neighbours(nei, "h", N_NEI + 1)
    if top is None:
        return
    tani, mask, inter, nbn = _prop(lib, top, cs, xc, nbc)
    s = top["s"]
    el_n = lib.struct_elements[s].astype(np.int64)
    fid_n, scaf_n = lib.struct_formula_id[s], lib.struct_scaffold[s]
    keys_n = lib.keys_matrix("maccs")[s]
    kc = structs.unpack(cand["maccs"], structs.MACCS_BITS)[:, 1:]
    key_tot, key_n = _key_totals(lib, "maccs", gone)
    keys_lib = lib.keys_matrix("maccs")
    for i in range(n_c):
        keep = np.flatnonzero(mask[i])[:N_NEI]
        if keep.size == 0:
            continue
        h = top["w"][keep]
        w = h ** 3
        F["pl_ana_top1_sim"][i] = h[0]
        F["pl_ana_n_ge06"][i] = float((h >= 0.6).sum())
        F["pl_ana_shift_share_top1"][i] = top["sh"][keep[0]]
        if not okc[i]:
            continue
        t = tani[i, keep]
        wsum = w.sum()
        F["pl_ana_prop_max"][i] = np.max(t * w)
        F["pl_ana_prop_wmean"][i] = (t * w).sum() / wsum
        F["pl_ana_tani_top1"][i] = t[0]
        F["pl_ana_tani_max10"][i] = t[:N_TOP].max()
        F["pl_ana_tani_mean10"][i] = t[:N_TOP].mean()
        with np.errstate(invalid="ignore", divide="ignore"):
            F["pl_ana_contain_wmean"][i] = (inter[i, keep] / nbn[keep] * w).sum() / wsum
            F["pl_ana_cover_wmean"][i] = (inter[i, keep] / nbc[i] * w).sum() / wsum if nbc[i] > 0 else np.nan
        xp = (inter[i, keep] * w).sum() / wsum
        sp_ = (nbn[keep] * w).sum() / wsum
        den = nbc[i] + sp_ - xp
        F["pl_ana_knn_tanimoto"][i] = xp / den if den > 0 else np.nan
        # prior without the candidate's own structure, like everything else in this group
        own_in = cs[i] >= 0 and lib.struct_ok[cs[i]] and cs[i] not in gone
        tot_i, n_i = (key_tot - keys_lib[cs[i]], key_n - 1.0) if own_in else (key_tot, key_n)
        pri = np.clip(tot_i / n_i, 0.01, 0.99) if n_i > 0 else np.full(key_tot.size, 0.5)
        pk = np.clip((keys_n[keep] * w[:, None]).sum(0) + pri, 1e-6, None) / (wsum + 1.0)
        pk = np.clip(pk, 1e-4, 1 - 1e-4)
        F["pl_ana_knn_maccs_ll"][i] = float(np.mean(kc[i] * np.log(pk / pri) + (1 - kc[i]) * np.log((1 - pk) / (1 - pri))))
        if fid_ok[i]:
            iso = fid_n[keep] == cand_fid[i]
            if iso.any():
                F["pl_ana_iso_prop_max"][i] = np.max(t[iso] * w[iso])
            if (~iso).any():
                F["pl_ana_noniso_prop_max"][i] = np.max(t[~iso] * w[~iso])
        k10 = keep[:N_TOP]
        w10 = w[:N_TOP]
        diff = cand["el"][i].astype(np.int64)[None, :] - el_n[k10]
        heavy = np.delete(diff, 1, axis=1)
        atoms = np.abs(heavy).sum(1)
        F["pl_ana_dform_atoms_top1"][i] = atoms[0]
        F["pl_ana_dform_atoms_w"][i] = (atoms * w10).sum() / w10.sum()
        one_sided = (heavy >= 0).all(1) | (heavy <= 0).all(1)
        F["pl_ana_dform_onesided_w"][i] = (one_sided * w10).sum() / w10.sum()
        F["pl_ana_dform_known_w"][i] = (structs.is_known_mod(diff) * w10).sum() / w10.sum()
        if cand["scaf"][i] != 0:
            F["pl_ana_scaffold_w"][i] = ((scaf_n[k10] == cand["scaf"][i]) * w10).sum() / w10.sum()


def _key_totals(lib, vocab, gone):
    """(per-key count, number of structures) over described library structures, fully hidden ones taken out."""
    key = ("prior", vocab)
    keys = lib.keys_matrix(vocab)
    if key not in lib._cache:
        lib._cache[key] = (keys[lib.struct_ok].sum(0).astype(np.float64), float(lib.struct_ok.sum()))
    tot, n = lib._cache[key]
    gone = gone[lib.struct_ok[gone]] if gone.size else gone
    if gone.size:
        tot, n = tot - keys[gone].sum(0), n - gone.size
    return tot, n


# ----------------------------------------------------------------------------- te group
def _units(Q, qi, kind):
    """Evidence units of one polarity: the m/z (or loss) of the strongest peak per 0.01 Da bin, top N_UNITS."""
    vals, its = [], []
    for i in qi:
        q = Q[i]
        if not q.indep:
            continue
        strong = q.it >= TE_MIN_REL
        if kind == "frag":
            vals.append(q.mz[strong])
        elif np.isfinite(q.pmz):
            vals.append(q.pmz - q.mz[strong])
        else:
            continue
        its.append(q.it[strong])
    if not vals:
        return np.zeros(0)
    x, it = np.concatenate(vals), np.concatenate(its)
    ok = np.isfinite(x) & (x > 0)
    x, it = x[ok], it[ok]
    order = np.argsort(-it, kind="stable")
    x = x[order]
    _, first = np.unique(np.floor(x / BIN_DA).astype(np.int64), return_index=True)
    return x[np.sort(first)[:N_UNITS]]


def _membership(B, table, units, visb):
    """Dense [n_units, n_struct_of_polarity] 0/1: which visible structures show each unit."""
    mat = B[table]
    nb = mat.shape[1]
    out = np.zeros((units.size, B["sidx"].size), dtype=np.float32)
    b1 = np.floor((units - BIN_DA / 2.0) / BIN_DA).astype(np.int64)
    for u in range(units.size):
        for b in (b1[u], b1[u] + 1):
            if 0 <= b < nb:
                rows = mat.indices[mat.indptr[b]:mat.indptr[b + 1]]
                rows = rows[visb[rows]]
                out[u, B["inv"][rows]] = 1.0
    return out


def _te_features(F, Q, lib, res, cs, cand):
    n_c = cs.size
    okc = cand["ok"]
    vocab_keys = {"maccs": structs.unpack(cand["maccs"], structs.MACCS_BITS)[:, 1:],
                  "morgan1": structs.unpack(cand["m1"], structs.MORGAN_TE_BITS)}
    xc = structs.unpack(cand["m2"], structs.MORGAN_BITS)
    nbc = xc.sum(1)
    # per (kind, polarity): membership, the polarity's structure list, the candidate's position in it
    parts = {"frag": [], "loss": []}
    for pol in (1, -1):
        r = res[pol]
        if r is None:
            continue
        B = r["B"]
        qi = [i for i, q in enumerate(Q) if q.pol == pol]
        p = np.searchsorted(B["sidx"], np.maximum(cs, 0))
        inlib = (cs >= 0) & (p < B["sidx"].size)
        inlib[inlib] &= B["sidx"][p[inlib]] == cs[inlib]
        for kind, table in (("frag", "TF"), ("loss", "TN")):
            units = _units(Q, qi, kind)
            if units.size == 0:
                continue
            parts[kind].append(dict(B=B, pol=pol, svis=r["svis"], mem=_membership(B, table, units, r["visb"]),
                                    p=np.where(inlib, p, -1)))

    for kind in ("frag", "loss"):
        if not parts[kind]:
            continue
        # ---- count tables on the two vocabularies
        for vocab in ("maccs", "morgan1"):
            n_keys = vocab_keys[vocab].shape[1]
            keys_all = lib.keys_matrix(vocab)
            pre = []
            for part in parts[kind]:
                B, svis, mem = part["B"], part["svis"], part["mem"]
                ck = ("keys_pol", vocab, part["pol"])
                if ck not in lib._cache:
                    kp = lib.keys_sparse(vocab)[B["sidx"]]
                    lib._cache[ck] = (kp, np.asarray(kp.sum(0), dtype=np.float64).ravel())
                kp, tot = lib._cache[ck]
                hidden = np.flatnonzero(~svis)
                n_k = tot - (np.asarray(kp[hidden].sum(0), dtype=np.float64).ravel() if hidden.size else 0.0)
                pre.append(dict(n_u=mem.sum(1).astype(np.float64), n_uk=np.asarray((sp.csr_matrix(mem) @ kp).todense(),
                                                                                   dtype=np.float64),
                                n_k=n_k, n=float(svis.sum()), mem=mem, p=part["p"], svis=svis))
            for i in range(n_c):
                if not okc[i]:
                    continue
                x = vocab_keys[vocab][i].astype(np.float64)
                terms, support, pbar, pris = [], [], [], []
                for d in pre:
                    n_u, n_uk, n_k, n = d["n_u"], d["n_uk"], d["n_k"], d["n"]
                    p = d["p"][i]
                    if p >= 0 and d["svis"][p]:
                        own_keys = keys_all[cs[i]].astype(np.float64)
                        m = d["mem"][:, p].astype(np.float64)
                        n_u = n_u - m
                        n_uk = n_uk - m[:, None] * own_keys[None, :]
                        n_k = n_k - own_keys
                        n = n - 1.0
                    if n <= 0:
                        continue
                    pri = np.clip(n_k / n, 0.005, 0.995)
                    # (n_uk + alpha * pri) / (n_u + alpha), written so that a unit nobody shows gives exactly the prior
                    post = np.clip(pri + (n_uk - n_u[:, None] * pri) / (n_u[:, None] + TE_ALPHA), 1e-4, 1 - 1e-4)
                    terms.append(x * np.log(post / pri) + (1 - x) * np.log((1 - post) / (1 - pri)))
                    support.append(n_u)
                    pbar.append(post - pri)
                    pris.append(pri)
                if not terms:
                    continue
                t = np.vstack(terms)                              # [units, keys]
                per_unit = t.sum(1) / n_keys
                if vocab == "morgan1":
                    F[f"pl_te_morgan_{kind}_llr"][i] = per_unit.mean()
                    continue
                per_key = t.mean(0)
                F[f"pl_te_{kind}_llr"][i] = per_unit.mean()
                F[f"pl_te_{kind}_best_key"][i] = np.clip(per_key.max(), -3, 3)
                F[f"pl_te_{kind}_worst_key"][i] = np.clip(per_key.min(), -3, 3)
                F[f"pl_te_{kind}_frac_units_pos"][i] = float((per_unit > 0).mean())
                dev = np.vstack(pbar).mean(0)
                xd = x - np.mean(pris, axis=0)
                den = np.linalg.norm(dev) * np.linalg.norm(xd)
                F[f"pl_te_{kind}_cos"][i] = float(dev @ xd / den) if den > 0 else np.nan
                if kind == "frag":
                    F["pl_te_frag_present_llr"][i] = (t * x).sum(1).mean() / n_keys
                    F["pl_te_frag_absent_llr"][i] = (t * (1 - x)).sum(1).mean() / n_keys
                    F["pl_te_frag_n_keys_pos"][i] = float((per_key > TE_KEY_LEVEL).sum())
                    F["pl_te_frag_n_keys_neg"][i] = float((per_key < -TE_KEY_LEVEL).sum())
                    F["pl_te_frag_best_unit"][i] = per_unit.max()
                    F["pl_te_frag_worst_unit"][i] = per_unit.min()
                    F["pl_te_units_supported"][i] = float((np.concatenate(support) >= TE_MIN_SUPPORT).mean())

        # ---- rare shared bins: Tanimoto to the structures that show the same unit
        num, den, best = np.zeros(n_c), np.zeros(n_c), np.full(n_c, np.nan)
        for part in parts[kind]:
            B, svis, mem = part["B"], part["svis"], part["mem"]
            n_u = mem.sum(1)
            elig = (n_u >= 1) & (n_u <= TE_MAX_STRUCTS + 1)
            if not elig.any():
                continue
            cols = np.flatnonzero(mem[elig].any(0))
            sub = mem[elig][:, cols]                              # [units, cols]
            ms = lib.morgan_sparse[B["sidx"][cols]]
            inter = np.asarray((ms @ sp.csr_matrix(xc).T).todense(), dtype=np.float64).T      # [cands, cols]
            with np.errstate(invalid="ignore", divide="ignore"):
                tani = inter / (nbc[:, None] + lib.morgan_count[B["sidx"][cols]][None, :] - inter)
            tani = np.nan_to_num(tani)
            sum_t = tani @ sub.T                                  # [cands, units]
            n_e = np.broadcast_to(n_u[elig].astype(np.float64), sum_t.shape).copy()
            pos = np.searchsorted(cols, np.maximum(part["p"], 0))
            own = (part["p"] >= 0) & (pos < cols.size)
            own[own] &= cols[pos[own]] == part["p"][own]
            for i in np.flatnonzero(own):
                m = sub[:, pos[i]]
                sum_t[i] -= m * tani[i, pos[i]]
                n_e[i] -= m
            in_pop = part["p"] >= 0
            in_pop[in_pop] &= svis[part["p"][in_pop]]
            n_pop = (float(svis.sum()) - in_pop)[:, None]         # the candidate itself is not in its own population
            ok = (n_e >= 1) & (n_e <= TE_MAX_STRUCTS)
            with np.errstate(invalid="ignore", divide="ignore"):
                mean_t = np.where(ok, sum_t / n_e, np.nan)
                wgt = np.where(ok, np.log(np.maximum(n_pop, 2.0) / np.maximum(n_e, 1.0)), 0.0)
            num += np.nansum(mean_t * wgt, axis=1)
            den += wgt.sum(1)
            best = np.fmax(best, _nmax(mean_t, 1))
        with np.errstate(invalid="ignore", divide="ignore"):
            val = np.where((den > 0) & okc, num / den, np.nan)
        if kind == "frag":
            F["pl_te_bin_tanimoto"] = val
            F["pl_te_bin_tanimoto_max"] = np.where(okc, best, np.nan)
        else:
            F["pl_te_loss_bin_tanimoto"] = val
