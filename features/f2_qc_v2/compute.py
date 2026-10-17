"""Pair features: score each candidate's predicted cleavage ions against the molecule's spectra.

    from features.f2_qc_v2.compute import compute, FEATURE_NAMES
    from features.f2_qc_v2.model import Model
    table = compute(spectra, pairs, Model.load(model_dir))   # spectra: test schema; pairs: molecule_id, cand_key, smiles

Returns float32 indexed by (molecule_id, cand_key), one row per row of `pairs`, columns FEATURE_NAMES (CANDIDATE_NAMES
with all_features=True). Label-free: the model is the only learnt input, and the caller picks the model whose training
data excluded the group's true structure (laptop_build.py does this per fold).

Per spectrum s and candidate c, slots (slots.py) are merged into ions u (one per distinct m/z, rounded to 0.1 mDa).
An ion's probabilities combine its routes as a noisy-OR: P_u = 1 - prod(1 - p_slot) under the full model (null + the
candidate's chemistry), Q_u likewise under the chemistry-blind null. y_u = 1 when a peak matches. Then, for spectrum s,

    cl_llr        sum_u [ y_u ln(P_u / Q_u) + (1 - y_u) ln((1 - P_u) / (1 - Q_u)) ]
    cl_llr_obs    the observed part, sum over y_u = 1 of ln(P_u / Q_u)
    cl_llr_abs    the absent part, sum over y_u = 0 of ln((1 - P_u) / (1 - Q_u))
    cl_expl       sum_k sqrt(I_k) B_k / sum_k sqrt(I_k) over the spectrum's peaks k at m/z >= 50,
                  B_k = the largest P_u among ions matching peak k (0 when none does)
    cl_top_absent the largest P_u among unobserved ions (lower is better)
    cl_base_expl  mean of B_k over the three strongest peaks at m/z >= 50

and the reported value is the mean over the molecule's used spectra (a merged spectrum covered by single-energy spectra
of the same adduct is skipped). Extra columns with all_features=True: cl_llr_per_ion (cl_llr / number of ions),
cl_expl_lr (as cl_expl with the best ln(P/Q) of a matching ion instead of P), cl_n_ions, cl_llr_max (largest single
observed ln(P/Q)).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from features.common.chem import DEFAULT_TOL, MassTol
from features.f2_qc_v2 import slots as sl
from features.f2_qc_v2.events import events_from_smiles

# Frozen 2026-10-17 on the design set (np_dev + e180; STATUS.md) before any look at the 45 clean natural products.
FEATURE_NAMES = ["cl_llr", "cl_llr_obs", "cl_expl", "cl_top_absent", "cl_base_expl"]
CANDIDATE_NAMES = FEATURE_NAMES + ["cl_llr_abs", "cl_llr_per_ion", "cl_expl_lr", "cl_n_ions", "cl_llr_max"]
EPS = 1e-6
ROUND = 1e-4


def ion_stats(o: sl.Observed, p: np.ndarray, q: np.ndarray, sp: sl.Spec) -> dict | None:
    if len(o.mz) == 0:
        return None
    key = np.rint(o.mz / ROUND).astype(np.int64)
    uk, inv = np.unique(key, return_inverse=True)
    lp = np.log1p(-np.clip(p, 0, 1 - EPS))
    lq = np.log1p(-np.clip(q, 0, 1 - EPS))
    P = np.clip(1.0 - np.exp(np.bincount(inv, weights=lp, minlength=len(uk))), EPS, 1 - EPS)
    Q = np.clip(1.0 - np.exp(np.bincount(inv, weights=lq, minlength=len(uk))), EPS, 1 - EPS)
    y = np.zeros(len(uk), bool)
    y[inv[o.y]] = True
    lr_obs = np.log(P / Q)
    lr_abs = np.log((1 - P) / (1 - Q))
    obs = float(lr_obs[y].sum())
    ab = float(lr_abs[~y].sum())
    in_range = sp.mz >= sl.MIN_MZ
    w = np.sqrt(sp.inten) * in_range
    B = np.zeros(len(sp.mz))
    Lb = np.zeros(len(sp.mz))
    if o.y.any():
        pk, ion = o.peak[o.y], inv[o.y]
        np.maximum.at(B, pk, P[ion])
        Lm = np.full(len(sp.mz), -np.inf)
        np.maximum.at(Lm, pk, lr_obs[ion])
        Lb = np.where(np.isfinite(Lm), Lm, 0.0)
    wsum = w.sum()
    top = np.argsort(-(sp.inten * in_range), kind="stable")[:3]
    top = top[in_range[top]]
    absent = P[~y]
    return {"cl_llr": obs + ab, "cl_llr_obs": obs, "cl_llr_abs": ab,
            "cl_expl": float((w * B).sum() / wsum) if wsum > 0 else np.nan,
            "cl_top_absent": float(absent.max()) if len(absent) else 0.0,
            "cl_base_expl": float(B[top].mean()) if len(top) else np.nan,
            "cl_llr_per_ion": (obs + ab) / len(uk),
            "cl_expl_lr": float((w * Lb).sum() / wsum) if wsum > 0 else np.nan,
            "cl_n_ions": float(len(uk)), "cl_llr_max": float(lr_obs[y].max()) if y.any() else 0.0}


class _Cache:
    """Events per SMILES and (templates, chemistry logit) per (SMILES, adduct class, instrument class), bounded:
    an entry of the second kind holds about 0.2 MB, so it is kept small (each is cleared when full)."""

    def __init__(self, max_events: int = 5_000, max_templates: int = 500):
        self.ev, self.tf, self.max_ev, self.max_tf = {}, {}, max_events, max_templates

    def events(self, smi):
        if smi not in self.ev:
            if len(self.ev) >= self.max_ev:
                self.ev.clear()
            self.ev[smi] = events_from_smiles(smi)
        return self.ev[smi]

    def keep(self, k, v):
        if self.max_tf <= 0:
            return
        if len(self.tf) >= self.max_tf:
            self.tf.clear()
        self.tf[k] = v


def compute(spectra: pd.DataFrame, pairs: pd.DataFrame, model, tol: MassTol = DEFAULT_TOL,
            all_features: bool = False, cache: _Cache | None = None, timings: dict | None = None,
            instr_override: int | None = None) -> pd.DataFrame:
    """instr_override: instrument class to assume for every query spectrum (None reads instrument_type)."""
    names = CANDIDATE_NAMES if all_features else FEATURE_NAMES
    cache = cache if cache is not None else _Cache()
    by_mol = {m: g for m, g in spectra.groupby("molecule_id", sort=False)}
    out = np.full((len(pairs), len(names)), np.nan, dtype=np.float32)
    tm = dict(events=0.0, templates=0.0, chem=0.0, observe=0.0, null=0.0, score=0.0)
    pairs = pairs.reset_index(drop=True)
    smiles = pairs["smiles"].to_numpy()
    for mid, idx in pairs.groupby("molecule_id", sort=False).indices.items():
        sub = by_mol.get(mid)
        specs = sl.prepare(sub.to_dict("records"), instr_override) if sub is not None else []
        if not specs:
            continue
        conds = sorted({(s.adduct_class, s.instr) for s in specs})
        # templates and chemistry logits for every candidate and condition, predicted in one batch per molecule
        need, tpl = [], {}
        for i in idx:
            t0 = time.time()
            ev = cache.events(smiles[i])
            tm["events"] += time.time() - t0
            if ev is None or ev.n_events == 0:
                continue
            for c in conds:
                k = (smiles[i], c)
                if k in cache.tf:
                    tpl[k] = cache.tf[k]
                elif k not in tpl:
                    t0 = time.time()
                    tpl[k] = (sl.templates(ev, c[0], c[1]), None)
                    tm["templates"] += time.time() - t0
                    need.append(k)
        if need:
            t0 = time.time()
            Xc = np.concatenate([tpl[k][0].Xchem for k in need])
            f = model.chem_logit(Xc)
            at = 0
            for k in need:
                n = len(tpl[k][0].mz)
                tpl[k] = (tpl[k][0], f[at:at + n])
                at += n
                cache.keep(k, tpl[k])
            tm["chem"] += time.time() - t0
        for i in idx:
            stats = []
            for sp in specs:
                k = (smiles[i], (sp.adduct_class, sp.instr))
                if k not in tpl:
                    continue
                t, f = tpl[k]
                t0 = time.time()
                o = sl.observe(t, sp, tol)
                tm["observe"] += time.time() - t0
                if len(o.mz) == 0:
                    continue
                t0 = time.time()
                lq = model.null_logit(sl.null_matrix(t.Xchem[o.keep], o.Xacq))
                q = 1.0 / (1.0 + np.exp(-lq))
                p = 1.0 / (1.0 + np.exp(-(lq + f[o.keep])))
                tm["null"] += time.time() - t0
                t0 = time.time()
                st = ion_stats(o, p, q, sp)
                tm["score"] += time.time() - t0
                if st is not None:
                    stats.append(st)
            if stats:
                out[i] = [np.nanmean([d[n] for d in stats]) if any(np.isfinite(d[n]) for d in stats) else np.nan
                          for n in names]
    if timings is not None:
        timings.update(tm)
    index = pd.MultiIndex.from_arrays([pairs.molecule_id.to_numpy(), pairs.cand_key.to_numpy()],
                                      names=["molecule_id", "cand_key"])
    return pd.DataFrame(out, index=index, columns=names)
