"""f1_qa_v2 (`ae_`): acquisition-conditioned cleavage evidence for each (molecule, candidate) pair.

    from features.f1_qa_v2.compute import compute, FEATURE_NAMES
    from features.f1_qa_v2.tables import Tables
    tables = Tables.load(dir); survival = json.load(open(dir / "survival.json"))
    frame = compute(spectra, pairs, tables, survival, hidden={group_id: truth_key})

spectra: test schema (molecule_id, ms2_mzs, ms2_normalized_intensities, precursor_mz, adduct, ionization_mode,
collision_energy_ev). pairs: molecule_id, cand_key, smiles. Returns float32 indexed by (molecule_id, cand_key),
one row per row of `pairs`, columns FEATURE_NAMES (plus EXTRA_NAMES with extra=True).

Per used spectrum s (observe.prepare) with condition k(s), and per event e of the candidate (events.py):
    o_e        outcome of e in s: 0 absent, 1 weak (< 10% of base peak), 2 strong
    pt_e, pd_e outcome probabilities from the true and decoy tables at k(s), with the candidate itself and the
               group's hidden structure (the truth, in a labelled evaluation) removed (tables.py)
    LLR_e      log pt_e[o_e] - log pd_e[o_e]
Features (means over used spectra unless stated):
    ae_llr          sum_e LLR_e: evidence for "this candidate" against "a wrong isomer of the same formula"
    ae_llr_hit      the same sum over events seen (o_e > 0)
    ae_llr_miss     the same sum over events not seen (o_e = 0): penalty for labile bonds whose pieces are absent
    ae_lab_top_int  intensity (relative to base peak, 0 if absent) of the pieces of the candidate's most labile
                    event at k(s) (largest 1 - pt_e[0]; ties averaged)
Diagnostics (extra=True; dropped after design data, STATUS.md):
    ae_x_llr_min    the smallest per-spectrum sum_e LLR_e (consistency across energies, adducts, polarities)
    ae_x_surv_absz  |z| of the precursor survival: z = (logit(survival) - a_k - b_k log1p(L) - c_k log(m/300)) / sd_k,
                    L = sum_e (1 - pt_e[0]) the candidate's expected number of observed cleavages at k(s)
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from features.common.chem import DEFAULT_TOL, MassTol
from features.f1_qa_v2 import events as evm
from features.f1_qa_v2 import observe as obs
from features.f1_qa_v2.tables import Tables

FEATURE_NAMES = ["ae_llr", "ae_llr_hit", "ae_llr_miss", "ae_lab_top_int"]
# Diagnostics only (tried on design data and dropped, see STATUS.md); returned with extra=True.
EXTRA_NAMES = ["ae_x_llr_min", "ae_x_surv_absz", "ae_x_llr_per_event", "ae_x_n_events", "ae_x_lab", "ae_x_surv_z",
               "ae_x_llr_bin", "ae_x_llr_max"]


def _logit(s: float) -> float:
    s = min(max(s, 0.01), 0.99)
    return math.log(s / (1 - s))


class Scorer:
    """Caches candidate events and table ids across molecules (one per worker)."""

    def __init__(self, tables: Tables, survival: dict | None, tol: MassTol = DEFAULT_TOL, cache_size: int = 50000):
        self.t = tables
        self.tol = tol
        self.surv = {}
        if survival:
            for k, (coef, sd, _n) in survival["per_cond"].items():
                self.surv[int(k)] = (np.asarray(coef, dtype=np.float64), float(sd))
        self.cache: dict = {}
        self.cache_size = cache_size

    def candidate(self, key: str, smiles: str):
        """(events, table ids) of a candidate, cached by SMILES: one metric key can arrive drawn two ways, and the
        result must not depend on which drawing a worker met first."""
        c = self.cache.get(smiles)
        if c is None:
            ev = evm.events_of_smiles(smiles)
            ids = self.t.ids(ev.fine, ev.coarse) if ev is not None and ev.n else None
            if len(self.cache) >= self.cache_size:
                self.cache.clear()
            c = self.cache[smiles] = (ev, ids)
        return c

    def pair(self, specs, key: str, smiles: str, hidden: str | None, extra: bool = False) -> dict:
        names = FEATURE_NAMES + (EXTRA_NAMES if extra else [])
        out = {n: np.nan for n in names}
        ev, ids = self.candidate(key, smiles)
        if ev is None or ev.n == 0 or not specs:
            return out
        f, c = ids
        hide = (key,) if not hidden or hidden == key else (key, hidden)
        llr, hit, miss, toplab, absz, zs, lab, binl = [], [], [], [], [], [], [], []
        probs_cache = {}
        for sp in specs:
            oc, inten = obs.outcomes(ev, sp, self.tol)
            pr = probs_cache.get(sp.cond)
            if pr is None:
                pr = probs_cache[sp.cond] = self.t.lookup(f, c, sp.cond, hide)
            pt, pd_ = pr["true"], pr["decoy"]
            r = np.arange(ev.n)
            le = np.log(pt[r, oc]) - np.log(pd_[r, oc])
            seen = oc > 0
            llr.append(float(le.sum()))
            hit.append(float(le[seen].sum()))
            miss.append(float(le[~seen].sum()))
            # binary version: seen at any intensity against not seen
            pts, pds = 1 - pt[:, 0], 1 - pd_[:, 0]
            binl.append(float(np.where(seen, np.log(pts / pds), np.log(pt[:, 0] / pd_[:, 0])).sum()))
            labile = 1.0 - pt[:, 0]
            top = labile >= labile.max() - 1e-12
            toplab.append(float(inten[top].mean()))
            L = float(labile.sum())
            lab.append(L)
            if sp.cond in self.surv and math.isfinite(sp.survival):
                coef, sd = self.surv[sp.cond]
                pred = coef[0] + coef[1] * math.log1p(L) + coef[2] * math.log(sp.precursor / 300.0)
                z = (_logit(sp.survival) - pred) / max(sd, 1e-6)
                zs.append(z)
                absz.append(abs(z))
        out["ae_llr"] = float(np.mean(llr))
        out["ae_llr_hit"] = float(np.mean(hit))
        out["ae_llr_miss"] = float(np.mean(miss))
        out["ae_lab_top_int"] = float(np.mean(toplab))
        if extra:
            out["ae_x_llr_min"] = float(np.min(llr))
            out["ae_x_surv_absz"] = float(np.mean(absz)) if absz else np.nan
            out["ae_x_llr_per_event"] = float(np.mean(llr)) / ev.n
            out["ae_x_n_events"] = float(ev.n)
            out["ae_x_lab"] = float(np.mean(lab))
            out["ae_x_surv_z"] = float(np.mean(zs)) if zs else np.nan
            out["ae_x_llr_bin"] = float(np.mean(binl))
            out["ae_x_llr_max"] = float(np.max(llr))
        return out


def compute(spectra: pd.DataFrame, pairs: pd.DataFrame, tables: Tables, survival: dict | None,
            hidden: dict | None = None, tol: MassTol = DEFAULT_TOL, scorer: Scorer | None = None,
            extra: bool = False) -> pd.DataFrame:
    """Feature frame for `pairs`; `hidden` maps molecule_id -> a structure key removed from the tables for that
    molecule's candidates (the true structure in a labelled evaluation; None at inference)."""
    scorer = scorer or Scorer(tables, survival, tol)
    hidden = hidden or {}
    names = FEATURE_NAMES + (EXTRA_NAMES if extra else [])
    by_mol = {m: obs.prepare(sub, tol) for m, sub in spectra.groupby("molecule_id", sort=False)}
    rows = []
    for mid, key, smi in zip(pairs.molecule_id.to_numpy(), pairs.cand_key.to_numpy(), pairs.smiles.to_numpy()):
        rows.append(scorer.pair(by_mol.get(mid, []), str(key), smi, hidden.get(mid), extra))
    frame = pd.DataFrame(rows, columns=names).astype(np.float32)
    frame.index = pd.MultiIndex.from_arrays([pairs.molecule_id.to_numpy(), pairs.cand_key.to_numpy()],
                                            names=["molecule_id", "cand_key"])
    return frame
