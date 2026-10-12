"""Measure the evidence map on real carriers: weights and group membership. VALIDATION ONLY.

    python -m features.f4_pm.fit_weights            # writes validation_weights.csv, validation_map_groups.csv
                                                    # and measured_weights.py
    python -m features.f4_pm.fit_weights --compare  # also scores default against measured weights on the sample

This module reads labels. Nothing in compute.py imports it; compute.py sees only the generated,
pure-data measured_weights.py, through evmap.

Data: the case-control set described in features/f2_qc/validate_carriers.py (6,721
pseudo-molecules from all training structures, seed 20261010; per instrument class 1,200 random
controls plus carriers of the rare groups). The 223 pseudo-molecules whose structure is one of
the 400 sample queries are left out, so the sample diagnostics of the pm_ev_ features stay
out-of-sample with respect to these weights.

For an entry (detector d, producers P, secondary producers S), with "fires" = strength > 0 and
only molecules where d was observable:

  r_P     P(fires | the true structure has P)            all selected molecules of the class
  f_notP  P(fires | it does not have P)                  random controls only
  r_PS    P(fires | it has P or S)                       all selected molecules of the class
  f_none  P(fires | it has neither)                      random controls only

  w_agree    = ln(r_P / f_notP) / ln(100)      evidence that the structure has P when d fires
  w_conflict = ln(r_PS / f_none) / ln(100)     evidence against a structure with none of the groups

Rates carry a continuity correction (count + 0.5) / (n + 1), so a detector with no fire among
the controls stays finite. Weights are clipped to [FLOOR, 1]: likelihood ratio 100 or more gives
1, a ratio of 1 or less the floor. The log likelihood ratio is the weight under which
independent pieces of evidence add, which is what pm_ev_agree_total and pm_ev_conflict_total do.
Class: timsTOF when it has at least MIN_CARRIERS carriers of P, else the other high-resolution
instruments, else the entry keeps its default weights.

Form chosen on the sample (a tuning record, 2026-10-09; auc_isomer of agree_share / agree_total /
conflict_total with the first map): defaults 0.6649 / 0.6476 / 0.3911; this form 0.6673 / 0.6487 /
0.3906; attributable fraction 1 - 1/LR 0.6644 / 0.6457 / 0.3897; every weight 1.0 0.6624 / 0.6472 /
0.3895. The summaries barely depend on the weights.
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from features.common import sample
from features.common.paths import SAMPLE_DIR
from features.f4_pm import evmap

CACHE = SAMPLE_DIR / "cache_loose"
HERE = Path(__file__).resolve().parent
MIN_CARRIERS = 20        # carriers of the producers needed to measure an entry in a class
MIN_CONTROLS = 100       # random controls without the group
FLOOR = 0.05
LR_FULL = 100.0          # likelihood ratio that earns weight 1
SUMMARIES = ["pm_ev_agree_share", "pm_ev_agree_total", "pm_ev_conflict_total", "pm_ev_conflict_max",
             "pm_ev_n_agree", "pm_ev_n_conflict", "pm_ev_miss_total"]


def _load():
    census = pd.read_parquet(CACHE / "struct_census.parquet")
    mols = pd.read_parquet(CACHE / "carrier_molecules.parquet").set_index("molecule_id")
    mols = mols[~mols.in_sample]
    qc = pd.read_parquet(CACHE / "carrier_qc_base.parquet").reindex(mols.index)
    counts = census.reindex(mols.inchikey14.to_numpy())
    counts.index = mols.index
    return mols, qc, counts


def entry_states(key: str, counts: pd.DataFrame, entries=None):
    """(present, neutral) boolean arrays for the true structures, as compute._entry_state defines them."""
    ent = (entries or evmap.DEFAULT_ENTRIES)[key]
    cols = [f"cs_n_{p}" for p in ent.producers]
    cnt = counts[cols].min(axis=1) if ent.mode == "all" else counts[cols].sum(axis=1)
    present = (cnt >= ent.min_count).to_numpy()
    also = counts[[f"cs_n_{p}" for p in ent.also]].sum(axis=1).to_numpy() if ent.also else np.zeros(len(counts))
    neutral = ~present & (also >= ent.also_min)
    return present, neutral


def _rate(k, n):
    return (k + 0.5) / (n + 1.0)


def measure(entries=None) -> pd.DataFrame:
    """One row per (entry, instrument class) with the four rates and the weights they give."""
    entries = entries or evmap.DEFAULT_ENTRIES
    mols, qc, counts = _load()
    rows = []
    for key, ent in entries.items():
        x = qc["qc_" + key].to_numpy(dtype="float64")
        ok = np.isfinite(x)
        fire = np.where(ok, x, 0.0) > 0
        present, neutral = entry_states(key, counts, entries)
        best = None
        pair = []
        for cls in ("tims", "hr"):
            m = (mols.cls == cls).to_numpy() & ok
            ctl = m & mols.is_control.to_numpy()
            d = dict(key=key, cls=cls,
                     n_p=int((m & present).sum()), tp_p=int((m & present & fire).sum()),
                     n_notp=int((ctl & ~present).sum()), fp_notp=int((ctl & ~present & fire).sum()),
                     n_ps=int((m & (present | neutral)).sum()), tp_ps=int((m & (present | neutral) & fire).sum()),
                     n_none=int((ctl & ~present & ~neutral).sum()), fp_none=int((ctl & ~present & ~neutral & fire).sum()))
            d["usable"] = d["n_p"] >= MIN_CARRIERS and d["n_notp"] >= MIN_CONTROLS and d["n_none"] >= MIN_CONTROLS
            if d["usable"] and best is None:
                best = cls
            pair.append(d)
        for d in pair:
            d["chosen"] = d["cls"] == best
        rows += pair
    t = pd.DataFrame(rows)
    with np.errstate(divide="ignore", invalid="ignore"):
        t["r_p"], t["f_notp"] = t.tp_p / t.n_p, t.fp_notp / t.n_notp
        t["r_ps"], t["f_none"] = t.tp_ps / t.n_ps, t.fp_none / t.n_none
    t["lr_agree"] = _rate(t.tp_p, t.n_p) / _rate(t.fp_notp, t.n_notp)
    t["lr_conflict"] = _rate(t.tp_ps, t.n_ps) / _rate(t.fp_none, t.n_none)
    t["w_agree"] = (np.log(t.lr_agree) / np.log(LR_FULL)).clip(FLOOR, 1.0).round(2)
    t["w_conflict"] = (np.log(t.lr_conflict) / np.log(LR_FULL)).clip(FLOOR, 1.0).round(2)
    t["w_agree_default"] = t.key.map(lambda k: entries[k].w_agree)
    t["w_conflict_default"] = t.key.map(lambda k: entries[k].w_conflict)
    return t


def group_audit(entries=None) -> pd.DataFrame:
    """Fire rate of each detector for carriers of each listed group taken alone.

    'alone' = the group present and no other group of the entry; 'none' = random controls with none
    of the entry's groups. lr_alone is the continuity-corrected ratio of the two. A group nested in
    another group of the entry (hexoside_o inside sugar_any) has no carriers 'alone'.
    """
    entries = entries or evmap.DEFAULT_ENTRIES
    mols, qc, counts = _load()
    rows = []
    for key, ent in entries.items():
        x = qc["qc_" + key].to_numpy(dtype="float64")
        ok = np.isfinite(x)
        fire = np.where(ok, x, 0.0) > 0
        groups = list(ent.producers) + list(ent.also)
        has = {g: (counts[f"cs_n_{g}"] > 0).to_numpy() for g in groups}
        anyg = np.any(np.vstack(list(has.values())), axis=0)
        for cls in ("tims", "hr"):
            m = (mols.cls == cls).to_numpy() & ok
            ctl = m & mols.is_control.to_numpy() & ~anyg
            for g in groups:
                others = [has[h] for h in groups if h != g]
                alone = m & has[g] & ~(np.any(np.vstack(others), axis=0) if others else np.zeros(len(x), bool))
                rows.append(dict(key=key, cls=cls, group=g, role="producer" if g in ent.producers else "secondary",
                                 n_with_group=int((m & has[g]).sum()), fires_with_group=int((m & has[g] & fire).sum()),
                                 n_alone=int(alone.sum()), fires_alone=int((alone & fire).sum()),
                                 n_none=int(ctl.sum()), fires_none=int((ctl & fire).sum())))
    t = pd.DataFrame(rows)
    t["rate_alone"] = (t.fires_alone / t.n_alone.where(t.n_alone > 0)).round(4)
    t["rate_none"] = (t.fires_none / t.n_none.where(t.n_none > 0)).round(4)
    t["lr_alone"] = (_rate(t.fires_alone, t.n_alone) / _rate(t.fires_none, t.n_none)).where(t.n_alone > 0).round(2)
    return t


def write_measured(t: pd.DataFrame, path: Path) -> None:
    ch = t[t.chosen]
    lines = ['"""Generated by features.f4_pm.fit_weights. Do not edit.',
             "",
             "Evidence-map weights measured on real carriers: key -> (w_agree, w_conflict, class, carriers of the",
             "producers in that class). w = ln(likelihood ratio) / ln(100), clipped to [0.05, 1]; definitions in the",
             "fit_weights.py docstring. An entry that is not listed had fewer than 20 carriers in both instrument",
             "classes and keeps its default weights (evmap.DEFAULT_ENTRIES).",
             '"""',
             "WEIGHTS = {"]
    for r in ch.itertuples():
        lines.append(f"    {r.key!r}: ({r.w_agree}, {r.w_conflict}, {r.cls!r}, {r.n_p}),")
    lines.append("}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def sample_inputs():
    from features.f2_qc import compute as f2
    from features.f4_pm.diagnose_f4 import CACHE as F4_CACHE
    q, cands = sample.load_queries(), sample.load_candidates()
    return q, cands, f2.compute(q), pd.read_parquet(F4_CACHE / "cs_real.parquet")


def score(entries: dict, cands, qc, cs, columns=SUMMARIES) -> pd.DataFrame:
    """Sample diagnostics of the evidence columns with `entries` in place of the live map."""
    from features.f4_pm import compute as C
    from features.f4_pm.diagnose_f4 import extra_report
    from features.tools import diagnose
    saved = dict(C.ENTRIES)
    try:
        C.ENTRIES.clear()
        C.ENTRIES.update(entries)
        pairs = cands[["molecule_id", "cand_key"]]
        qcf = C._by_key(qc, "molecule_id", pairs.molecule_id.to_numpy())
        csf = C._by_key(cs, "cand_key", pairs.cand_key.to_numpy())
        out = C._evidence_features(qcf, csf, len(pairs), C.DEFAULT_PARAMS)
    finally:
        C.ENTRIES.clear()
        C.ENTRIES.update(saved)
    table = pd.DataFrame({c: out[c] for c in columns}, index=pd.MultiIndex.from_frame(pairs)).astype("float32")
    return diagnose.pair_report(table, cands).join(extra_report(table, cands))


def with_weights(entries: dict, t: pd.DataFrame) -> dict:
    w = {r.key: (float(r.w_agree), float(r.w_conflict)) for r in t[t.chosen].itertuples()}
    return {k: (replace(e, w_agree=w[k][0], w_conflict=w[k][1]) if k in w else e) for k, e in entries.items()}


def main(argv):
    t = measure()
    keep = ["key", "cls", "chosen", "usable", "n_p", "tp_p", "r_p", "n_notp", "fp_notp", "f_notp", "n_ps", "tp_ps", "r_ps",
            "n_none", "fp_none", "f_none", "lr_agree", "lr_conflict", "w_agree", "w_conflict",
            "w_agree_default", "w_conflict_default"]
    out = t[keep].copy()
    for c in ("r_p", "f_notp", "r_ps", "f_none"):
        out[c] = out[c].round(4)
    for c in ("lr_agree", "lr_conflict"):
        out[c] = out[c].round(2)
    out.to_csv(HERE / "validation_weights.csv", index=False)
    group_audit().to_csv(HERE / "validation_map_groups.csv", index=False)
    write_measured(t, HERE / "measured_weights.py")
    pd.set_option("display.width", 250, "display.max_rows", 400)
    ch = out[out.chosen]
    print(ch[["key", "cls", "n_p", "r_p", "f_notp", "r_ps", "f_none", "w_agree", "w_agree_default", "w_conflict",
              "w_conflict_default"]].to_string(index=False))
    print(f"{len(ch)} of {len(evmap.DEFAULT_ENTRIES)} entries measured; "
          f"{int((ch.cls == 'tims').sum())} on timsTOF, {int((ch.cls == 'hr').sum())} on other instruments")
    if "--compare" in argv:
        q, cands, qc, cs = sample_inputs()
        cols = ["auc_all", "auc_isomer", "n_var", "auc_var_iso", "auc_formula"]
        base = score(dict(evmap.DEFAULT_ENTRIES), cands, qc, cs)
        meas = score(with_weights(dict(evmap.DEFAULT_ENTRIES), t), cands, qc, cs)
        print("\ndefault weights\n", base[cols].round(4).to_string())
        print("\nmeasured weights\n", meas[cols].round(4).to_string())
        print("\nmeasured - default\n", (meas[cols] - base[cols]).round(4).to_string())


if __name__ == "__main__":
    main(sys.argv[1:])
