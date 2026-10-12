"""Sample diagnostics for F5 in three leakage regimes.

    python -m features.f5_pl.diagnose_f5 [--regimes c1,c1s,c2] [--limit N]

  c1   class-1 style as the sample was built: nothing extra hidden.
  c1s  class-1 strict: the truth's rows from the query's own source library are hidden
       (in the sample 95 enveda-180 truths keep same-batch dimer rows otherwise).
  c2   class-2 style: every library row of the true structure hidden, by metric key.

Writes to data/fe_sample/cache_f5/ (git-ignored): X_<regime>.parquet with every
feature including dropped ones, diag_<regime>.csv (basic_stats + pair_report),
redundancy_<regime>.csv, hits_<regime>.json, and diag_live.csv: one row per live
feature with coverage and auc_all / auc_isomer in each regime. These are sanity
numbers on 400 pseudo-molecules, not MRR@25. Labels are read here and nowhere in
compute.py.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from features.common import sample
from features.f5_pl import compute as C
from features.f5_pl.build_cache import CACHE_DIR, load_sample_library
from features.tools import diagnose

REGIMES = ("c1", "c1s", "c2")


def exclusion(labels: pd.DataFrame, regime: str):
    if regime == "c1":
        return None
    if regime == "c1s":
        return {r.molecule_id: [(r.metric_key, r.source_lib)] for r in labels.itertuples()}
    if regime == "c2":
        return {r.molecule_id: [r.metric_key] for r in labels.itertuples()}
    raise ValueError(regime)


def hit_summary(X: pd.DataFrame, cands: pd.DataFrame, level: float = 0.9) -> dict:
    """Plain description of the top library hit per molecule (weighted entropy, F5 peaks, 10 ppm window)."""
    meta = cands.set_index(["molecule_id", "cand_key"]).is_true
    df = X[["pl_own_entw_max", "pl_hit_best_any"]].join(meta)
    out = dict(molecules=0, with_hit=0, truth_has_reference=0, top_is_truth=0, top_is_wrong=0,
               accepted=0, accepted_truth=0, accepted_wrong=0, level=level)
    for _, g in df.groupby(level="molecule_id", sort=False):
        out["molecules"] += 1
        own = g.pl_own_entw_max.to_numpy(dtype=float)
        truth = g.is_true.to_numpy()
        best_any = float(g.pl_hit_best_any.iloc[0])
        out["truth_has_reference"] += int(np.isfinite(own[truth]).any())
        if not np.isfinite(best_any):
            continue
        out["with_hit"] += 1
        top = np.nanmax(own) if np.isfinite(own).any() else -np.inf
        # the top structure is a candidate unless a non-candidate library structure scores higher
        winners = np.isfinite(own) & (own >= top - 1e-9) & (top >= best_any - 1e-6)
        is_truth = bool(winners.any() and truth[winners].all())
        out["top_is_truth"] += int(is_truth)
        out["top_is_wrong"] += int(not is_truth)
        if best_any >= level:
            out["accepted"] += 1
            out["accepted_truth"] += int(is_truth)
            out["accepted_wrong"] += int(not is_truth)
    return out


def live_table() -> pd.DataFrame:
    """Merge the per-regime tables for the live features (those compute() returns by default)."""
    from features.f5_pl.specs import SPECS
    rows = []
    diag = {r: pd.read_csv(CACHE_DIR / f"diag_{r}.csv", index_col=0) for r in REGIMES
            if (CACHE_DIR / f"diag_{r}.csv").exists()}
    for spec in SPECS:
        if spec.status == "dropped":
            continue
        row = dict(feature=spec.name, group=spec.group, cost=spec.cost)
        for r, d in diag.items():
            row.update({f"coverage_{r}": d.coverage[spec.name], f"n_mol_{r}": d.n_molecules[spec.name],
                        f"auc_all_{r}": d.auc_all[spec.name], f"auc_isomer_{r}": d.auc_isomer[spec.name],
                        f"top1_{r}": d.top1[spec.name]})
        rows.append(row)
    return pd.DataFrame(rows).round(4)


def main(argv) -> int:
    regimes = argv[argv.index("--regimes") + 1].split(",") if "--regimes" in argv else list(REGIMES)
    limit = int(argv[argv.index("--limit") + 1]) if "--limit" in argv else None
    lib = load_sample_library()
    queries, cands, labels = sample.load_queries(), sample.load_candidates(), sample.load_labels()
    if limit:
        keep = labels.molecule_id.head(limit // 2).tolist() + labels.molecule_id.tail(limit - limit // 2).tolist()
        queries, cands = queries[queries.molecule_id.isin(keep)], cands[cands.molecule_id.isin(keep)]
        labels = labels[labels.molecule_id.isin(keep)]
    pairs = cands[["molecule_id", "cand_key", "smiles"]].reset_index(drop=True)
    t0 = time.time()
    desc = C.describe_candidates(pairs.smiles.tolist())
    t_desc = time.time() - t0
    print(f"candidate descriptors: {len(desc['index'])} structures, {t_desc:.1f} s")
    for regime in regimes:
        t0 = time.time()
        X = C.compute(queries, pairs, lib, exclude=exclusion(labels, regime), all_features=True, cand_desc=desc)
        dt = time.time() - t0
        X.to_parquet(CACHE_DIR / f"X_{regime}.parquet")
        stats = diagnose.basic_stats(X)
        rep = diagnose.pair_report(X, cands)
        stats.join(rep).to_csv(CACHE_DIR / f"diag_{regime}.csv")
        diagnose.redundancy(X).to_csv(CACHE_DIR / f"redundancy_{regime}.csv", index=False)
        hits = hit_summary(X, cands)
        hits.update(regime=regime, pairs=len(pairs), seconds=round(dt, 1),
                    ms_per_pair=round(1e3 * (dt + t_desc) / len(pairs), 2),
                    ms_per_molecule=round(1e3 * (dt + t_desc) / labels.shape[0], 1))
        (CACHE_DIR / f"hits_{regime}.json").write_text(json.dumps(hits, indent=1))
        print(json.dumps(hits))
    live_table().to_csv(CACHE_DIR / "diag_live.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
