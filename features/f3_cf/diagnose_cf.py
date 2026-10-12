"""Sample diagnostics for F3-cf; regenerates features/f3_cf/measured.py.

    python -m features.f3_cf.diagnose_cf                 # pair_report overall and by query source, cost, redundancy
    python -m features.f3_cf.diagnose_cf --variants      # also: tolerance, hydrogen-shift and bond-count variants
    python -m features.f3_cf.diagnose_cf --errors        # also: mass error of the true structure's matches

Needs the local sample (features.common.sample). Deterministic. Tables go to
data/fe_sample/cache_f3/. The numbers are within-molecule AUCs against decoys
drawn from training structures; they are not MRR@25.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
from rdkit import Chem

from features.common import chem, sample
from features.common.paths import SAMPLE_DIR
from features.f3_cf import compute as cf
from features.tools import diagnose

CACHE = SAMPLE_DIR / "cache_f3"
SOURCES = (("enveda-np-examples", "np"), ("enveda-180", "e180"))
SIZE_BINS = ((0, 20), (20, 30), (30, 45), (45, 200))


def by_source(table, cands, labels) -> dict:
    src = labels.set_index("molecule_id").source_lib
    out = {}
    for name, tag in SOURCES:
        mids = set(src[src == name].index)
        out[tag] = diagnose.pair_report(table[table.index.get_level_values(0).isin(mids)],
                                        cands[cands.molecule_id.isin(mids)])
    return out


def variants(q, pairs, cands, labels) -> pd.DataFrame:
    """auc_isomer of a few columns when the matching constants change (sample tuning record)."""
    keys = ["cf_exp_int_d1", "cf_exp_int_d2", "cf_sc_metfrag", "cf_sc_parsimony", "cf_top_3", "cf_exp_idf",
            "cf_ce_depth_concord", "cf_dep_nbonds_mean", "cf_h_radical_share"]
    grid = {"10ppm/3mDa H2 nb4 (default)": (10, 0.003, 2, 4), "5ppm/2mDa": (5, 0.002, 2, 4),
            "20ppm/5mDa": (20, 0.005, 2, 4), "H1": (10, 0.003, 1, 4), "nb<=3": (10, 0.003, 2, 3),
            "nb<=2": (10, 0.003, 2, 2)}
    res = {}
    h0, nb0 = cf.H_MAX, cf.MAX_NB
    try:
        for name, (ppm, ab, h, nb) in grid.items():
            cf.H_MAX, cf.MAX_NB = h, nb
            tab = cf.compute(q, pairs, tol=chem.MassTol(fragment_ppm=ppm, fragment_abs=ab), names=keys)
            res[name] = diagnose.pair_report(tab, cands).auc_isomer
            for tag, rep in by_source(tab, cands, labels).items():
                res[f"{name} [{tag}]"] = rep.auc_isomer
    finally:
        cf.H_MAX, cf.MAX_NB = h0, nb0
    return pd.DataFrame(res)


def truth_errors(q, cands) -> None:
    truth = cands[cands.is_true].set_index("molecule_id").smiles
    errs, ints = [], []
    for mid, sub in q.groupby("molecule_id", sort=False):
        frag = cf.fragments_for(truth.get(mid))
        if frag is None:
            continue
        for sp in cf.prepare(sub, chem.DEFAULT_TOL):
            m = cf.explain(frag, sp)
            errs.append(m.best_err[m.d1])
            ints.append(sp.inten[m.d1])
    e, i = np.concatenate(errs), np.concatenate(ints)
    for label, mask in (("all depth-1 matches of the truth", np.ones(len(e), dtype=bool)), ("peaks >= 10%", i >= 0.1)):
        x = e[mask]
        print(f"{label}: n={len(x)} median {np.median(x):+.2f} ppm, MAD {np.median(np.abs(x - np.median(x))):.2f}, "
              f"5th-95th {np.percentile(x, 5):+.1f} to {np.percentile(x, 95):+.1f}, within 5 ppm {np.mean(np.abs(x) <= 5):.3f}")


def main(argv) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    q, cands, labels = sample.load_queries(), sample.load_candidates(), sample.load_labels()
    pairs = cands[["molecule_id", "cand_key", "smiles"]]
    t0 = time.time()
    tab = cf.compute(q, pairs, names=cf.ALL_NAMES)
    per = 1000 * (time.time() - t0) / len(pairs)
    print(f"{len(pairs)} pairs, {per:.2f} ms per pair")
    tab.to_parquet(CACHE / "cf_table.parquet")
    rep = diagnose.pair_report(tab, cands)
    src = by_source(tab, cands, labels)
    out = diagnose.basic_stats(tab)[["coverage", "mean", "std"]].join(
        rep[["auc_all", "auc_isomer", "n_isomer_molecules", "top1"]])
    for tag, r in src.items():
        out[f"auc_isomer_{tag}"] = r.auc_isomer
        out[f"n_{tag}"] = r.n_isomer_molecules
    out.to_csv(CACHE / "cf_report.csv")
    pd.set_option("display.width", 230, "display.max_rows", 500)
    print(out.round(3).to_string())
    red = diagnose.redundancy(tab[cf.FEATURE_NAMES], 0.97)
    print("pairs of returned columns with |Spearman| >= 0.97:")
    print(red.round(3).to_string() if len(red) else "  none")
    heavy = cands.smiles.map(lambda s: Chem.MolFromSmiles(s).GetNumHeavyAtoms())
    cost = {}
    for lo, hi in SIZE_BINS:
        sub = pairs[(heavy >= lo) & (heavy < hi)].head(1500)
        if len(sub):
            t0 = time.time()
            cf.compute(q[q.molecule_id.isin(sub.molecule_id)], sub)
            cost[f"{lo}-{hi}"] = round(1000 * (time.time() - t0) / len(sub), 2)
    print("ms per pair by candidate heavy atoms:", cost)
    if "--variants" in argv:
        v = variants(q, pairs, cands, labels)
        v.to_csv(CACHE / "cf_variants.csv")
        print(v.round(3).to_string())
    if "--errors" in argv:
        truth_errors(q, cands)

    lines = ['"""Numbers measured on the local sample for every cf_ column. Generated by diagnose_cf.py; do not edit.',
             "",
             f"data/fe_sample (build seed 20261009): {len(pairs):,} (molecule, candidate) pairs of {cands.molecule_id.nunique()}",
             f"pseudo-molecules, {len(q):,} timsTOF spectra, MassTol defaults (10 ppm, 0.003 Da floor), no random numbers.",
             "auc_isomer: mean within-molecule AUC of the truth against same-formula decoys (pair_report), overall and",
             "for the enveda-np-examples and enveda-180 queries apart. top1: share of molecules whose truth is strictly",
             "best. Decoys are training structures only, so these are not MRR@25.",
             f"Cost: {per:.2f} ms per pair for the whole family; by candidate heavy atoms {cost}.",
             '"""',
             "NAN = float('nan')",
             "MEASURED = {"]
    f = lambda v: "NAN" if v != v else f"{v:.3f}"
    for name, r in out.iterrows():
        lines.append(f'    "{name}": dict(coverage={r.coverage:.3f}, auc_all={f(r.auc_all)}, auc_isomer={f(r.auc_isomer)}, '
                     f'n_isomer={int(r.n_isomer_molecules)}, top1={f(r.top1)}, auc_isomer_np={f(r.auc_isomer_np)}, '
                     f'n_np={int(r.n_np)}, auc_isomer_e180={f(r.auc_isomer_e180)}, n_e180={int(r.n_e180)}),')
    lines.append("}")
    (SAMPLE_DIR.parents[1] / "features" / "f3_cf" / "measured.py").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main(sys.argv[1:])
