"""python -m experiments <stage> [options]

Stages, in the order to run them (each has --help; settings are documented in experiments/default.yaml):

    doctor     check versions (RDKit 2026.03.3 exactly), data hashes, disk, memory, GPU; write env.json
    keys       official metric key for every training structure
    split      query pseudo-molecules, structure-disjoint folds, final holdout
    pools      candidate index (PubChem, COCONUT) and one label-free pool per molecule
    library    F5 Library and F3 prior tables over all of train.parquet
    features   the 426 features per (molecule, regime, candidate), resumable
    train      cross-fitted ranker; --model lgb / hgb for the cross-checks; --final for the holdout
    evaluate   MRR@25 tables with intervals, model comparisons, class blends
    ablate     feature sets: --list-sets, --plan, --quick
    report     CSV tables and report.html
    smoke      all of the above at toy scale, with end-to-end checks; run this first

The stages that fan out over processes (keys, pools, library, features) set one numeric thread per
process before numpy is imported; the training stages leave the thread count to the model libraries.
"""
from __future__ import annotations

import importlib
import os
import sys

STAGES = ("doctor", "keys", "split", "pools", "library", "features", "train", "evaluate", "ablate", "report", "smoke")
SINGLE_THREADED = ("keys", "split", "pools", "library", "features")
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in STAGES:
        print(__doc__)
        return 0 if argv and argv[0] in ("-h", "--help") else (2 if argv else 0)
    stage = argv[0]
    if stage in SINGLE_THREADED:
        for var in THREAD_VARS:          # before numpy, scipy or RDKit load; worker processes inherit it
            os.environ[var] = "1"
    module = importlib.import_module(f"experiments.{stage}")
    return int(module.main(argv[1:]) or 0)


if __name__ == "__main__":
    sys.exit(main())
