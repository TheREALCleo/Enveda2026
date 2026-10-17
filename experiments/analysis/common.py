"""Shared helpers for analysing a finished harness run (see experiments/ANALYSIS.md).

Every script in this directory reads a run's work directory (the `experiments/main` folder of the
laptop's output) and writes its tables under --out, which must be git-ignored: per-molecule tables
are derived competition data. Run them with the interpreter's isolated mode from any directory:

    python -I experiments/analysis/<script>.py --work data/run_20261015/experiments/main --out data/run_20261015/analysis

Isolated mode keeps an extracted archive's files off the import path; this module puts the
repository root on it instead.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FAMILIES = ("f1_qa", "f2_qc", "f3_cs", "f3_cf", "f4_pm", "f5_pl")
FAMILY_LABEL = {"f1_qa": "F1 acquisition", "f2_qc": "F2 fragment chemistry", "f3_cs": "F3 candidate descriptors",
                "f3_cf": "F3 in-silico fragmentation", "f4_pm": "F4 precursor and consistency",
                "f5_pl": "F5 library"}
PREFIX_FAMILY = {"qa_": "f1_qa", "qc_": "f2_qc", "cs_": "f3_cs", "cf_": "f3_cf", "pm_": "f4_pm", "pl_": "f5_pl",
                 "ae_": "f1_qa_v2", "cl_": "f2_qc_v2"}


class Work:
    """Stand-in for experiments.config.Paths: the loaders used here only read `.work`."""

    def __init__(self, work):
        self.work = Path(work)


def parser(description: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--work", required=True, help="the run's work directory (…/experiments/main)")
    ap.add_argument("--out", required=True, help="git-ignored directory for this analysis's tables")
    return ap


def family_of(name: str) -> str:
    return PREFIX_FAMILY[name[:3]]


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, default=_json_default), encoding="utf-8")


def _json_default(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    return str(v)


def load_meta(work: Path, out: Path) -> pd.DataFrame:
    """The META columns of every feature row, in chunk order (cached under --out)."""
    cache = out / "meta.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    from experiments.features import load_features
    meta, _, _ = load_features(Work(work), need_x=False)
    out.mkdir(parents=True, exist_ok=True)
    meta.to_parquet(cache, index=False)
    return meta


def load_columns(work: Path, names) -> np.ndarray:
    """float32 [rows, len(names)] for the named feature columns, in chunk order."""
    from experiments.features import load_features
    _, x, _ = load_features(Work(work), list(names))
    return x


def per_group_of(work: Path, name: str, meta: pd.DataFrame, seeds=None) -> pd.DataFrame:
    """experiments.evaluate.per_group for one experiment, restricted to the given seeds."""
    from experiments.evaluate import load_pred, per_group
    pred = load_pred(Work(work), name)
    if seeds is not None:
        keep = ["group_id", "cand_key", "fold"] + [f"s{s}" for s in seeds if f"s{s}" in pred.columns]
        pred = pred[keep]
    return per_group(meta, pred, 25)


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def __call__(self, msg: str) -> None:
        print(f"[{time.time() - self.t0:7.1f} s] {msg}", flush=True)
