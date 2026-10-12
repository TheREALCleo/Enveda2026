"""Loaders for the local sample built by features.tools.build_sample."""
from __future__ import annotations

import pandas as pd

from features.common.paths import SAMPLE_DIR, raw_dir


def load_queries() -> pd.DataFrame:
    """400 pseudo-molecules in the test.parquet schema (timsTOF, test adducts)."""
    return pd.read_parquet(SAMPLE_DIR / "queries.parquet")


def load_labels() -> pd.DataFrame:
    """Truth for the queries. Diagnostics only; feature code must not read it."""
    return pd.read_parquet(SAMPLE_DIR / "query_labels.parquet")


def load_candidates() -> pd.DataFrame:
    """Per query: truth plus training structures within 10 ppm. Has is_true."""
    return pd.read_parquet(SAMPLE_DIR / "candidates.parquet")


def load_library() -> pd.DataFrame:
    """Training rows (18 columns + row_id) without the query rows."""
    return pd.read_parquet(SAMPLE_DIR / "library.parquet")


def load_structures() -> pd.DataFrame:
    """Every training structure: stored key, SMILES, formula, mass, libraries."""
    return pd.read_parquet(SAMPLE_DIR / "structures.parquet")


def load_test_placeholder() -> pd.DataFrame:
    """Visible test.parquet. Interface checks only; never tune on it."""
    return pd.read_parquet(raw_dir() / "test.parquet")
