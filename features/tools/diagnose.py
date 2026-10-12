"""Cheap, comparable diagnostics for a feature table on the local sample.

These are sanity numbers from 400 pseudo-molecules with decoys drawn from
training structures only. They are not MRR@25 and say nothing certain about
the hidden test; they exist to catch dead, constant, duplicated or
wrong-signed features before the expensive runs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, rankdata


def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    ranks = rankdata(np.concatenate([pos, neg]))
    return (ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def basic_stats(table: pd.DataFrame) -> pd.DataFrame:
    """Coverage, spread and tails per column."""
    rows = []
    for col in table.columns:
        x = table[col].to_numpy(dtype="float64")
        ok = np.isfinite(x)
        v = x[ok]
        rows.append(dict(
            feature=col, coverage=ok.mean(), n_unique=len(np.unique(v)),
            frac_zero=float((v == 0).mean()) if len(v) else np.nan,
            mean=v.mean() if len(v) else np.nan, std=v.std() if len(v) else np.nan,
            p01=np.quantile(v, 0.01) if len(v) else np.nan,
            p50=np.quantile(v, 0.50) if len(v) else np.nan,
            p99=np.quantile(v, 0.99) if len(v) else np.nan,
            n_inf=int(np.isinf(x).sum())))
    return pd.DataFrame(rows).set_index("feature")


def source_shift(table: pd.DataFrame, labels: pd.DataFrame) -> pd.Series:
    """KS statistic between natural-product and Enveda-180 queries, per column.

    A large value marks a feature whose distribution depends on the chemistry
    or acquisition batch; read it before trusting the feature on the hidden test.
    """
    src = labels.set_index("molecule_id").source_lib.reindex(table.index)
    a, b = table[src.eq("enveda-np-examples").to_numpy()], table[src.eq("enveda-180").to_numpy()]
    out = {}
    for col in table.columns:
        x, y = a[col].dropna(), b[col].dropna()
        out[col] = ks_2samp(x, y).statistic if len(x) > 5 and len(y) > 5 else np.nan
    return pd.Series(out, name="ks_np_vs_e180")


def pair_report(table: pd.DataFrame, candidates: pd.DataFrame) -> pd.DataFrame:
    """Per column: mean within-molecule AUC of truth against decoys.

    table is indexed by (molecule_id, cand_key). auc_all uses every decoy,
    auc_isomer only decoys with the true formula (the hard case). An AUC under
    0.5 means lower is better; 0.5 means no signal on this sample. top1 is the
    share of molecules whose truth is strictly best in the better direction.
    """
    meta = candidates.drop_duplicates(["molecule_id", "cand_key"]).set_index(["molecule_id", "cand_key"])
    joined = table.join(meta[["is_true", "same_formula"]], how="inner")
    rows = []
    for col in table.columns:
        auc_all, auc_iso, top1, n = [], [], [], 0
        for _, g in joined.groupby(level="molecule_id", sort=False):
            x = g[col].to_numpy(dtype="float64")
            ok = np.isfinite(x)
            t = g.is_true.to_numpy() & ok
            if not t.any():
                continue
            d_all = ok & ~g.is_true.to_numpy()
            d_iso = d_all & g.same_formula.to_numpy()
            if d_all.any():
                auc_all.append(_auc(x[t], x[d_all]))
                top1.append((x[t].max() > x[d_all].max(), x[t].min() < x[d_all].min()))
                n += 1
            if d_iso.any():
                auc_iso.append(_auc(x[t], x[d_iso]))
        a = float(np.mean(auc_all)) if auc_all else np.nan
        hi, lo = (np.mean(top1, axis=0) if top1 else (np.nan, np.nan))
        rows.append(dict(feature=col, n_molecules=n, auc_all=a,
                         auc_isomer=float(np.mean(auc_iso)) if auc_iso else np.nan,
                         n_isomer_molecules=len(auc_iso),
                         top1=float(hi if (a >= 0.5 or np.isnan(a)) else lo)))
    return pd.DataFrame(rows).set_index("feature")


def redundancy(table: pd.DataFrame, threshold: float = 0.97, min_overlap: int = 30) -> pd.DataFrame:
    """Column pairs whose absolute Spearman correlation reaches the threshold.

    Pairs with fewer than min_overlap rows where both are present are skipped:
    two sparse columns can correlate perfectly on a dozen shared rows by chance.
    """
    corr = table.corr(method="spearman", min_periods=min_overlap).abs()
    cols = corr.columns
    out = [(cols[i], cols[j], corr.iat[i, j]) for i in range(len(cols))
           for j in range(i + 1, len(cols)) if corr.iat[i, j] >= threshold]
    return pd.DataFrame(out, columns=["a", "b", "abs_spearman"]).sort_values("abs_spearman", ascending=False)
