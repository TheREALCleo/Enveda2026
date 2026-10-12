"""Within-query views of pair features.

Public rankers triple their feature count by appending a z-score and a
percentile of every column inside each molecule's candidate list. Those views
are mechanical, so they live here once and are not ledger features. A family
never declares 'rank of X' or 'gap of X to best' as its own feature.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def relativize(pairs: pd.DataFrame, columns, group: str = "molecule_id") -> pd.DataFrame:
    """Return <col>__z, <col>__pct and <col>__gap for each column, per group.

    z is clipped to +-8; pct is the average-rank percentile in [0, 1] (1 = largest);
    gap is the value minus the group's maximum. NaNs stay NaN and are ignored
    by the group statistics.
    """
    g = pairs.index.get_level_values(group) if group in pairs.index.names else pairs[group]
    out = {}
    for col in columns:
        x = pairs[col].astype("float64")
        grp = x.groupby(g, sort=False)
        sd = grp.transform("std").replace(0.0, np.nan)
        out[f"{col}__z"] = ((x - grp.transform("mean")) / sd).clip(-8, 8).fillna(0.0).where(x.notna())
        out[f"{col}__pct"] = grp.rank(method="average", pct=True)
        out[f"{col}__gap"] = x - grp.transform("max")
    return pd.DataFrame(out, index=pairs.index).astype("float32")
