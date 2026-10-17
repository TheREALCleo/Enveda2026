"""Set the ae_ prototype features beside existing pair features on the same class-2 pools.

    python -I features/f1_qa_v2/compare_existing.py --work <run> --proto <dir>/proto_<tag>.parquet --out <dir> \
        [--cols cf_exp_int_d1,cf_sc_metfrag_d1,cf_ce_low_d1,cf_cut_cheap_recall,pm_ev_agree_total]

For every ae_ column and every named existing column: within-pool AUC (truth against all decoys and against
same-formula decoys, ties half; as proto_eval.py) per stratum, and the median within-pool Spearman between
each ae_ column and each existing column (redundancy). Reads the existing columns from the run's feature
chunks (class2 rows only). Writes <out>/compare_<tag>.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from features.f1_qa_v2.proto_eval import within_pool_auc  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--proto", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cols", default="cf_exp_int_d1,cf_sc_metfrag_d1,cf_ce_low_d1,cf_cut_cheap_recall,cf_exp_int_b2,"
                                      "pm_ev_agree_total,pm_fx_int_share")
    args = ap.parse_args()
    proto = pd.read_parquet(args.proto)
    tag = Path(args.proto).stem.replace("proto_", "")
    cols = args.cols.split(",")
    mols = set(proto.molecule_id)
    parts = []
    for f in sorted((Path(args.work) / "features" / "chunks").glob("part-*.parquet")):
        t = pq.read_table(f, columns=["molecule_id", "regime", "cand_key"] + cols).to_pandas()
        t = t[t.regime.eq("class2") & t.molecule_id.isin(mols)]
        if len(t):
            parts.append(t.drop(columns=["regime"]))
    ex = pd.concat(parts, ignore_index=True)
    df = proto.merge(ex, on=["molecule_id", "cand_key"], how="left", validate="one_to_one")
    ae = [c for c in proto.columns if c.startswith("ae_")]
    rows = []
    for s, part in df.groupby("stratum"):
        for c in ae + cols:
            a, n = within_pool_auc(part, c, False)
            ai, ni = within_pool_auc(part, c, True)
            rec = {"stratum": s, "feature": c, "auc_all": a, "auc_iso": ai, "n_iso": ni}
            if c in ae:
                for e in cols:
                    rs = []
                    for _, g in part.groupby("molecule_id"):
                        v = g[[c, e]].dropna()
                        if len(v) > 5 and v[c].nunique() > 1 and v[e].nunique() > 1:
                            rs.append(v[c].rank().corr(v[e].rank()))
                    rec[f"rho_{e}"] = float(np.median(rs)) if rs else np.nan
            rows.append(rec)
    out = pd.DataFrame(rows)
    out.to_csv(Path(args.out) / f"compare_{tag}.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
