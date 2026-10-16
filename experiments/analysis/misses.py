"""Part 1(e): for every natural product the full model does not rank first, what beat the truth.

    python -I experiments/analysis/misses.py --work <run>/experiments/main --out <dir> --coconut-zip <coconut_csv-*.zip>

Scores: the full model's out-of-fold scores averaged over its five seeds. A molecule is a miss when
at least one decoy scores above its truth (ties count half, as in the metric). For each miss and
each decoy above the truth (at most 25 recorded per molecule):

    rank_of_truth, n_above        where the truth landed
    tanimoto                      Morgan radius 2, 2048 bits, between the truth and the decoy
    same_formula                  the decoy is an isomer of the truth
    tier, in_coconut, has_ref     where the decoy came from and whether it has a visible spectrum
    np_pathway / superclass / class, classyfire_superclass   COCONUT's own annotations (NPClassifier,
                                  ClassyFire) for truth and decoy, looked up by the first InChIKey block

Natural products are the 45 clean ones (np) and the 200 development-sample ones (np_dev, flagged),
in both regimes. Per-molecule tables hold structures and stay under --out (git-ignored); the summary
in misses.json holds counts and shares only.
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.analysis.common import Timer, load_meta, parser, write_json  # noqa: E402

CLASS_COLS = ["np_classifier_pathway", "np_classifier_superclass", "np_classifier_class", "chemical_super_class", "np_likeness"]


def coconut_classes(path: Path) -> pd.DataFrame:
    z = zipfile.ZipFile(path)
    member = [i for i in z.infolist() if i.filename.endswith(".csv")][0]
    with z.open(member) as f:
        t = pd.read_csv(f, usecols=["standard_inchi_key"] + CLASS_COLS, dtype=str)
    t["ik14"] = t.standard_inchi_key.str[:14]
    t = t.dropna(subset=["ik14"]).drop_duplicates("ik14")
    return t.set_index("ik14")[CLASS_COLS]


def main() -> int:
    ap = parser(__doc__)
    ap.add_argument("--coconut-zip", required=True)
    args = ap.parse_args()
    work, out, log = Path(args.work), Path(args.out), Timer()
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    meta = load_meta(work, out)
    pred = pd.read_parquet(work / "models" / "full-xgb" / "pred.parquet")
    seeds = [c for c in pred.columns if c.startswith("s") and c[1:].isdigit()]
    pred["score"] = pred[seeds].mean(axis=1)
    j = meta[meta.stratum.isin(["np", "np_dev"])].merge(pred[["group_id", "cand_key", "score"]], on=["group_id", "cand_key"])
    pools = pd.read_parquet(work / "pools" / "pools.parquet", columns=["molecule_id", "cand_key", "smiles", "tier", "is_true", "in_train"])
    from experiments.analysis.conditions import coconut_membership
    pools["in_coconut"], _ = coconut_membership(work, pools)
    j = j.merge(pools[["molecule_id", "cand_key", "smiles", "in_coconut"]], on=["molecule_id", "cand_key"], how="left")
    structs = pd.read_parquet(work / "split" / "structures.parquet", columns=["metric_key", "stored_keys"]).set_index("metric_key").stored_keys
    log("COCONUT annotations")
    classes = coconut_classes(Path(args.coconut_zip))

    def lookup(key: str) -> pd.Series:
        for k in [key] + [s for s in str(structs.get(key, "") or "").split("|") if s]:
            if k in classes.index:
                return classes.loc[k]
        return pd.Series({c: np.nan for c in CLASS_COLS})

    fpg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp_cache: dict = {}

    def fp(smi):
        if smi not in fp_cache:
            m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
            fp_cache[smi] = fpg.GetFingerprint(m) if m is not None else None
        return fp_cache[smi]

    log("misses")
    rows, mols = [], []
    for gid, g in j.groupby("group_id", sort=False):
        t = g[g.is_true].iloc[0]
        above = g[~g.is_true & (g.score > t.score)].sort_values("score", ascending=False)
        tied = int((~g.is_true & (g.score == t.score)).sum())
        rank = 1 + len(above)
        tcls = lookup(t.cand_key)
        mols.append({"group_id": gid, "molecule_id": t.molecule_id, "regime": t.regime, "stratum": t.stratum, "rank_of_truth": rank,
                     "n_tied": tied, "pool_size": len(g), "truth_has_ref": bool(t.has_ref),
                     **{f"truth_{c}": tcls[c] for c in CLASS_COLS}})
        if not len(above):
            continue
        tf = fp(t.smiles)
        for pos, (_, d) in enumerate(above.head(25).iterrows(), 1):
            dcls = lookup(d.cand_key)
            df = fp(d.smiles)
            rows.append({"group_id": gid, "molecule_id": t.molecule_id, "regime": t.regime, "stratum": t.stratum,
                         "rank_of_truth": rank, "decoy_rank": pos, "decoy_key": d.cand_key, "decoy_smiles": d.smiles,
                         "truth_key": t.cand_key, "truth_smiles": t.smiles,
                         "tanimoto": DataStructs.TanimotoSimilarity(tf, df) if tf is not None and df is not None else np.nan,
                         "same_formula": bool(d.same_formula), "tier": d.tier, "in_coconut": d.get("in_coconut", np.nan),
                         "has_ref": bool(d.has_ref), "n_ref_visible": int(d.n_ref_visible), "score_gap": float(d.score - t.score),
                         **{f"truth_{c}": tcls[c] for c in CLASS_COLS}, **{f"decoy_{c}": dcls[c] for c in CLASS_COLS}})
    mt, dt = pd.DataFrame(mols), pd.DataFrame(rows)
    mt.to_csv(out / "np_molecules.csv", index=False)
    dt.to_csv(out / "np_misses.csv", index=False)

    log("summary")
    summary = {}
    for (regime, stratum), m in mt.groupby(["regime", "stratum"]):
        d = dt[(dt.regime == regime) & (dt.stratum == stratum)]
        top = d[d.decoy_rank == 1]
        miss = m[m.rank_of_truth > 1]
        same_cls = lambda col: float((top[f"decoy_{col}"].fillna("?") == top[f"truth_{col}"].fillna("!")).mean()) if len(top) else np.nan
        summary[f"{regime}/{stratum}"] = {
            "molecules": len(m), "misses": len(miss), "rank_of_truth_quantiles_in_misses": miss.rank_of_truth.quantile([.25, .5, .75, .9]).tolist(),
            "truth_beyond_25": int((m.rank_of_truth > 25).sum()),
            "top_competitor": {
                "same_formula": float(top.same_formula.mean()), "tanimoto_median": float(top.tanimoto.median()),
                "tanimoto_ge_0.7": float((top.tanimoto >= 0.7).mean()), "tanimoto_lt_0.3": float((top.tanimoto < 0.3).mean()),
                "tier": top.tier.value_counts(normalize=True).round(4).to_dict(),
                "in_coconut": float(top.in_coconut.mean()) if "in_coconut" in top else None,
                "has_ref": float(top.has_ref.mean()),
                "same_np_pathway": same_cls("np_classifier_pathway"), "same_np_superclass": same_cls("np_classifier_superclass"),
                "same_np_class": same_cls("np_classifier_class")},
            "all_above_truth": {"n": len(d), "same_formula": float(d.same_formula.mean()) if len(d) else None,
                                "tanimoto_median": float(d.tanimoto.median()) if len(d) else None,
                                "tier": d.tier.value_counts(normalize=True).round(4).to_dict()},
            "miss_rate_by_truth_pathway": m.assign(miss=m.rank_of_truth > 1).groupby(m.truth_np_classifier_pathway.fillna("unannotated"))
                                           .miss.agg(["size", "mean"]).round(3).to_dict("index")}
    write_json(out / "misses.json", summary)
    import json
    print(json.dumps(summary, indent=1, default=str))
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
