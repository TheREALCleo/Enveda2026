"""Set up a larger-pool re-score run for the natural-product molecules of a finished run. For the laptop.

    python -I experiments/analysis/large_pool_prep.py --main data\\experiments\\main --out data\\experiments\\largepool
        [--base-config FILE] [--n-pubchem 500] [--max-coconut 300] [--max-train 100] [--strata np np_dev]

The owner's stopping rule asks that a replacement group "holds up in a larger-pool re-score". This
script prepares a work directory that holds the SAME molecules, spectra and folds as the main run
(its split is copied, restricted to the natural-product strata), so that models trained on the main
run can score it (experiments/analysis/swap_test.py --large). It writes:

    <out>/split/{molecules,queries,query_rows}.parquet   the natural-product molecules only
    <out>/split/structures.parquet, summary.json        copied unchanged
    <out>/keys/train_keys.parquet                       copied (the pools stage reads it)
    <out>/env.json                                      copied (worker counts)
    <out>/large_pool.yaml                               the config for the next stages

and prints the three commands that build the larger pools and their features with the unchanged
harness. The config keeps every setting of the main run except: pools.max_train / max_coconut /
n_pubchem (default 100 / 300 / 500, from 30 / 30 / 60), paths.work, paths.cand_db (the main run's
candidate index, reused, not rebuilt), and features.electron_offset pinned to the main run's measured
value (with only natural-product spectra the automatic measurement could decide differently).

Estimate for the laptop (guesses scaled from the main run's measured stage times): about 570
candidates per molecule, about 280,000 pair rows for 245 molecules in both regimes; pools 2 to 5 min,
library 6 min (rebuilt in the new work directory: 4.6 GB of disk), features 30 to 45 min on 20
workers (the main run measured 157 ms per pair on one core, most of it the nearest-neighbour priors).
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--main", required=True, help="the finished run's work directory")
    ap.add_argument("--out", required=True, help="new work directory for the larger pools")
    ap.add_argument("--base-config", default=None, help="the YAML the main run used over default.yaml, if any")
    ap.add_argument("--n-pubchem", type=int, default=500)
    ap.add_argument("--max-coconut", type=int, default=300)
    ap.add_argument("--max-train", type=int, default=100)
    ap.add_argument("--strata", nargs="*", default=["np", "np_dev"])
    args = ap.parse_args()
    from experiments import config as cfgmod
    main_work, out = Path(args.main).resolve(), Path(args.out).resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; choose a new directory")
    cfg = cfgmod.load(args.base_config)
    main_paths = cfgmod.Paths(cfgmod.load(args.base_config, {"paths": {"work": str(main_work)}}))
    feats_meta = json.loads((main_work / "features" / "meta.json").read_text())
    offset = feats_meta.get("electron_offset", {}).get("used")
    if offset is None:
        raise SystemExit("the main run's features/meta.json has no electron offset decision")
    mols = pd.read_parquet(main_work / "split" / "molecules.parquet")
    keep = mols[mols.stratum.isin(args.strata) & (mols.fold >= 1)]
    if keep.empty:
        raise SystemExit(f"no molecule of strata {args.strata} in cross-validation folds")
    (out / "split").mkdir(parents=True)
    (out / "keys").mkdir()
    keep.to_parquet(out / "split" / "molecules.parquet", index=False)
    ids = set(keep.molecule_id)
    for name in ("queries.parquet", "query_rows.parquet"):
        t = pd.read_parquet(main_work / "split" / name)
        t[t.molecule_id.isin(ids)].to_parquet(out / "split" / name, index=False)
    for name in ("structures.parquet", "summary.json"):
        shutil.copy2(main_work / "split" / name, out / "split" / name)
    shutil.copy2(main_work / "keys" / "train_keys.parquet", out / "keys" / "train_keys.parquet")
    if (main_work / "env.json").exists():
        shutil.copy2(main_work / "env.json", out / "env.json")
    over = {"run_name": out.name,
            "paths": {"work": str(out), "cand_db": str(main_paths.cand_db), "raw": str(main_paths.raw),
                      "pubchem": str(main_paths.pubchem), "coconut": str(main_paths.coconut)},
            "pools": {"max_train": args.max_train, "max_coconut": args.max_coconut, "n_pubchem": args.n_pubchem},
            "features": {"electron_offset": float(offset)}}
    if args.base_config:
        base = yaml.safe_load(Path(args.base_config).read_text(encoding="utf-8")) or {}
        over = cfgmod.deep_merge(base, over)
    cfg_path = out / "large_pool.yaml"
    cfg_path.write_text(yaml.safe_dump(over, sort_keys=False), encoding="utf-8")
    n_c1 = int(keep.has_xref.sum())
    print(f"larger-pool work directory {out}: {len(keep)} molecules ({keep.stratum.value_counts().to_dict()}), "
          f"{n_c1} with a class1_strict group; electron offset pinned to {offset}; candidate index {main_paths.cand_db}")
    print("next, from the repository root:")
    for stage in ("pools", "library", "features"):
        print(f"    python -m experiments {stage} --config {cfg_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
