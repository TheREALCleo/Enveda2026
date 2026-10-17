"""Fit the cleavage-propensity models (model.py) from train.parquet.

    python -I features/f2_qc_v2/learn.py --train <train.parquet> --keys <work>/keys/train_keys.parquet \
        --molecules <work>/split/molecules.parquet --out <dir> [--folds proto|all|0,1,...] \
        [--n-structs 12000] [--per-struct 2] [--e180-share 0.3] [--neg-rate 0.1] [--rounds 150] [--workers 2] \
        [--save-slots] [--refit-all]

--folds proto   one model that has seen no query truth at all (every metric key in molecules.parquet is left out of
                the sample): the prototype model of the session machine, valid for every group of the run.
--folds all     one model per harness fold f (the truths of fold f excluded) plus 'all' (nothing excluded, for the
                hidden test): the laptop setting. The slot table is generated once from a sample that ignores the
                folds, and each fold model is fitted on the rows of structures outside its exclusion set.

Spectra used: adducts of the hidden test's list, instrument classes timsTOF / other TOF / Orbitrap-FT, one collision
energy or none recorded (merged spectra left out). Sampling is structure-balanced: --n-structs structures, at most
--e180-share of them found only in Enveda-180 (98 % of the run's training molecules are Enveda-180 chemistry, the
hidden test is natural-product-like), up to --per-struct spectra each, preferring distinct (adduct, instrument) pairs.
Structures are read in their metric-canonical tautomer (keys/train_keys.parquet canon_smiles), as candidates are.

Writes <out>/<model>/{chem.txt, model.json} and <out>/learn.json: sample sizes, observed share, and for each model the
held-out weighted log loss and AUC of the chemistry model and of the null, on the slots of 10 % of the sampled
structures (held out by structure). With --refit-all each model is then refitted on all of its rows. A model whose
directory already holds model.json is not refitted (resumable). Nothing is written under the repository.
Peak memory is dominated by the slot table: about 280 bytes per kept slot.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def eligible_rows(train_path: str, keys: pd.DataFrame) -> pd.DataFrame:
    """Row numbers of train.parquet usable for learning, with structure key and canonical SMILES (strings are read
    dictionary-encoded to keep memory low)."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from features.f2_qc_v2 import slots as sl
    t = pq.read_table(train_path, columns=["normalized_smiles", "ingest_lib", "instrument_type", "adduct",
                                           "collision_energy_ev"])
    n_ce = pc.fill_null(pc.list_value_length(t.column("collision_energy_ev")), 0).to_numpy()
    enc = {c: t.column(c).combine_chunks().dictionary_encode() for c in
           ("normalized_smiles", "ingest_lib", "instrument_type", "adduct")}
    del t

    def codes(c):
        v = enc[c].indices.to_numpy(zero_copy_only=False).astype(float)
        n = len(enc[c].dictionary)
        return np.where(np.isnan(v), n, v).astype(np.int64), enc[c].dictionary.to_pylist()

    ii, instr_dict = codes("instrument_type")
    instr = np.array([sl.instrument_class(s) for s in instr_dict] + [3], dtype=np.int8)[ii]
    ai, add_dict = codes("adduct")
    add_ok = np.array([a in sl.ADDUCT_CLASS for a in add_dict] + [False])
    rows = np.flatnonzero(add_ok[ai] & (instr < 3) & (n_ce <= 1))
    si, smi_dict = codes("normalized_smiles")
    li, lib_dict = codes("ingest_lib")
    km = keys.drop_duplicates("smiles").set_index("smiles")
    key_of = np.append(km.metric_key.reindex(smi_dict).to_numpy(), None)
    can_of = np.append(km.canon_smiles.reindex(smi_dict).to_numpy(), None)
    df = pd.DataFrame({"row": rows, "metric_key": key_of[si[rows]], "canon_smiles": can_of[si[rows]],
                       "ingest_lib": np.array(lib_dict + [None], dtype=object)[li[rows]], "instr": instr[rows],
                       "adduct": np.array(add_dict + [None], dtype=object)[ai[rows]]})
    return df.dropna(subset=["metric_key", "canon_smiles"]).reset_index(drop=True)


def sample_rows(elig: pd.DataFrame, n_structs: int, per_struct: int, e180_share: float, seed: int,
                exclude_keys=()) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    e = elig[~elig.metric_key.isin(set(exclude_keys))]
    only_e180 = e.groupby("metric_key").ingest_lib.agg(lambda s: set(s) == {"enveda-180"})
    k_e180 = np.sort(only_e180[only_e180].index.to_numpy())
    k_other = np.sort(only_e180[~only_e180].index.to_numpy())
    n_e = min(len(k_e180), int(round(n_structs * e180_share)))
    n_o = min(len(k_other), n_structs - n_e)
    chosen = set(rng.choice(k_e180, n_e, replace=False)) | set(rng.choice(k_other, n_o, replace=False))
    s = e[e.metric_key.isin(chosen)].copy()
    s["r"] = rng.random(len(s))
    s = s.sort_values(["metric_key", "r"])
    s["combo_rank"] = s.groupby(["metric_key", "adduct", "instr"]).cumcount()
    s = s.sort_values(["metric_key", "combo_rank", "r"]).groupby("metric_key", sort=False).head(per_struct)
    return s.drop(columns=["r", "combo_rank"]).sort_values("row").reset_index(drop=True)


def build_slots(train_path: str, samp: pd.DataFrame, neg_rate: float, seed: int, workers: int, log):
    from features.f2_qc_v2 import model as md
    smiles_of_row = dict(zip(samp.row, samp.canon_smiles))
    rows = np.sort(samp.row.to_numpy())
    blocks = [b for b in np.array_split(rows, max(workers * 4, 1)) if len(b)]   # contiguous: few row groups each
    tasks = [(train_path, b, {r: smiles_of_row[r] for r in b}, neg_rate, seed) for b in blocks]
    parts = []
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers) as ex:
            for i, res in enumerate(ex.map(md._slot_worker, tasks)):
                parts.append(res)
                log(f"slot task {i + 1}/{len(tasks)}: {len(res[1]):,} slots")
    else:
        for i, t in enumerate(tasks):
            parts.append(md._slot_worker(t))
            log(f"slot task {i + 1}/{len(tasks)}: {len(parts[-1][1]):,} slots")
    return tuple(np.concatenate([p[k] for p in parts]) for k in range(4))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--keys", required=True)
    ap.add_argument("--molecules", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", default="proto")
    ap.add_argument("--n-structs", type=int, default=12000)
    ap.add_argument("--per-struct", type=int, default=2)
    ap.add_argument("--e180-share", type=float, default=0.3)
    ap.add_argument("--neg-rate", type=float, default=0.1)
    ap.add_argument("--rounds", type=int, default=150)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261017)
    ap.add_argument("--save-slots", action="store_true", help="also write the slot table (slots.npz) for experiments")
    ap.add_argument("--refit-all", action="store_true",
                    help="after the held-out check, refit each model on all of its rows (the laptop setting)")
    args = ap.parse_args()
    from features.f2_qc_v2 import model as md
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:7.1f} s] {m}", flush=True)  # noqa: E731
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mols = pd.read_parquet(args.molecules, columns=["metric_key", "fold"])
    fold_ex = md.fold_exclusions(mols)
    if args.folds == "proto":
        plan, sample_exclude = {"proto": set(mols.metric_key)}, set(mols.metric_key)
    else:
        wanted = sorted(fold_ex) if args.folds == "all" else [int(f) for f in args.folds.split(",")]
        plan, sample_exclude = {f"fold{f}": fold_ex[f] for f in wanted}, set()
        if args.folds == "all":
            plan["all"] = set()
    todo = {k: v for k, v in plan.items() if not (out / k / "model.json").exists()}
    if not todo:
        log(f"every model of {sorted(plan)} exists under {out}; nothing to do")
        return 0
    keys = pd.read_parquet(args.keys, columns=["smiles", "metric_key", "canon_smiles"])
    elig = eligible_rows(args.train, keys)
    del keys
    log(f"eligible spectra: {len(elig):,} of {elig.metric_key.nunique():,} structures")
    samp = sample_rows(elig, args.n_structs, args.per_struct, args.e180_share, args.seed, sample_exclude)
    del elig
    log(f"sample: {len(samp):,} spectra of {samp.metric_key.nunique():,} structures (timsTOF "
        f"{np.mean(samp.instr == 0):.2f}, other TOF {np.mean(samp.instr == 1):.2f}, Orbitrap/FT {np.mean(samp.instr == 2):.2f})")
    X, y, w, r = build_slots(args.train, samp, args.neg_rate, args.seed, args.workers, log)
    key_of_row = dict(zip(samp.row, samp.metric_key))
    skey = np.array([key_of_row[x] for x in r], dtype=object)
    pos_rate = float((y * w).sum() / w.sum())
    log(f"slot table: {len(y):,} kept slots ({X.nbytes / 1e9:.2f} GB), observed share over all slots {pos_rate:.4f}")
    if args.save_slots:
        np.savez(out / "slots.npz", X=X, y=y, w=w, r=r, key=skey.astype(str))
    rng = np.random.default_rng(args.seed + 1)
    ukeys = np.unique(skey.astype(str))
    val_keys = set(rng.choice(ukeys, max(1, len(ukeys) // 10), replace=False))
    is_val = np.array([k in val_keys for k in skey])
    info = {"args": vars(args), "sample_spectra": int(len(samp)), "sample_structures": int(samp.metric_key.nunique()),
            "sample_instr_share": {int(k): float(v) for k, v in samp.instr.value_counts(normalize=True).items()},
            "kept_slots": int(len(y)), "observed_share": pos_rate, "models": {}}
    old = out / "learn.json"
    if old.exists():
        info["models"].update(json.loads(old.read_text(encoding="utf-8")).get("models", {}))
    for name, excl in todo.items():
        t1 = time.time()
        allowed = np.array([k not in excl for k in skey])
        m = md.fit(X[allowed & ~is_val], y[allowed & ~is_val], w[allowed & ~is_val], rounds=args.rounds,
                   threads=args.workers, log=lambda s: log(f"{name} {s}"))
        rec = dict(md.evaluate(m, X[allowed & is_val], y[allowed & is_val], w[allowed & is_val]),
                   train_slots=int((allowed & ~is_val).sum()), excluded_keys=len(excl))
        if args.refit_all:
            m = md.fit(X[allowed], y[allowed], w[allowed], rounds=args.rounds, threads=args.workers,
                       log=lambda s: log(f"{name} refit {s}"))
            rec["refit_slots"] = int(allowed.sum())
        rec["seconds"] = round(time.time() - t1, 1)
        m.save(out / name, {"name": name, **rec})
        info["models"][name] = rec
        log(f"{name}: {rec}")
    info["seconds"] = round(time.time() - t0, 1)
    try:
        import psutil
        mi = psutil.Process().memory_info()
        info["peak_mb"] = round(getattr(mi, "peak_wset", mi.rss) / 1e6)
    except Exception:
        pass
    old.write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
