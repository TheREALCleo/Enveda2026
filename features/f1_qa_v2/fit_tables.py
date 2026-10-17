"""Fit the cleavage tables and the survival model from labelled training spectra (laptop or prototype scale).

    python -I features/f1_qa_v2/fit_tables.py --train <train.parquet> --keys <work>/keys/train_keys.parquet \
        --exclude-molecules <work>/split/molecules.parquet --out <dir> [--workers N] \
        [--frac-e180 1.0] [--frac-other 1.0] [--max-per-cond 8]

What is read (training columns): normalized_smiles, adduct, ionization_mode, precursor_mz, ms2_mzs,
ms2_normalized_intensities, collision_energy_ev. Rows are kept when the energy is known, the adduct is one
of the ten test adducts, the SMILES maps to a metric key in --keys, and the precursor agrees with the
structure's mass (|neutral mass - monoisotopic mass| <= max(0.01 Da, 20 ppm)). At most --max-per-cond
spectra per (structure, condition) are used, in file order, so heavily re-measured structures do not
dominate a type.

For every kept spectrum of structure S:
  true table   S's events (canonical tautomer from --keys) scored against the spectrum;
  decoy table  the events of one same-formula training isomer D of S (chosen by a hash of S's key among the
               isomers sorted by key; spectra of a structure without an isomer are not used for either table)
               scored against the same spectrum.
Contributions are stored per S so that any structure can be hidden exactly later (tables.py).

Survival model (second pass, small): for up to --surv-structures structures NOT among the run's query
molecules (--exclude-molecules; all their metric keys are left out of this fit), the candidate lability
L = sum over events of P(event seen | true table, condition), computed with S itself hidden, and a
per-condition least-squares fit logit(survival) ~ a + b log1p(L) + c log(precursor m/z / 300), with the
residual SD. Conditions with fewer than 100 spectra use the fit pooled over all conditions.

Sampling for a prototype: a structure is kept for a row when crc32(key) mod 1e6 < frac * 1e6, with
--frac-e180 for enveda-180 rows and --frac-other for the rest. 1.0 and 1.0 on the laptop.

Writes <out>/tables.npz, contrib_*.npz, vocab.json, meta.json, survival.json. Not resumable (one pass);
prints its rate. Competition-derived: --out must be under the git-ignored data/ folder.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from features.common import chem  # noqa: E402
from features.f1_qa_v2 import events as evm  # noqa: E402
from features.f1_qa_v2 import observe as obs  # noqa: E402
from features.f1_qa_v2.tables import Tables, assemble  # noqa: E402

COLS = ["ingest_lib", "normalized_smiles", "adduct", "ionization_mode", "precursor_mz", "ms2_mzs",
        "ms2_normalized_intensities", "collision_energy_ev"]
_W: dict = {}


def keep_hash(key: str, frac: float) -> bool:
    return frac >= 1.0 or (zlib.crc32(key.encode()) % 1_000_000) < frac * 1_000_000


def load_keys(path) -> pd.DataFrame:
    k = pd.read_parquet(path, columns=["smiles", "metric_key", "canon_smiles", "formula", "mono_mass", "charge"])
    return k[k.charge.fillna(0).eq(0) & k.metric_key.notna()]


def _init(keys_path: str, frac_e180: float, frac_other: float, max_per_cond: int) -> None:
    k = load_keys(keys_path)
    _W["smi2key"] = dict(zip(k.smiles, k.metric_key))
    s = k.drop_duplicates("metric_key").sort_values("metric_key")
    _W["key_smiles"] = dict(zip(s.metric_key, s.canon_smiles))
    _W["key_mass"] = dict(zip(s.metric_key, s.mono_mass))
    _W["key_formula"] = dict(zip(s.metric_key, s.formula))
    _W["key_id"] = {kk: i for i, kk in enumerate(s.metric_key)}
    iso = s.groupby("formula").metric_key.apply(list)
    _W["isomers"] = iso.to_dict()
    _W["frac"] = (frac_e180, frac_other)
    _W["max_per_cond"] = max_per_cond
    _W["ev_cache"] = {}


def _events(key: str):
    c = _W["ev_cache"]
    if key not in c:
        if len(c) > 20000:
            c.clear()
        c[key] = evm.events_of_smiles(_W["key_smiles"].get(key))
    return c[key]


def decoy_of(key: str, isomers: list) -> str | None:
    others = [x for x in isomers if x != key]
    if not others:
        return None
    return others[zlib.crc32(key.encode()) % len(others)]


CHEAP = ["ingest_lib", "normalized_smiles", "adduct", "collision_energy_ev"]
HEAVY = ["ionization_mode", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]


def _task(train_path: str, rg: int, shard: int, n_shards: int) -> dict:
    """One shard of one row group: the rows whose structure key hashes to `shard` (mod n_shards)."""
    import pyarrow.parquet as pq
    t0 = time.time()
    f = pq.ParquetFile(train_path)
    cheap = f.read_row_group(rg, columns=CHEAP).to_pandas()
    fe, fo = _W["frac"]
    key = cheap.normalized_smiles.map(_W["smi2key"])
    ok = key.notna() & cheap.adduct.isin(chem.TEST_ADDUCTS)
    ok &= cheap.collision_energy_ev.map(lambda v: v is not None and len(v) > 0)
    idx = np.flatnonzero(ok.to_numpy())
    sel = [i for i in idx if zlib.crc32(key.iat[i].encode()) % n_shards == shard
           and keep_hash(key.iat[i], fe if cheap.ingest_lib.iat[i] == "enveda-180" else fo)]
    sel = np.asarray(sel, dtype=np.int64)
    # the peak lists are read in batches and only the selected rows kept, so a worker never holds a whole
    # row group's spectra (2.1 GB peak per worker when it did, measured on an Enveda-180 row group)
    import pyarrow as pa
    parts, start = [], 0
    for b in f.iter_batches(batch_size=4096, row_groups=[rg], columns=HEAVY, use_threads=False):
        loc = sel[(sel >= start) & (sel < start + b.num_rows)] - start
        if loc.size:
            parts.append(b.take(pa.array(loc)).to_pandas())
        start += b.num_rows
    heavy = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame({c: [] for c in HEAVY})
    df = cheap.iloc[sel].reset_index(drop=True)
    for c in HEAVY:
        df[c] = heavy[c].to_numpy()
    df["key"] = key.iloc[sel].to_numpy()
    del heavy, cheap
    fine_local, coarse_of = {}, []
    acc = {"true": {}, "decoy": {}}            # (S, fine_local, cond) -> [3]
    surv_rows = []
    n_used = n_seen = 0
    per_cond_count: dict = {}
    for r in df.itertuples(index=False):
        n_seen += 1
        key = r.key
        try:
            nm = chem.neutral_mass(float(r.precursor_mz), r.adduct)
        except Exception:
            continue
        mm = _W["key_mass"].get(key)
        if mm is None or abs(nm - mm) > max(0.01, mm * 20e-6):
            continue
        d = decoy_of(key, _W["isomers"].get(_W["key_formula"].get(key), []))
        if d is None:
            continue
        sp = obs.spec_from_row(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz, r.adduct, r.ionization_mode,
                               r.collision_energy_ev)
        if sp is None:
            continue
        ck = (key, sp.cond)
        if per_cond_count.get(ck, 0) >= _W["max_per_cond"]:
            continue
        ev_s, ev_d = _events(key), _events(d)
        if ev_s is None or ev_d is None or ev_s.n == 0:
            continue
        per_cond_count[ck] = per_cond_count.get(ck, 0) + 1
        n_used += 1
        surv_rows.append((key, sp.cond, sp.survival, sp.precursor))
        for kind, ev in (("true", ev_s), ("decoy", ev_d)):
            if ev.n == 0:
                continue
            oc, _ = obs.outcomes(ev, sp)
            a = acc[kind]
            for fs, cs, o in zip(ev.fine, ev.coarse, oc.tolist()):
                fl = fine_local.get(fs)
                if fl is None:
                    fl = fine_local[fs] = len(fine_local)
                    coarse_of.append(cs)
                k3 = (key, fl, sp.cond)
                v = a.get(k3)
                if v is None:
                    v = a[k3] = [0, 0, 0]
                v[o] += 1
    out = {"fine": list(fine_local), "coarse": coarse_of, "rows_seen": n_seen, "rows_used": n_used,
           "seconds": time.time() - t0, "surv": surv_rows, "peak_rss_mb": _peak_rss_mb()}
    for kind, a in acc.items():
        if a:
            ks = list(a)
            out[kind] = (np.array([_W["key_id"][k[0]] for k in ks], dtype=np.int32), np.array([k[1] for k in ks], dtype=np.int32),
                         np.array([k[2] for k in ks], dtype=np.int8), np.array([a[k] for k in ks], dtype=np.int32))
        else:
            out[kind] = (np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0, np.int8), np.zeros((0, 3), np.int32))
    return out


def _peak_rss_mb() -> float:
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return float(getattr(mi, "peak_wset", mi.rss)) / 2 ** 20
    except Exception:
        return float("nan")


def decoy_keys(owner_keys, keys_path) -> np.ndarray:
    """The decoy D that fit_tables used for each owner structure S (same rule and key set as the workers)."""
    k = load_keys(keys_path)
    s = k.drop_duplicates("metric_key").sort_values("metric_key")
    form = dict(zip(s.metric_key, s.formula))
    iso = s.groupby("formula").metric_key.apply(list).to_dict()
    return np.array([decoy_of(o, iso.get(form.get(o), [])) or "" for o in np.asarray(owner_keys).tolist()],
                    dtype="<U14")


def write_decoy_keys(out: Path, keys_path) -> int:
    """Add contrib_decoy_dkeys.npy to a tables directory (also for tables fitted before it existed)."""
    owners = np.load(Path(out) / "contrib_decoy_keys.npy")
    dk = decoy_keys(owners, keys_path)
    np.save(Path(out) / "contrib_decoy_dkeys.npy", dk)
    return int((dk != "").sum())


def lability(tables: Tables, ev, cond: int, hidden=()) -> float:
    f, c = tables.ids(ev.fine, ev.coarse)
    p = tables.lookup(f, c, cond, hidden)["true"]
    return float((1.0 - p[:, 0]).sum())


def fit_survival(tables: Tables, surv: pd.DataFrame, key_smiles: dict, exclude: set, n_struct: int, seed: int = 7):
    """Per-condition OLS of logit(survival) on log1p(lability) and log(precursor/300); see module doc."""
    surv = surv[np.isfinite(surv.survival) & ~surv.key.isin(exclude)]
    keys = np.array(sorted(surv.key.unique()))
    rng = np.random.default_rng(seed)
    if len(keys) > n_struct:
        keys = rng.choice(keys, n_struct, replace=False)
    surv = surv[surv.key.isin(set(keys))]
    lab = []
    cache = {}
    t0 = time.time()
    for i, r in enumerate(surv.itertuples(index=False)):
        if i and i % 20000 == 0:
            print(f"  survival: {i:,}/{len(surv):,} spectra, {time.time() - t0:.0f} s", flush=True)
        if r.key not in cache:
            cache[r.key] = evm.events_of_smiles(key_smiles.get(r.key))
        ev = cache[r.key]
        lab.append(np.nan if ev is None or ev.n == 0 else lability(tables, ev, int(r.cond), hidden=(r.key,)))
    surv = surv.assign(lab=lab)
    surv = surv[np.isfinite(surv.lab)]
    s = np.clip(surv.survival.to_numpy(), 0.01, 0.99)
    y = np.log(s / (1 - s))
    X = np.column_stack([np.ones(len(surv)), np.log1p(surv.lab.to_numpy()), np.log(surv.precursor.to_numpy() / 300.0)])

    def ols(Xs, ys):
        A = Xs.T @ Xs + 1e-3 * np.eye(Xs.shape[1])
        b = np.linalg.solve(A, Xs.T @ ys)
        r = ys - Xs @ b
        return b.tolist(), float(np.sqrt(np.mean(r ** 2))), int(len(ys))

    pooled = ols(X, y)
    per = {}
    conds = surv.cond.to_numpy()
    for k in range(obs.N_COND):
        m = conds == k
        per[k] = ols(X[m], y[m]) if m.sum() >= 100 else pooled
    # how much lability matters, for the record: Spearman of residual-free relation per condition
    return {"pooled": pooled, "per_cond": {str(k): v for k, v in per.items()}, "n_spectra": int(len(surv)),
            "n_structures": int(surv.key.nunique())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--keys", required=True)
    ap.add_argument("--exclude-molecules", default=None, help="split/molecules.parquet: keys left out of the survival fit")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--frac-e180", type=float, default=1.0)
    ap.add_argument("--frac-other", type=float, default=1.0)
    ap.add_argument("--max-per-cond", type=int, default=8)
    ap.add_argument("--shards", type=int, default=4, help="tasks per row group (rows split by structure hash)")
    ap.add_argument("--surv-structures", type=int, default=10000)
    ap.add_argument("--survival-only", action="store_true", help="reuse tables and surv_rows.parquet in --out")
    ap.add_argument("--decoy-keys-only", action="store_true", help="only add contrib_decoy_dkeys.npy to --out")
    ap.add_argument("--row-groups", default=None, help="comma list of row groups (default all)")
    args = ap.parse_args()
    import pyarrow.parquet as pq
    t0 = time.time()
    out = Path(args.out)
    f = pq.ParquetFile(args.train)
    rgs = range(f.metadata.num_row_groups) if not args.row_groups else [int(x) for x in args.row_groups.split(",")]
    if args.decoy_keys_only:
        n = write_decoy_keys(out, args.keys)
        print(f"fit_tables: decoy keys written for {n:,} owner structures", flush=True)
        return 0
    if args.survival_only:
        tables = Tables.load(out, mmap=False)
        surv = pd.read_parquet(out / "surv_rows.parquet")
    else:
        tasks = [(args.train, rg, s, args.shards) for rg in rgs for s in range(args.shards)]
        print(f"fit_tables: {len(tasks)} batches on {args.workers} workers", flush=True)
        parts, done, rows_used, peak = [], 0, 0, 0.0
        with ProcessPoolExecutor(args.workers, initializer=_init,
                                 initargs=(args.keys, args.frac_e180, args.frac_other, args.max_per_cond)) as ex:
            futs = [ex.submit(_task, *t) for t in tasks]
            for fu in as_completed(futs):
                p = fu.result()
                parts.append(p)
                done += 1
                rows_used += p["rows_used"]
                peak = max(peak, p["peak_rss_mb"])
                el = time.time() - t0
                print(f"  {done}/{len(tasks)} batches, {rows_used:,} spectra used, {el:.0f} s, "
                      f"about {el / done * (len(tasks) - done):.0f} s left, worker peak {peak:.0f} MB", flush=True)
        surv = pd.DataFrame([r for p in parts for r in p["surv"]], columns=["key", "cond", "survival", "precursor"])
        meta = {"frac_e180": args.frac_e180, "frac_other": args.frac_other, "max_per_cond": args.max_per_cond,
                "spectra_used": int(rows_used), "structures": int(surv.key.nunique()), "train": str(args.train),
                "keys": str(args.keys), "built": time.strftime("%Y-%m-%d %H:%M:%S"), "worker_peak_mb": round(peak),
                "seconds": round(time.time() - t0, 1)}
        key_vocab = np.array(sorted(load_keys(args.keys).metric_key.unique()), dtype="<U14")
        tables = assemble(parts, meta, key_vocab)
        del parts
        tables.save(out)
        write_decoy_keys(out, args.keys)
        tables = Tables.load(out, mmap=False)          # with the decoy keys, so the survival fit hides exactly
        surv.to_parquet(out / "surv_rows.parquet", index=False)
        print(f"fit_tables: {len(tables.fine_vocab):,} fine and {len(tables.coarse_vocab):,} coarse types from "
              f"{rows_used:,} spectra of {meta['structures']:,} structures; {time.time() - t0:.0f} s", flush=True)
    exclude = set()
    if args.exclude_molecules:
        exclude = set(pd.read_parquet(args.exclude_molecules, columns=["metric_key"]).metric_key)
    k = load_keys(args.keys).drop_duplicates("metric_key")
    sv = fit_survival(tables, surv, dict(zip(k.metric_key, k.canon_smiles)), exclude, args.surv_structures)
    sv["excluded_keys"] = len(exclude)
    (out / "survival.json").write_text(json.dumps(sv, indent=2), encoding="utf-8")
    print(f"fit_tables: survival fit on {sv['n_spectra']:,} spectra of {sv['n_structures']:,} structures; "
          f"pooled coef {np.round(sv['pooled'][0], 3).tolist()} sd {sv['pooled'][1]:.3f}; total {time.time() - t0:.0f} s",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
