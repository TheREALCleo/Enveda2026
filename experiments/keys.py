"""Stage 2: the official metric key for every training structure, in parallel, cached.

    python -m experiments keys [--config FILE] [--workers N]

Reads the distinct `normalized_smiles` of train.parquet (277,566 strings for 275,810 stored keys) and
writes <work>/keys/train_keys.parquet with one row per string: metric_key, the canonical tautomer as
SMILES, formula, monoisotopic mass, net charge, heavy atoms, Murcko scaffold. Chunks of 4,000 strings
are written as they finish, so a killed run resumes. Measured: 8 ms per structure on one core of a
4-core laptop, so about 37 CPU-minutes for the file and 2 to 3 minutes on 23 workers (an estimate;
the stage prints its real rate). The two checks below add about half a minute.

Checks made every run: on 500 random strings the key equals features.common.paths.metric_key (the
reference implementation), and on 2,000 it counts how often the key of the canonical tautomer's
SMILES equals the key of the original (1,999 of 2,000 on a 25,782-structure slice). Because that is
not always so, identity is the key of the ORIGINAL string everywhere: pools keep it as `cand_key`
and keep the original string as `src_smiles`, which is what a submission must carry; the canonical
form is only what the feature code reads.

`KeyCache` is the same computation for candidate SMILES from PubChem and COCONUT, computed only for
the candidates a pool selected and kept across runs under <work>/keys/candidates/.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import config as cfgmod
from experiments import metric, util

CHUNK = 4000


def chunk_size(n: int, workers: int) -> int:
    """At most CHUNK, and small enough that every worker gets several chunks of a short list."""
    return int(max(100, min(CHUNK, -(-n // max(workers * 4, 1)))))


def _describe_chunk(task):
    """(chunk id, list of SMILES, output path or None) -> DataFrame or row count."""
    cid, smiles, out = task
    df = metric.describe_many(smiles)
    if out is None:
        return df
    util.write_parquet(df, out)
    return len(df)


def compute_keys(smiles, out_dir: Path, workers: int, label: str, prefix: str = "part") -> pd.DataFrame:
    """Describe every SMILES in `smiles` (distinct strings), resumably, and return the whole table."""
    out_dir.mkdir(parents=True, exist_ok=True)
    smiles = list(smiles)
    tasks, done = [], []
    for i in range(0, len(smiles), CHUNK):
        path = out_dir / f"{prefix}-{i // CHUNK:06d}.parquet"
        (done if path.exists() else tasks).append((i // CHUNK, smiles[i:i + CHUNK], path))
    if done:
        util.log(f"{label}: {len(done)} of {len(done) + len(tasks)} chunks already on disk")
    if tasks:
        _, failures = util.run_pool(_describe_chunk, tasks, workers, label, total_units=sum(len(t[1]) for t in tasks),
                                    unit="structures", units_of=lambda t: len(t[1]))
        if failures:
            raise RuntimeError(f"{label}: {len(failures)} chunks failed; rerun to retry them: {failures[:3]}")
    parts = [pd.read_parquet(out_dir / f"{prefix}-{i // CHUNK:06d}.parquet") for i in range(0, len(smiles), CHUNK)]
    table = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=metric.INFO_COLUMNS)
    if table.smiles.tolist() != smiles:
        raise RuntimeError(f"{label}: cached chunks under {out_dir} do not match the input; delete that directory")
    return table


class KeyCache:
    """SMILES -> key record for candidate structures, appended to as pools need more."""

    def __init__(self, directory: Path):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        parts = sorted(self.dir.glob("batch-*.parquet"))
        self.table = (pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
                      if parts else pd.DataFrame(columns=metric.INFO_COLUMNS))
        self.table = self.table.drop_duplicates("smiles", keep="last").reset_index(drop=True)
        self._n_batches = len(parts)

    def __len__(self) -> int:
        return len(self.table)

    def ensure(self, smiles, workers: int, label: str = "candidate keys") -> pd.DataFrame:
        """Compute what is missing (in parallel, each chunk saved as it finishes); return rows for `smiles`."""
        wanted = pd.unique(pd.Series(list(smiles), dtype=object))
        known = set(self.table.smiles)
        todo = [s for s in wanted if s not in known]
        if todo:
            tasks, step = [], chunk_size(len(todo), workers)
            for i in range(0, len(todo), step):
                path = self.dir / f"batch-{self._n_batches:05d}-{i // step:06d}.parquet"
                tasks.append((i // step, todo[i:i + step], path))
            _, failures = util.run_pool(_describe_chunk, tasks, workers, label, total_units=len(todo),
                                        unit="structures", units_of=lambda t: len(t[1]))
            new = [pd.read_parquet(t[2]) for t in tasks if Path(t[2]).exists()]
            self._n_batches += 1
            if new:
                frames = ([self.table] if len(self.table) else []) + new
                self.table = pd.concat(frames, ignore_index=True).drop_duplicates("smiles", keep="last").reset_index(drop=True)
            if failures:
                raise RuntimeError(f"{label}: {len(failures)} chunks failed; rerun to retry: {failures[:3]}")
        return self.table.set_index("smiles").reindex(wanted).reset_index()


def load_train_keys(paths) -> pd.DataFrame:
    path = paths.work / "keys" / "train_keys.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run `python -m experiments keys` first")
    return pd.read_parquet(path)


def run(cfg, workers: int | None = None) -> dict:
    import pyarrow.parquet as pq
    t0 = time.time()
    paths = cfgmod.Paths(cfg)
    out = paths.stage("keys")
    workers = workers or cfgmod.n_workers(cfg, "keys")
    util.log(f"keys: reading normalized_smiles from {paths.train}")
    col = pq.read_table(paths.train, columns=["normalized_smiles", "inchikey14"]).to_pandas()
    smiles = sorted(col.normalized_smiles.dropna().unique().tolist())
    util.log(f"keys: {len(smiles):,} distinct SMILES over {col.inchikey14.nunique():,} stored keys; {workers} workers")
    table = compute_keys(smiles, out / "chunks", workers, "keys")

    # --- the reference implementation agrees, and canonical SMILES keep their key
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    rng = np.random.default_rng(int(cfg["seed"]))
    ok = table[table.metric_key.notna()]
    from features.common.paths import metric_key as official
    probe = ok.sample(min(500, len(ok)), random_state=int(rng.integers(2 ** 31)))
    wrong = int(sum(official(s) != k for s, k in zip(probe.smiles, probe.metric_key)))
    if wrong:
        raise RuntimeError(f"keys: {wrong} of {len(probe)} keys differ from features.common.paths.metric_key")
    probe2 = ok.sample(min(2000, len(ok)), random_state=int(rng.integers(2 ** 31)))
    stable = int(sum(metric.metric_key(c) == k for c, k in zip(probe2.canon_smiles, probe2.metric_key)))
    util.write_parquet(table, out / "train_keys.parquet")

    stored = col.drop_duplicates("normalized_smiles").set_index("normalized_smiles").inchikey14
    joined = table.join(stored, on="smiles")
    info = {
        "n_smiles": len(table), "n_failed": int(table.metric_key.isna().sum()),
        "n_metric_keys": int(table.metric_key.nunique()), "n_stored_keys": int(col.inchikey14.nunique()),
        "smiles_whose_stored_key_differs_from_metric_key": int((joined.metric_key.notna()
                                                               & (joined.metric_key != joined.inchikey14)).sum()),
        "reference_check": {"n": len(probe), "mismatches": wrong},
        "canonical_smiles_keep_their_key": {"n": len(probe2), "kept": stable},
        "workers": workers,
    }
    util.log(f"keys: {info['n_metric_keys']:,} metric keys from {info['n_smiles']:,} SMILES "
             f"({info['n_failed']} could not be keyed); stored key differs for "
             f"{info['smiles_whose_stored_key_differs_from_metric_key']:,}; canonical SMILES keep their key in "
             f"{stable}/{len(probe2)}; reference check {len(probe) - wrong}/{len(probe)}")
    util.write_stage(paths, "keys", cfg, t0, **info)
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m experiments keys", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="YAML merged over experiments/default.yaml")
    ap.add_argument("--workers", type=int, default=None, help="processes (default: workers.keys, auto = cores - 1)")
    args = ap.parse_args(argv)
    run(cfgmod.load(args.config), args.workers)
    return 0
