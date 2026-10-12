"""Stage 5: the F5 reference Library and the F3 prior tables over all of train.parquet, built once.

    python -m experiments library [--config FILE] [--workers N]

The library holds every training row; leakage is handled per molecule at query time by the exclusion
map (features/f5_pl/REPORT.md, "Leakage"), so nothing is left out here. Structures are keyed with the
metric keys of stage 2 (passed to build_library as its key cache, so no key is recomputed).

Saved for workers as plain .npy files under <work>/library/store/, including everything F5 would
otherwise derive lazily in each process: the binned sparse matrices per polarity, the MACCS and
Morgan key matrices and their sparse forms. `load_store(mmap=True)` maps them read-only, so 20
workers share one copy through the page cache and each keeps only its dictionaries and scratch
arrays private. A test checks that features from a mapped store equal features from the in-memory
library bit for bit. `library.mmap: false` loads private copies instead (several GB per worker at
full scale: use few workers).

Measured on a 4-core laptop with a 185 k-row slice (25.6 k structures): build 59 s, peak memory
1.2 GB, store 0.40 GB; a worker's private memory after a chunk was 236 MB with the mapped store and
616 MB with a copied one. Scaled linearly to the full file (2.54 M rows, about 276 k structures),
as ESTIMATES: build about 14 minutes on one core, peak memory about 13 GB, store about 5.5 GB on
disk, prior tables 6 minutes more (1.25 ms per structure, measured). stage.json records what the
real run took.

chem.representation = canonical: structure fingerprints, element counts and scaffolds of the library,
and the prior tables, are computed on the canonical tautomer of each structure, the same form the
candidates are written in (ledger item 10). Masses come from the stored formula either way.

The prior tables hold one row per metric key. experiments.priors hides rows by metric key at query
time: a candidate's own row always, and the true structure's row for every candidate of a class-2
molecule.
"""
from __future__ import annotations

import argparse
import dataclasses
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from experiments import config as cfgmod
from experiments import util
from experiments.keys import load_train_keys

STRING_ARRAYS = ("adducts", "sources", "struct_key")     # small; loaded whole


def _save_sparse(d: Path, name: str, m) -> None:
    m = m.copy()
    m.sum_duplicates()
    m.sort_indices()
    np.save(d / f"{name}.data.npy", m.data)
    np.save(d / f"{name}.indices.npy", m.indices)
    np.save(d / f"{name}.indptr.npy", m.indptr)
    util.write_json(d / f"{name}.shape.json", {"shape": list(m.shape), "format": m.format})


def _np_load(path: Path, mode):
    """np.load, memory-mapped when asked and possible (an empty array cannot be mapped)."""
    if mode is None:
        return np.load(path)
    try:
        return np.load(path, mmap_mode=mode)
    except ValueError:
        return np.load(path)


def _load_sparse(d: Path, name: str, mode):
    meta = util.read_json(d / f"{name}.shape.json")
    parts = tuple(_np_load(d / f"{name}.{p}.npy", mode) for p in ("data", "indices", "indptr"))
    cls = sp.csr_matrix if meta["format"] == "csr" else sp.csc_matrix
    m = cls(parts, shape=tuple(meta["shape"]), copy=False)
    m.has_sorted_indices = True          # saved sorted and without duplicates; do not let scipy try to sort in place
    m.has_canonical_format = True
    return m


def _chunked_unpack_sparse(bits: np.ndarray, width: int, step: int = 20000):
    """CSR of structs.unpack(bits, width) without building the dense matrix at once."""
    from features.f5_pl import structs
    if bits.shape[0] == 0:
        return sp.csr_matrix((0, width), dtype=np.float32)
    return sp.vstack([sp.csr_matrix(structs.unpack(bits[i:i + step], width)) for i in range(0, bits.shape[0], step)],
                     format="csr")


def save_store(lib, directory: Path) -> dict:
    """Write the Library and its derived matrices; returns sizes."""
    from features.f5_pl import structs
    from features.f5_pl.compute import _key_totals
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    for name in lib._ARRAYS:
        np.save(d / f"{name}.npy", np.ascontiguousarray(getattr(lib, name)))
    util.write_json(d / "library.json", {"match_da": float(lib.match_da), "n_rows": lib.n_rows, "n_struct": lib.n_struct})
    for pol in (1, -1):
        b = lib.binned(pol)
        for key in ("rows", "srow", "sidx", "inv"):
            np.save(d / f"bin{pol}.{key}.npy", np.ascontiguousarray(b[key]))
        for key in ("LT", "LNT", "TF", "TN"):
            _save_sparse(d, f"bin{pol}.{key}", b[key])
    # dense key matrices, written in chunks (morgan1 is 4 kB per structure)
    for vocab, bits, width, drop0 in (("maccs", lib.struct_maccs, structs.MACCS_BITS, True),
                                      ("morgan1", lib.struct_morgan1, structs.MORGAN_TE_BITS, False)):
        k = width - 1 if drop0 else width
        mm = np.lib.format.open_memmap(d / f"keys.{vocab}.npy", mode="w+", dtype=np.float32, shape=(lib.n_struct, k))
        for i in range(0, lib.n_struct, 20000):
            block = structs.unpack(bits[i:i + 20000], width)
            mm[i:i + block.shape[0]] = block[:, 1:] if drop0 else block
        mm.flush()
        del mm
        dense = np.load(d / f"keys.{vocab}.npy", mmap_mode="r")
        lib._cache[("keys", vocab)] = dense
        ksp = sp.vstack([sp.csr_matrix(np.asarray(dense[i:i + 20000])) for i in range(0, lib.n_struct, 20000)],
                        format="csr") if lib.n_struct else sp.csr_matrix((0, k), dtype=np.float32)
        lib._cache[("keys_sp", vocab)] = ksp
        _save_sparse(d, f"keys_sp.{vocab}", ksp)
        for pol in (1, -1):
            kp = ksp[lib.binned(pol)["sidx"]]
            _save_sparse(d, f"keys_pol.{vocab}.{pol}", kp)
            np.save(d / f"keys_pol.{vocab}.{pol}.tot.npy", np.asarray(kp.sum(0), dtype=np.float64).ravel())
    tot, n = _key_totals(lib, "maccs", np.zeros(0, np.int64))
    np.save(d / "prior.maccs.tot.npy", np.asarray(tot, dtype=np.float64))
    util.write_json(d / "prior.maccs.json", {"n": float(n)})
    morgan = _chunked_unpack_sparse(lib.struct_morgan, structs.MORGAN_BITS)
    _save_sparse(d, "morgan_sp", morgan)
    np.save(d / "morgan_n.npy", np.asarray(morgan.sum(axis=1)).ravel())
    size = sum(f.stat().st_size for f in d.iterdir())
    return {"store_bytes": int(size), "n_rows": lib.n_rows, "n_struct": lib.n_struct, "n_peaks": int(lib.pk_mz.size)}


def load_store(directory, mmap: bool = True):
    """The Library with its lazily-derived matrices already in place (memory-mapped when mmap)."""
    from features.f5_pl.library import Library
    d = Path(directory)
    meta = util.read_json(d / "library.json")
    if meta is None:
        raise FileNotFoundError(f"no library store at {d}: run `python -m experiments library` first")
    mode = "r" if mmap else None
    arrays = {name: _np_load(d / f"{name}.npy", None if name in STRING_ARRAYS else mode) for name in Library._ARRAYS}
    lib = Library(**arrays, match_da=float(meta["match_da"]))
    for pol in (1, -1):
        b = {key: _np_load(d / f"bin{pol}.{key}.npy", mode) for key in ("rows", "srow", "sidx", "inv")}
        for key in ("LT", "LNT", "TF", "TN"):
            b[key] = _load_sparse(d, f"bin{pol}.{key}", mode)
        lib._cache[("bin", pol)] = b
    for vocab in ("maccs", "morgan1"):
        lib._cache[("keys", vocab)] = _np_load(d / f"keys.{vocab}.npy", mode)
        lib._cache[("keys_sp", vocab)] = _load_sparse(d, f"keys_sp.{vocab}", mode)
        for pol in (1, -1):
            lib._cache[("keys_pol", vocab, pol)] = (_load_sparse(d, f"keys_pol.{vocab}.{pol}", mode),
                                                    np.load(d / f"keys_pol.{vocab}.{pol}.tot.npy"))
    lib._cache[("prior", "maccs")] = (np.load(d / "prior.maccs.tot.npy"), float(util.read_json(d / "prior.maccs.json")["n"]))
    lib._cache["morgan_sp"] = _load_sparse(d, "morgan_sp", mode)
    lib._cache["morgan_n"] = np.load(d / "morgan_n.npy")
    return lib


def build_library_from_training(train_path, keys: pd.DataFrame, structures: pd.DataFrame, representation: str,
                                n_proc: int):
    """build_library over the training file, with stage-2 keys and (optionally) canonical-form descriptors."""
    from features.f5_pl import structs
    from features.f5_pl.library import build_library
    import pyarrow.parquet as pq
    import features.f5_pl.library as f5lib
    key_cache = {s: (k if isinstance(k, str) and k else None) for s, k in zip(keys.smiles, keys.metric_key)}
    # build_library reads the file in one pass and says nothing while it does; count its rows for a rate and a time left
    rows_iter = f5lib._iter_rows
    prog = util.Progress(pq.ParquetFile(str(train_path)).metadata.num_rows, "library: reading spectra", "rows", every=20.0)

    def counted(source):
        for rec in rows_iter(source):
            prog.update()
            yield rec

    f5lib._iter_rows = counted
    try:
        lib = build_library(str(train_path), n_proc=n_proc, key_cache=key_cache)
    finally:
        f5lib._iter_rows = rows_iter
    prog.finish("structure descriptors and sorting follow")
    if representation == "canonical":
        canon = structures.set_index("metric_key").canon_smiles
        smiles = [canon.get(k) if isinstance(canon.get(k), str) else s
                  for k, s in zip(lib.struct_key.tolist(), lib.struct_smiles.tolist())]
        ok, morgan, morgan1, maccs, elements, scaffold = structs.describe_many(smiles, n_proc)
        lib = dataclasses.replace(lib, struct_smiles=np.array(smiles, dtype=str), struct_ok=ok, struct_morgan=morgan,
                                  struct_morgan1=morgan1, struct_maccs=maccs, struct_elements=elements,
                                  struct_scaffold=scaffold, _cache={})
    return lib


def build_priors(structures: pd.DataFrame, representation: str, out_dir: Path) -> dict:
    """PriorTables with one row per metric key; prior_keys.npy gives the metric key of each row."""
    from features.f3_cs.priors import PriorTables
    col = "canon_smiles" if representation == "canonical" else "smiles"
    table = structures[structures[col].notna()].reset_index(drop=True)
    t0 = time.time()
    tables = PriorTables.build(table, smiles_col=col, key_col=None, log=util.log)
    tables.save(out_dir / "priors.pkl")
    np.save(out_dir / "prior_keys.npy", table.metric_key.to_numpy().astype(str))
    return {"prior_rows": int(len(table)), "prior_scaffolds": len(tables.scaffold_n), "prior_seconds": round(time.time() - t0, 1),
            "prior_bytes": int((out_dir / "priors.pkl").stat().st_size)}


def load_priors(directory):
    """(PriorTables, metric key per row) as saved by build_priors; None when the stage skipped them."""
    from features.f3_cs.priors import PriorTables
    d = Path(directory)
    if not (d / "priors.pkl").exists():
        return None
    return PriorTables.load(d / "priors.pkl"), np.load(d / "prior_keys.npy").tolist()


def run(cfg, workers: int | None = None) -> dict:
    t0 = time.time()
    paths = cfgmod.Paths(cfg)
    out = paths.stage("library")
    workers = workers or cfgmod.n_workers(cfg, "keys")
    keys = load_train_keys(paths)
    structures = pd.read_parquet(paths.work / "split" / "structures.parquet")
    rep = cfg["chem"]["representation"]
    info = {"representation": rep}
    if util.read_json(out / "store" / "library.json") is not None and (out / "store.done").exists():
        util.log(f"library: store already at {out / 'store'}; delete the directory to rebuild")
        info.update(util.read_json(out / "store.done"))
    else:
        util.log(f"library: building from {paths.train} ({workers} processes for structure descriptors)")
        rss0 = util.rss_mb()
        lib = build_library_from_training(paths.train, keys, structures, rep, workers)
        t1 = time.time()
        util.log(f"library: {lib.n_rows:,} rows, {lib.n_struct:,} structures, {lib.pk_mz.size:,} peaks in "
                 f"{util.fmt_seconds(t1 - t0)}; saving the store")
        unkeyed = int(sum(k.startswith("UNKEYED:") for k in lib.struct_key.tolist()))
        missing = set(structures.metric_key) - set(lib.struct_key.tolist())
        if missing:
            raise RuntimeError(f"library: {len(missing)} metric keys of structures.parquet are not library structures")
        sizes = save_store(lib, out / "store")
        sizes.update(build_seconds=round(t1 - t0, 1), save_seconds=round(time.time() - t1, 1), unkeyed_structures=unkeyed,
                     build_rss_mb=round(util.peak_rss_mb() - 0.0, 0), rss_before_mb=round(rss0, 0),
                     rows_by_source={str(s): int(n) for s, n in zip(lib.sources.tolist(), np.bincount(lib.row_src, minlength=len(lib.sources)))})
        util.write_json(out / "store.done", sizes)
        info.update(sizes)
        util.log(f"library: store {sizes['store_bytes'] / 2 ** 30:.2f} GB on disk; peak memory {sizes['build_rss_mb']:,.0f} MB")
        del lib
    if cfg["library"]["build_priors"]:
        if (out / "priors.pkl").exists() and (out / "prior_keys.npy").exists():
            util.log("library: prior tables already built")
        else:
            util.log(f"library: building F3 prior tables over {len(structures):,} structures (about 1.2 ms each)")
            info.update(build_priors(structures, rep, out))
    util.write_stage(paths, "library", cfg, t0, **info)
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m experiments library", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="YAML merged over experiments/default.yaml")
    ap.add_argument("--workers", type=int, default=None, help="processes for structure descriptors (default: workers.keys)")
    args = ap.parse_args(argv)
    run(cfgmod.load(args.config), args.workers)
    return 0
