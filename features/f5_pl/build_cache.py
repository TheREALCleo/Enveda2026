"""Build and cache the F5 Library for the local sample.

    python -m features.f5_pl.build_cache [--proc 4]

Writes data/fe_sample/cache_f5/library.npz and smiles_metric_keys.json (both
git-ignored: derived competition data). Metric keys need RDKit 2026.03.3.
"""
from __future__ import annotations

import json
import sys
import time

from features.common.paths import SAMPLE_DIR
from features.f5_pl.library import Library, build_library

CACHE_DIR = SAMPLE_DIR / "cache_f5"
LIB_NPZ = CACHE_DIR / "library.npz"
KEYS_JSON = CACHE_DIR / "smiles_metric_keys.json"


def load_sample_library() -> Library:
    """The cached sample Library; built on first use."""
    if not LIB_NPZ.exists():
        main([])
    return Library.load(LIB_NPZ)


def main(argv) -> int:
    n_proc = int(argv[argv.index("--proc") + 1]) if "--proc" in argv else 4
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    keys = json.loads(KEYS_JSON.read_text()) if KEYS_JSON.exists() else {}
    t0 = time.time()
    lib = build_library(SAMPLE_DIR / "library.parquet", n_proc=n_proc, key_cache=keys)
    KEYS_JSON.write_text(json.dumps(keys))
    lib.save(LIB_NPZ)
    print(f"rows {lib.n_rows}  structures {lib.n_struct}  peaks {lib.pk_mz.size}  "
          f"seconds {time.time() - t0:.1f}  -> {LIB_NPZ}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
