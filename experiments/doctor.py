"""Stage 1: check the machine and the data, and write the environment record every result carries.

    python -m experiments doctor [--config FILE] [--quick] [--no-gpu]

Checks, each printed as OK, WARN or FAIL (a FAIL makes the exit code 1):

* Python and package versions. RDKit must be exactly 2026.03.3: the metric's tautomer output changes
  between releases, so any other version silently changes which candidates count as correct.
* The metric itself: the documented glucose pair must both give WQZGKKKJIJFFOK.
* The feature code: features/LEDGER.csv and the six compute modules agree on the ranker features.
* Data files and hashes: train.parquet, test.parquet, sample_submission.csv against data-manifest.json;
  the PubChem and COCONUT files against their source_manifest.json. `--quick` skips hashing files
  over 100 MB and says so in the record.
* Free disk at the work and candidate-index directories, memory, cores.
* The GPU: what nvidia-smi reports, then a tiny XGBoost ranker trained with device='cuda'. If the
  build, the driver or the card cannot do it, the reason is printed and training will use the CPU.
* How many rows fit the card (documented layout, see rankers.ellpack_gb), and recommended worker counts.

Writes <work>/env.json. Later stages copy it into their stage.json, and `evaluate` puts the data
version and dependency string into experiments.csv. Run it again whenever the environment changes.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

from experiments import config as cfgmod
from experiments import rankers, util

EXPECTED = {"numpy": "2.3.3", "pandas": "2.3.3", "pyarrow": "25.0.1", "scipy": "1.16.2", "sklearn": "1.9.1",
            "lightgbm": "4.7.0", "xgboost": "3.2.0"}
RDKIT = "2026.03.3"
GLUCOSE = ("OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O", "OCC1OC(O)C(O)C(O)C1O", "WQZGKKKJIJFFOK")
BIG = 100 * 2 ** 20


class Checks:
    def __init__(self):
        self.rows = []

    def add(self, status: str, name: str, detail: str = "") -> None:
        self.rows.append({"status": status, "check": name, "detail": detail})
        util.log(f"doctor: {status:4s} {name}" + (f": {detail}" if detail else ""))

    @property
    def failed(self) -> bool:
        return any(r["status"] == "FAIL" for r in self.rows)


def nvidia_smi() -> dict:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {"present": False, "reason": "nvidia-smi not found on PATH"}
    try:
        out = subprocess.run([exe, "--query-gpu=name,memory.total,memory.free,driver_version", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20)
        line = out.stdout.strip().splitlines()[0]
        name, total, free, driver = [x.strip() for x in line.split(",")]
        return {"present": True, "name": name, "memory_total_mb": float(total), "memory_free_mb": float(free), "driver": driver}
    except Exception as exc:  # noqa: BLE001
        return {"present": False, "reason": f"nvidia-smi failed: {type(exc).__name__}: {exc}"}


def git_state() -> dict:
    exe = shutil.which("git")
    if not exe:
        return {"commit": None, "note": "git not on PATH"}
    try:
        run = lambda *a: subprocess.run([exe, *a], capture_output=True, text=True, timeout=20, cwd=str(cfgmod.REPO_ROOT)).stdout.strip()
        return {"commit": run("rev-parse", "HEAD"), "dirty_files": len([x for x in run("status", "--porcelain").splitlines() if x])}
    except Exception as exc:  # noqa: BLE001
        return {"commit": None, "note": f"{type(exc).__name__}: {exc}"}


def check_file(checks: Checks, path: Path, stated: dict, quick: bool, record: dict) -> None:
    """Size and hash of one file against what a manifest states (sha256, optionally md5, bytes)."""
    name = path.name
    if not path.exists():
        checks.add("FAIL", f"data file {name}", f"missing at {path}")
        record[name] = {"present": False}
        return
    size = path.stat().st_size
    rec = {"present": True, "bytes": size, "path": str(path)}
    if stated.get("bytes") and int(stated["bytes"]) != size:
        checks.add("FAIL", f"data file {name}", f"{size:,} bytes, the manifest says {int(stated['bytes']):,}")
    elif quick and size > BIG:
        rec["hash_checked"] = False
        checks.add("WARN", f"data file {name}", f"{size / 2 ** 30:.2f} GB, size matches; hash skipped (--quick)")
    elif stated.get("sha256"):
        rec["sha256"] = util.file_hash(path, "sha256")
        rec["hash_checked"] = True
        same = rec["sha256"] == stated["sha256"]
        checks.add("OK" if same else "FAIL", f"data file {name}",
                   f"sha256 {'matches' if same else 'DIFFERS from'} the manifest ({rec['sha256'][:16]})")
    else:
        rec["sha256"] = util.file_hash(path, "sha256") if not (quick and size > BIG) else None
        checks.add("WARN", f"data file {name}", "no hash stated in a manifest; recorded only")
    record[name] = rec


def run(cfg, quick: bool = False, no_gpu: bool = False) -> dict:
    import psutil
    t0 = time.time()
    paths = cfgmod.Paths(cfg)
    paths.work.mkdir(parents=True, exist_ok=True)
    checks = Checks()
    env = util.basic_env()
    env["doctor_ran"], env["quick"] = True, bool(quick)
    env["paths"], env["git"] = paths.as_dict(), git_state()

    # --- versions
    v = env["versions"]
    py = sys.version_info
    checks.add("OK" if (py.major, py.minor) == (3, 11) else "WARN", "python", f"{v['python']} (developed on 3.11)")
    checks.add("OK" if v.get("rdkit") == RDKIT else "FAIL", "rdkit",
               f"{v.get('rdkit')}; the metric is pinned to {RDKIT}" + ("" if v.get("rdkit") == RDKIT else " - install exactly that release"))
    for name, want in EXPECTED.items():
        got = str(v.get(name))
        checks.add("OK" if got == want else ("FAIL" if got.startswith("missing") else "WARN"), name,
                   got + ("" if got == want else f" (developed on {want})"))

    # --- metric and feature code
    try:
        from experiments.metric import describe, metric_key
        keys = [metric_key(GLUCOSE[0]), metric_key(GLUCOSE[1]), describe(GLUCOSE[0])["metric_key"]]
        checks.add("OK" if keys == [GLUCOSE[2]] * 3 else "FAIL", "metric key", f"glucose with and without stereo -> {keys}")
    except Exception as exc:  # noqa: BLE001
        checks.add("FAIL", "metric key", f"{type(exc).__name__}: {exc}")
    try:
        from experiments import sets
        from experiments.features import feature_names
        names, led = feature_names(), sets.all_sets()["all"]
        same = set(names) == set(led) and len(names) == len(led)
        checks.add("OK" if same else "FAIL", "feature ledger", f"{len(names)} ranker features in the compute modules, "
                   f"{len(led)} in LEDGER.csv" + ("" if same else " - they differ; run python -m features.tools.build_ledger"))
        priors = set(sets.all_sets()["x:priors"])
        checks.add("OK" if priors == sets.PRIORS_EXPECTED else "WARN", "prior set", f"{len(priors)} features flagged prior")
        env["n_features"] = len(names)
    except Exception as exc:  # noqa: BLE001
        checks.add("FAIL", "feature ledger", f"{type(exc).__name__}: {exc}")

    # --- data
    data: dict = {}
    manifest = util.read_json(cfgmod.REPO_ROOT / "data-manifest.json", {}) or {}
    real_raw = Path(cfg.get("smoke_source_raw") or paths.raw)     # the smoke test trains on a toy slice of this file
    if cfg.get("smoke_source_raw"):
        checks.add("WARN", "toy data", f"paths.raw is a toy slice built by the smoke test ({paths.raw}); "
                   f"the files checked below are the real ones under {real_raw}")
    for name in ("train.parquet", "test.parquet", "sample_submission.csv"):
        stated = (manifest.get("files") or {}).get(name, {})
        if name != "train.parquet" and not (real_raw / name).exists():
            checks.add("WARN", f"data file {name}", "not present (only train.parquet is needed by the harness)")
            continue
        check_file(checks, real_raw / name, stated, quick, data)
    pm = util.read_json(paths.pubchem / "source_manifest.json", {}) or {}
    for name in ("CID-SMILES.gz", "CID-Mass.gz"):
        check_file(checks, paths.pubchem / name, (pm.get("files") or {}).get(name, {}), quick, data)
    cm = util.read_json(paths.coconut / "source_manifest.json", {}) or {}
    zips = sorted(paths.coconut.glob("coconut_csv*.zip")) if paths.coconut.exists() else []
    if zips:
        check_file(checks, zips[-1], {"sha256": cm.get("sha256"), "bytes": cm.get("bytes")}, quick, data)
    else:
        checks.add("FAIL", "data file coconut_csv*.zip", f"none under {paths.coconut}")
    dev = paths.dev_sample_labels
    checks.add("OK", "development sample", f"{dev}" if dev.exists() else
               "query_labels.parquet not here: the 400 structures will be re-derived from train.parquet (same seed)")
    env["data"] = data

    # --- machine
    vm = psutil.virtual_memory()
    env["ram_available_gb"] = round(vm.available / 2 ** 30, 1)
    for label, where in (("work directory", paths.work), ("candidate index directory", paths.cand_db)):
        probe = where
        while not probe.exists():
            probe = probe.parent
        free = shutil.disk_usage(probe).free / 2 ** 30
        need = 12.0 if label == "work directory" else 13.0      # scaled from toy runs: library store, features, index
        checks.add("OK" if free >= need else "WARN", f"disk at {label}", f"{free:.0f} GB free at {probe} "
                   f"(a full run needs about {need:.0f} GB there, estimated)")
        env[f"disk_free_gb_{label.split()[0]}"] = round(free, 1)
    checks.add("OK" if vm.total / 2 ** 30 >= 30 else "WARN", "memory", f"{vm.total / 2 ** 30:.1f} GB total, "
               f"{vm.available / 2 ** 30:.1f} GB available (the full library build peaks near 12 GB, estimated)")
    rec = cfgmod.recommend_workers()
    env["recommended_workers"] = rec
    checks.add("OK", "workers", f"{env['cores_physical']} physical cores -> keys {rec['keys']}, features {rec['features']} "
               f"(min of cores - 1 and (available GB - 6 shared) / 1.2 private each, estimated), train threads {rec['train_threads']}")

    # --- GPU
    env["gpu"] = nvidia_smi()
    if env["gpu"].get("present"):
        g = env["gpu"]
        checks.add("OK", "GPU", f"{g['name']}, {g['memory_total_mb'] / 1024:.1f} GB ({g['memory_free_mb'] / 1024:.1f} GB free), driver {g['driver']}")
    else:
        checks.add("WARN", "GPU", env["gpu"].get("reason", "none"))
    if no_gpu:
        env["gpu_probe"] = {"ok": False, "reason": "skipped (--no-gpu)"}
    else:
        probe = rankers.gpu_probe(rec["train_threads"])
        env["gpu_probe"] = probe
        checks.add("OK" if probe["ok"] else "WARN", "GPU training",
                   f"XGBoost {probe.get('xgboost')} trained a ranker on the card in {probe['seconds']} s" if probe["ok"] else
                   f"{probe['reason']} -> rankers will train on {rec['train_threads']} CPU threads")
    budget = float(cfg["train"]["gpu_memory_budget_gb"])
    n = env.get("n_features", 426)
    n_views = n + 3 * 287
    env["gpu_rows_that_fit"] = {"budget_gb": budget, f"{n}_columns": rankers.max_rows_for(budget, n),
                                f"{n_views}_columns_with_views": rankers.max_rows_for(budget, n_views)}
    checks.add("OK", "GPU memory arithmetic", f"in {budget:g} GB: {rankers.max_rows_for(budget, n):,} training rows at {n} columns, "
               f"{rankers.max_rows_for(budget, n_views):,} at {n_views} (all views); estimate from the documented bin layout")

    env["checks"] = checks.rows
    env["status"] = "FAIL" if checks.failed else "OK"
    env["doctor_seconds"] = round(time.time() - t0, 1)
    util.write_json(paths.work / "env.json", env)
    util.log(f"doctor: {env['status']}; environment record at {paths.work / 'env.json'}")
    return env


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m experiments doctor", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="YAML merged over experiments/default.yaml")
    ap.add_argument("--quick", action="store_true", help="skip hashing files over 100 MB")
    ap.add_argument("--no-gpu", action="store_true", help="skip the GPU training check")
    args = ap.parse_args(argv)
    env = run(cfgmod.load(args.config), args.quick, args.no_gpu)
    return 1 if env["status"] == "FAIL" else 0
