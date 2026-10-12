"""Shared plumbing: logging with rates, atomic writes, hashing, a resumable process pool, stage records."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")


def set_numeric_threads(n: int) -> None:
    """Set the BLAS and OpenMP thread variables. Call before numpy is imported; children inherit them."""
    for var in THREAD_VARS:
        os.environ[var] = str(n)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fmt_seconds(s: float) -> str:
    if s != s or s == float("inf"):
        return "?"
    s = int(max(s, 0))
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


class Progress:
    """Prints done/total, the rate and the time left, at most every `every` seconds."""

    def __init__(self, total: float, label: str, unit: str = "items", every: float = 15.0):
        self.total, self.label, self.unit, self.every = float(total), label, unit, every
        self.done, self.t0 = 0.0, time.time()
        self.last = self.t0                      # the first line comes after `every` seconds, when a rate means something

    def update(self, n: float = 1.0, extra: str = "", force: bool = False) -> None:
        self.done += n
        now = time.time()
        if not force and now - self.last < self.every and self.done < self.total:
            return
        self.last = now
        elapsed = max(now - self.t0, 1e-9)
        rate = self.done / elapsed
        left = (self.total - self.done) / rate if rate > 0 else float("inf")
        pct = 100.0 * self.done / self.total if self.total else 100.0
        log(f"{self.label}: {self.done:,.0f}/{self.total:,.0f} {self.unit} ({pct:.1f}%), "
            f"{rate:,.1f} {self.unit}/s, elapsed {fmt_seconds(elapsed)}, left {fmt_seconds(left)}"
            + (f", {extra}" if extra else ""))

    def finish(self, extra: str = "") -> float:
        elapsed = time.time() - self.t0
        log(f"{self.label}: done, {self.done:,.0f} {self.unit} in {fmt_seconds(elapsed)}"
            + (f", {extra}" if extra else ""))
        return elapsed


# ----------------------------------------------------------------------------- files
def write_json(path, obj) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, default=_jsonable), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def json_roundtrip(obj):
    """The object as it comes back from JSON (tuples become lists, numpy scalars become numbers)."""
    return json.loads(json.dumps(obj, sort_keys=True, default=_jsonable))


def _jsonable(o):
    import numpy as np
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    return str(o)


def write_parquet(df, path, **kwargs) -> None:
    """Write to a temporary name, then rename: a killed run never leaves a half-written chunk."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False, **kwargs)
    os.replace(tmp, path)


def file_hash(path, algo: str = "sha256", label: str | None = None) -> str:
    h = hashlib.new(algo)
    size = Path(path).stat().st_size
    prog = Progress(size / 2 ** 20, label or f"{algo} {Path(path).name}", "MB", every=20.0) if size > 2 ** 28 else None
    with open(path, "rb") as fh:
        while True:
            block = fh.read(8 * 2 ** 20)
            if not block:
                break
            h.update(block)
            if prog:
                prog.update(len(block) / 2 ** 20)
    return h.hexdigest()


def stable_hash(*parts, n: int = 10) -> str:
    return hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()[:n]


def stable_seed(*parts) -> int:
    """A 63-bit seed from a base seed and ids, independent of processing order."""
    return int.from_bytes(hashlib.blake2b("|".join(str(p) for p in parts).encode(), digest_size=8).digest(),
                          "little") >> 1


def rss_mb() -> float:
    import psutil
    return psutil.Process().memory_info().rss / 2 ** 20


def peak_rss_mb() -> float:
    import psutil
    info = psutil.Process().memory_info()
    return getattr(info, "peak_wset", info.rss) / 2 ** 20


# ----------------------------------------------------------------------------- environment record
def versions() -> dict:
    out = {"python": platform.python_version()}
    for name in ("numpy", "pandas", "pyarrow", "scipy", "rdkit", "sklearn", "lightgbm", "xgboost", "yaml", "psutil"):
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", "?")
        except Exception as exc:  # reported, not fatal: doctor decides what is required
            out[name] = f"missing ({type(exc).__name__})"
    return out


def basic_env() -> dict:
    import psutil
    vm = psutil.virtual_memory()
    return {"recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "platform": platform.platform(),
            "machine": platform.machine(), "processor": platform.processor(),
            "cores_physical": psutil.cpu_count(logical=False), "cores_logical": psutil.cpu_count(),
            "ram_gb": round(vm.total / 2 ** 30, 1), "versions": versions(), "doctor_ran": False}


def env_record(paths) -> dict:
    """doctor's record when it exists, otherwise a minimal one that says doctor did not run."""
    rec = read_json(Path(paths.work) / "env.json")
    return rec if rec else basic_env()


def write_stage(paths, stage: str, cfg: dict, t0: float, **info) -> dict:
    """<work>/<stage>/stage.json: what ran, on what, how long. Later result files copy `env` and `data`."""
    from experiments.config import config_hash
    env = env_record(paths)
    rec = {"stage": stage, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "runtime_s": round(time.time() - t0, 1), "config_hash": config_hash(cfg), "run_name": cfg.get("run_name"),
           "seed": cfg.get("seed"), "env": env, "argv": sys.argv[1:], **info}
    write_json(paths.stage(stage) / "stage.json", rec)
    return rec


def dependencies_string(env: dict) -> str:
    v = env.get("versions", {})
    return "; ".join(f"{k} {v[k]}" for k in ("python", "rdkit", "numpy", "pandas", "pyarrow", "scipy", "sklearn",
                                              "xgboost", "lightgbm") if k in v)


# ----------------------------------------------------------------------------- process pool
def run_pool(fn, tasks, workers: int, label: str, total_units: float | None = None, unit: str = "tasks",
             units_of=None, initializer=None, initargs=(), on_result=None, max_pending: int | None = None):
    """Run fn(task) for every task, in `workers` spawned processes (inline when workers <= 1).

    tasks may be a generator; at most max_pending are in flight, so large task payloads are not all
    pickled at once. A task that raises is reported and collected; the others still run. Returns
    (results in completion order, failures as (task repr, error)). Callers write each task's output
    to disk inside fn, so a rerun after a failure or a kill redoes only what is missing.
    """
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
    from concurrent.futures.process import BrokenProcessPool
    tasks = iter(tasks)
    prog = Progress(total_units if total_units is not None else 0, label, unit)
    results, failures = [], []

    def _done(task, res=None, err=None):
        if err is not None:
            failures.append((repr(task)[:200], f"{type(err).__name__}: {err}"))
            log(f"{label}: FAILED task {repr(task)[:120]}: {type(err).__name__}: {err}")
        else:
            results.append(res)
            if on_result is not None:
                on_result(res)
        prog.update(units_of(task) if units_of else 1.0)

    if workers <= 1:
        if initializer is not None:
            initializer(*initargs)
        for task in tasks:
            try:
                _done(task, fn(task))
            except Exception as exc:  # noqa: BLE001 - reported with the task, then the run goes on
                _done(task, err=exc)
        prog.finish()
        return results, failures

    max_pending = max_pending or workers * 3
    with ProcessPoolExecutor(max_workers=workers, initializer=initializer, initargs=initargs) as pool:
        pending = {}
        exhausted = False
        while True:
            while not exhausted and len(pending) < max_pending:
                try:
                    task = next(tasks)
                except StopIteration:
                    exhausted = True
                    break
                try:
                    pending[pool.submit(fn, task)] = task
                except BrokenProcessPool as exc:
                    exhausted = True
                    failures.append(("worker pool", "a worker process died (out of memory or a native crash): rerun to "
                                     f"continue from the finished chunks, with fewer workers if memory was short ({exc})"))
                    log(f"{label}: {failures[-1][1]}")
                    break
            if not pending:
                break
            done, _ = wait(list(pending), return_when=FIRST_COMPLETED)
            for fut in done:
                task = pending.pop(fut)
                try:
                    _done(task, fut.result())
                except Exception as exc:  # noqa: BLE001
                    _done(task, err=exc)
    prog.finish()
    return results, failures
