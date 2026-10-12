"""Configuration: experiments/default.yaml deep-merged with the file given by --config.

Paths come from the config or from environment variables, never from this machine:

    ENVEDA_WORK          output directory (paths.work)
    ENVEDA_RAW_DIR       directory holding train.parquet (read by features.common.paths.raw_dir)
    ENVEDA_PUBCHEM_DIR   CID-SMILES.gz and CID-Mass.gz
    ENVEDA_COCONUT_DIR   coconut_csv-*.zip
    ENVEDA_CAND_DB       candidate index (shared between runs; about 12 GB for all of PubChem, estimated)
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_YAML = Path(__file__).with_name("default.yaml")
SMOKE_YAML = Path(__file__).with_name("smoke.yaml")


class Cfg(dict):
    """A dict whose keys are also attributes; nested dicts become Cfg on read."""

    def __getattr__(self, name):
        try:
            value = self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc
        return Cfg(value) if isinstance(value, dict) and not isinstance(value, Cfg) else value

    def __setattr__(self, name, value):
        self[name] = value


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (over or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load(path=None, overrides: dict | None = None) -> Cfg:
    """Defaults, then the file at `path` (if any), then `overrides` (a nested dict)."""
    cfg = yaml.safe_load(DEFAULT_YAML.read_text(encoding="utf-8"))
    if path:
        cfg = deep_merge(cfg, yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
    if overrides:
        cfg = deep_merge(cfg, overrides)
    cfg["_config_file"] = str(path) if path else ""
    return Cfg(cfg)


def _abs(value) -> Path:
    p = Path(value)
    return p if p.is_absolute() else REPO_ROOT / p


class Paths:
    """Resolved locations. Stage directories are created on first use."""

    def __init__(self, cfg: Cfg):
        from features.common.paths import raw_dir
        p = cfg["paths"]
        self.work = _abs(os.environ.get("ENVEDA_WORK") or p["work"])
        self.raw = _abs(p["raw"]) if p.get("raw") else raw_dir()
        self.pubchem = _abs(os.environ.get("ENVEDA_PUBCHEM_DIR") or p.get("pubchem") or self.raw.parent / "pubchem")
        self.coconut = _abs(os.environ.get("ENVEDA_COCONUT_DIR") or p.get("coconut") or self.raw.parent / "coconut")
        self.cand_db = _abs(os.environ.get("ENVEDA_CAND_DB") or p.get("cand_db") or self.work.parent / "cand_db")
        self.dev_sample_labels = (_abs(p["dev_sample_labels"]) if p.get("dev_sample_labels")
                                  else REPO_ROOT / "data" / "fe_sample" / "query_labels.parquet")
        self.train = self.raw / "train.parquet"

    def stage(self, name: str) -> Path:
        d = self.work / name
        d.mkdir(parents=True, exist_ok=True)
        return d

    def as_dict(self) -> dict:
        return {k: str(v) for k, v in vars(self).items()}


def config_hash(cfg: dict, keys=None) -> str:
    """Short stable hash of (part of) a config, for run ids and for detecting a changed plan."""
    part = {k: cfg[k] for k in keys} if keys else {k: v for k, v in cfg.items() if not str(k).startswith("_")}
    return hashlib.sha1(json.dumps(part, sort_keys=True, default=str).encode()).hexdigest()[:10]


def n_workers(cfg: Cfg, kind: str) -> int:
    """Worker processes for 'keys' or 'features'. 'auto' reads doctor's recommendation when there is one."""
    value = cfg["workers"].get(kind, "auto")
    if value not in (None, "auto"):
        return max(1, int(value))
    env = Paths(cfg).work / "env.json"
    if env.exists():
        try:
            rec = json.loads(env.read_text(encoding="utf-8")).get("recommended_workers", {})
            if rec.get(kind):
                return max(1, int(rec[kind]))
        except (ValueError, OSError):
            pass
    return recommend_workers()[kind]


def recommend_workers(per_feature_worker_gb: float = 1.2, shared_gb: float = 6.0) -> dict:
    """Worker counts from physical cores and free memory (the reasoning is in doctor's output)."""
    import psutil
    cores = psutil.cpu_count(logical=False) or os.cpu_count() or 1
    free_gb = psutil.virtual_memory().available / 2 ** 30
    by_cpu = max(1, cores - 1)
    by_ram = max(1, int((free_gb - shared_gb) / per_feature_worker_gb))
    return {"keys": by_cpu, "features": max(1, min(by_cpu, by_ram)), "train_threads": cores}


def train_threads(cfg: Cfg) -> int:
    value = cfg["workers"].get("train_threads", "auto")
    if value not in (None, "auto"):
        return max(1, int(value))
    import psutil
    return psutil.cpu_count(logical=False) or os.cpu_count() or 1
