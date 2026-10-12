"""Stage 4: one candidate pool per molecule, drawn without looking at the label.

    python -m experiments pools [--config FILE] [--workers N] [--rebuild-index]

For each pseudo-molecule the neutral mass is estimated from its spectra alone (median over spectra of
features.common.chem.neutral_mass(precursor_mz, adduct)) and candidates are everything within
pools.window_ppm of it in three tiers:

    train     structures of train.parquet (all have reference spectra)      up to pools.max_train
    coconut   COCONUT structures                                            up to pools.max_coconut
    pubchem   PubChem structures, uniform over distinct 2D structures       pools.n_pubchem

A tier larger than its cap is sampled uniformly; every sampled candidate records how many window
structures it stands for (`ht_weight`), so evaluation can extrapolate a rank to the whole window.
The policy never reads the true structure or its formula: same-formula isomers enter in the
proportion the window holds them, which keeps formula-share features honest. Then the truth is added
once, the official metric key is computed for the selected candidates only (cached, parallel), and
the pool is deduplicated by that key with the truth first, so tautomer and stereo copies of the truth
in PubChem or COCONUT cannot sit beside it as decoys.

Decoys must be keyable, net-neutral, unlabelled, within pools.max_heavy_atoms and made of
pools.allowed_elements; the truth is exempt and `truth_passes_filters` records whether it would pass.
With chem.representation = canonical every candidate, truth included, is written as the metric's
canonical tautomer, so the source database cannot be read off the way a structure is drawn.

Writes <work>/pools/: pools.parquet (one row per molecule and candidate: cand_key, smiles, tier,
is_true, same_formula, in_train, n_train_rows, ht_weight), pool_stats.parquet (per molecule: mass
estimate, whether the truth lies in the window, window sizes per tier, how many candidates have
reference spectra), and the candidate index under paths.cand_db (see experiments/candidates.py).
"""
from __future__ import annotations

import argparse
import math
import time

import numpy as np
import pandas as pd

from experiments import candidates as cands
from experiments import config as cfgmod
from experiments import util
from experiments.keys import KeyCache
from experiments.split import load_split
from features.common import chem

TIERS = ("truth", "train", "coconut", "pubchem")
_ELEMENT = __import__("re").compile(r"([A-Z][a-z]?)")


def neutral_mass_estimate(spectra: pd.DataFrame) -> float:
    """Median neutral mass implied by a molecule's spectra; test columns only (precursor_mz, adduct)."""
    masses = []
    for pmz, adduct in zip(spectra["precursor_mz"], spectra["adduct"]):
        try:
            m = chem.neutral_mass(float(pmz), adduct)
        except (ValueError, TypeError, ZeroDivisionError, AttributeError):
            continue
        if np.isfinite(m) and m > 0:
            masses.append(m)
    return float(np.median(masses)) if masses else float("nan")


def _take(rng, n_items: int, n_take: int) -> np.ndarray:
    if n_items <= n_take:
        return np.arange(n_items)
    return np.sort(rng.choice(n_items, size=n_take, replace=False))


def select_candidates(mol: dict, mass_est: float, train: dict, index: dict, pcfg, seed: int):
    """Label-free selection for one molecule. Returns (rows, stats).

    mol: molecule_id, metric_key, stored_keys ('|'-joined inchikey14), formula. The truth's key and
    stored keys are used for two things only: to leave the truth out of the tiers (it is added once,
    first) and to record whether COCONUT lists it. train: arrays mass (ascending) and key.
    index: {'coconut': CandIndex, 'pubchem': CandIndex}.
    """
    rng = np.random.default_rng(util.stable_seed(seed, "pool", mol["molecule_id"]))
    ppm = float(pcfg["window_ppm"])
    rows = [dict(tier="truth", cand_key=mol["metric_key"], src_smiles=None, ident=mol["metric_key"], weight=1.0)]
    stats = dict(molecule_id=mol["molecule_id"], mass_est=mass_est, w_train=0, w_coconut=0, w_coconut_raw=0,
                 w_pubchem=0, w_pubchem_raw=0, w_pubchem_same_formula=0, w_coconut_same_formula=0, truth_in_coconut=False)
    if not np.isfinite(mass_est):
        return rows, stats
    d = mass_est * ppm * 1e-6

    lo, hi = np.searchsorted(train["mass"], [mass_est - d, mass_est + d])
    keys = train["key"][lo:hi]
    keys = keys[keys != mol["metric_key"]]
    stats["w_train"] = int(keys.size)
    pick = _take(rng, keys.size, int(pcfg["max_train"]))
    for k in keys[pick]:
        rows.append(dict(tier="train", cand_key=k, src_smiles=None, ident=k, weight=keys.size / max(pick.size, 1)))

    truth_fhash = cands.hash_strings([mol.get("formula") or ""])[0]
    truth_proxies = set(cands.hash_strings([k for k in str(mol.get("stored_keys") or "").split("|") if k]).tolist())
    for name, cap in (("coconut", int(pcfg["max_coconut"])),
                      ("pubchem", int(math.ceil(int(pcfg["n_pubchem"]) * float(pcfg["pubchem_oversample"]))))):
        idx = index.get(name)
        if idx is None or cap <= 0:
            continue
        i0, i1 = idx.window(mass_est, ppm)
        stats[f"w_{name}_raw"] = i1 - i0
        if i1 <= i0:
            continue
        proxy = np.asarray(idx.proxy[i0:i1])
        uniq, first = np.unique(proxy, return_index=True)
        if name == "coconut" and truth_proxies:
            is_truth = np.isin(uniq, np.fromiter(truth_proxies, dtype=np.uint64))
            stats["truth_in_coconut"] = bool(is_truth.any())
            first = first[~is_truth]
        first = np.sort(first)
        stats[f"w_{name}"] = int(first.size)
        same = np.asarray(idx.fhash[i0:i1]) == truth_fhash
        stats[f"w_{name}_same_formula"] = int(np.unique(proxy[same]).size)
        pick = _take(rng, first.size, cap)
        pick = pick[rng.permutation(pick.size)]          # sampled order, so a later trim stays uniform
        for p in first[pick]:
            rows.append(dict(tier=name, cand_key=None, src_smiles=idx.smiles(i0 + int(p)), ident=str(int(idx.ident[i0 + int(p)])),
                             weight=first.size / max(pick.size, 1)))
    return rows, stats


def _elements_ok(formula, allowed: set) -> bool:
    return isinstance(formula, str) and bool(formula) and set(_ELEMENT.findall(formula)) <= allowed


def finalize_pool(mol: dict, rows: list, info: dict, structures: dict, pcfg, representation: str):
    """Key, filter and deduplicate one molecule's selection. Returns (pool rows, drop counts).

    info: SMILES -> key record (experiments.metric.describe) for coconut and pubchem rows.
    structures: metric key -> record of a training structure (smiles, canon_smiles, formula, ...).
    The truth is row 0 and is never dropped; a decoy with the truth's key is the truth and is dropped.
    """
    allowed = set(pcfg["allowed_elements"])
    drops = dict(unkeyed=0, charged=0, isotope=0, too_large=0, elements=0, duplicate=0, duplicate_of_truth=0, trimmed=0)
    seen, out, n_pubchem, pub_examined = set(), [], 0, 0
    pub_drawn = sum(r["tier"] == "pubchem" for r in rows)
    truth_formula = mol.get("formula")
    for r in rows:
        if r["tier"] == "pubchem":
            if n_pubchem >= int(pcfg["n_pubchem"]):
                drops["trimmed"] += 1        # drawn as a reserve against duplicates, not needed
                continue
            pub_examined += 1
        if r["tier"] in ("truth", "train"):
            rec = structures.get(r["cand_key"])
            if rec is None:
                if r["tier"] == "truth":
                    raise KeyError(f"truth {r['cand_key']} of {mol['molecule_id']} is not a training structure")
                drops["unkeyed"] += 1
                continue
            key, src = r["cand_key"], rec["smiles"]
        else:
            rec = info.get(r["src_smiles"])
            key, src = (rec or {}).get("metric_key"), r["src_smiles"]
        if r["tier"] != "truth":
            if rec is None or not isinstance(key, str) or not key:
                drops["unkeyed"] += 1
                continue
            if key == mol["metric_key"]:
                drops["duplicate_of_truth"] += 1
                continue
            if key in seen:
                drops["duplicate"] += 1
                continue
            if pcfg["drop_charged"] and int(rec.get("charge") or 0) != 0:
                drops["charged"] += 1
                continue
            if pcfg["drop_isotope_labelled"] and bool(rec.get("has_isotope")):
                drops["isotope"] += 1
                continue
            if int(rec.get("heavy_atoms") or 0) > int(pcfg["max_heavy_atoms"]):
                drops["too_large"] += 1
                continue
            if not _elements_ok(rec.get("formula"), allowed):
                drops["elements"] += 1
                continue
            if r["tier"] == "pubchem":
                n_pubchem += 1
        seen.add(key)
        canon = rec.get("canon_smiles")
        smiles = canon if (representation == "canonical" and isinstance(canon, str) and canon) else src
        train_rec = structures.get(key)
        out.append(dict(molecule_id=mol["molecule_id"], cand_key=key, smiles=smiles, src_smiles=src, tier=r["tier"],
                        ident=str(r["ident"]), is_true=r["tier"] == "truth", formula=rec.get("formula"),
                        same_formula=bool(rec.get("formula") == truth_formula), mono_mass=rec.get("mono_mass"),
                        in_train=train_rec is not None, n_train_rows=int(train_rec["n_rows"]) if train_rec else 0,
                        ht_weight=float(r["weight"])))
    if pub_examined and pub_drawn > pub_examined:
        # the reserve was not examined: each examined candidate stands for more of the window
        for row in out:
            if row["tier"] == "pubchem":
                row["ht_weight"] *= pub_drawn / pub_examined
    return out, drops


def truth_passes(mol: dict, pcfg) -> bool:
    return (int(mol.get("charge") or 0) == 0 or not pcfg["drop_charged"]) \
        and int(mol.get("heavy_atoms") or 0) <= int(pcfg["max_heavy_atoms"]) \
        and _elements_ok(mol.get("formula"), set(pcfg["allowed_elements"]))


def check_pools(pools: pd.DataFrame, mols: pd.DataFrame) -> None:
    """Truth present exactly once per pool, no duplicate keys, every molecule has a pool."""
    n_true = pools.groupby("molecule_id").is_true.sum()
    if not (n_true.reindex(mols.molecule_id).fillna(0) == 1).all():
        raise AssertionError("every pool must hold its true structure exactly once")
    if pools.duplicated(["molecule_id", "cand_key"]).any():
        raise AssertionError("a pool holds one metric key twice")
    truth = pools[pools.is_true].set_index("molecule_id").cand_key
    if not (truth.reindex(mols.molecule_id).to_numpy() == mols.metric_key.to_numpy()).all():
        raise AssertionError("the row flagged true is not the molecule's metric key")
    if pools.smiles.isna().any() or pools.cand_key.isna().any():
        raise AssertionError("a candidate lacks a SMILES or a key")


def summarize(pools: pd.DataFrame, stats: pd.DataFrame, mols: pd.DataFrame) -> dict:
    g = pools.groupby("molecule_id")
    size = g.size()
    decoys = pools[~pools.is_true]
    q = lambda s: {k: float(v) for k, v in s.quantile([0.1, 0.5, 0.9]).round(1).items()}
    per = pd.DataFrame({"size": size, "with_ref": g.in_train.sum(), "same_formula_decoys": g.same_formula.sum() - 1})
    charged = pools.assign(charged_atom=pools.smiles.str.contains(r"[+-]", regex=True))
    out = {
        "molecules": int(len(size)), "pairs": int(len(pools)),
        "pool_size_quantiles": q(size), "candidates_with_reference_spectra_quantiles": q(per.with_ref),
        "same_formula_decoys_quantiles": q(per.same_formula_decoys),
        "decoys_by_tier": {k: int(v) for k, v in decoys.tier.value_counts().items()},
        "decoy_share_with_reference_spectra": round(float(decoys.in_train.mean()), 4) if len(decoys) else None,
        "truth_in_window": round(float(stats.truth_in_window.mean()), 4),
        "truth_passes_filters": round(float(stats.truth_passes_filters.mean()), 4),
        "truth_in_coconut": {str(k): round(float(v), 3) for k, v in
                             stats.join(mols.set_index("molecule_id").stratum, on="molecule_id")
                             .groupby("stratum").truth_in_coconut.mean().items()},
        "window_size_quantiles": {c: q(stats[c]) for c in ("w_train", "w_coconut", "w_pubchem", "w_pubchem_same_formula")},
        "share_with_a_charged_atom": {f"{'truth' if t else 'decoy'}:{tier}": round(float(v), 4)
                                      for (t, tier), v in charged.groupby(["is_true", "tier"]).charged_atom.mean().items()},
    }
    return out


def load_pools(paths) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = paths.work / "pools"
    if not (d / "pools.parquet").exists():
        raise FileNotFoundError(f"{d / 'pools.parquet'} is missing: run `python -m experiments pools` first")
    return pd.read_parquet(d / "pools.parquet"), pd.read_parquet(d / "pool_stats.parquet")


def run(cfg, workers: int | None = None, rebuild_index: bool = False) -> dict:
    t0 = time.time()
    paths = cfgmod.Paths(cfg)
    out = paths.stage("pools")
    pcfg, seed = cfg["pools"], int(cfg["seed"])
    workers = workers or cfgmod.n_workers(cfg, "keys")
    mols, queries = load_split(paths)
    structures = pd.read_parquet(paths.work / "split" / "structures.parquet")
    index = cands.ensure_indices(paths, pcfg, rebuild_index)
    train = {"mass": structures.mono_mass.to_numpy(np.float64), "key": structures.metric_key.to_numpy(object)}
    if not np.all(np.diff(train["mass"][np.isfinite(train["mass"])]) >= 0):
        raise RuntimeError("structures.parquet is not sorted by mass")
    struct_rec = structures.set_index("metric_key").to_dict("index")
    stored = structures.set_index("metric_key").stored_keys

    mass_est = {mid: neutral_mass_estimate(sub) for mid, sub in queries.groupby("molecule_id", sort=False)}
    selections, stat_rows = {}, []
    prog = util.Progress(len(mols), "pools: selecting", "molecules")
    for rec in mols.to_dict("records"):
        rec["stored_keys"] = stored.get(rec["metric_key"], "")
        m = mass_est.get(rec["molecule_id"], float("nan"))
        rows, stats = select_candidates(rec, m, train, index, pcfg, seed)
        truth_mass = float(rec["mono_mass"])
        stats["truth_mass"] = truth_mass
        stats["truth_ppm"] = (truth_mass - m) / m * 1e6 if np.isfinite(m) else float("nan")
        stats["truth_in_window"] = bool(np.isfinite(m) and abs(stats["truth_ppm"]) <= float(pcfg["window_ppm"]))
        stats["truth_passes_filters"] = truth_passes(rec, pcfg)
        selections[rec["molecule_id"]] = rows
        stat_rows.append(stats)
        prog.update()
    prog.finish()

    need = pd.unique(pd.Series([r["src_smiles"] for rows in selections.values() for r in rows if r["src_smiles"]], dtype=object))
    cache = KeyCache(paths.stage("keys") / "candidates")
    util.log(f"pools: {len(need):,} distinct candidate SMILES from PubChem and COCONUT; {len(cache):,} keys cached")
    table = cache.ensure(need, workers, "pools: candidate keys")
    info = table.set_index("smiles").to_dict("index")

    pool_rows, drops_total = [], {}
    extra = []
    for rec in mols.to_dict("records"):
        rows, drops = finalize_pool(rec, selections[rec["molecule_id"]], info, struct_rec, pcfg, cfg["chem"]["representation"])
        pool_rows.extend(rows)
        for k, v in drops.items():
            drops_total[k] = drops_total.get(k, 0) + v
        tiers = pd.Series([r["tier"] for r in rows]).value_counts()
        extra.append(dict(molecule_id=rec["molecule_id"], n_candidates=len(rows), n_train=int(tiers.get("train", 0)),
                          n_coconut=int(tiers.get("coconut", 0)), n_pubchem=int(tiers.get("pubchem", 0)),
                          n_with_reference_spectra=int(sum(r["in_train"] for r in rows)),
                          n_same_formula_decoys=int(sum(r["same_formula"] and not r["is_true"] for r in rows))))
    pools = pd.DataFrame(pool_rows)
    stats = pd.DataFrame(stat_rows).merge(pd.DataFrame(extra), on="molecule_id")
    check_pools(pools, mols)
    util.write_parquet(pools, out / "pools.parquet")
    util.write_parquet(stats, out / "pool_stats.parquet")
    summary = summarize(pools, stats, mols)
    summary.update(dropped_after_keying=drops_total, representation=cfg["chem"]["representation"],
                   index={k: {"records": len(v), "counts": v.meta.get("counts"), "filters": v.meta.get("filters"),
                              "files": v.meta.get("files")} for k, v in index.items()},
                   policy={k: pcfg[k] for k in ("window_ppm", "max_train", "max_coconut", "n_pubchem", "pubchem_oversample",
                                                "max_heavy_atoms")})
    util.log(f"pools: {summary['pairs']:,} candidates for {summary['molecules']:,} molecules; pool size 10/50/90%: "
             f"{list(summary['pool_size_quantiles'].values())}; decoys by tier {summary['decoys_by_tier']}; "
             f"{100 * (summary['decoy_share_with_reference_spectra'] or 0):.1f}% of decoys have reference spectra")
    # a source that contributes nothing must be loud, not a silent "the features did not help" (data.md, static caches)
    summary["molecules_without_candidates_from"] = {
        tier: round(float((stats[f"w_{tier}"] == 0).mean()), 4) for tier in ("train", "coconut", "pubchem")}
    for tier, share in summary["molecules_without_candidates_from"].items():
        if share > 0.5 or summary["decoys_by_tier"].get(tier, 0) == 0:
            util.log("=" * 78)
            util.log(f"pools: WARNING: the {tier} tier has no candidate in the mass window of {100 * share:.0f}% of molecules "
                     f"({summary['decoys_by_tier'].get(tier, 0):,} decoys in all). Check the index under {paths.cand_db} "
                     "(pools.pubchem_max_lines / coconut_max_rows should be null for a real run) before reading any result.")
            util.log("=" * 78)
    util.log(f"pools: truth inside the {pcfg['window_ppm']} ppm window for {100 * summary['truth_in_window']:.1f}% of molecules; "
             f"same-formula decoys per pool 10/50/90%: {list(summary['same_formula_decoys_quantiles'].values())}; "
             f"dropped after keying: {drops_total}")
    util.write_stage(paths, "pools", cfg, t0, **summary)
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m experiments pools", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="YAML merged over experiments/default.yaml")
    ap.add_argument("--workers", type=int, default=None, help="processes for metric keys (default: workers.keys)")
    ap.add_argument("--rebuild-index", action="store_true", help="rebuild the PubChem and COCONUT indices")
    args = ap.parse_args(argv)
    run(cfgmod.load(args.config), args.workers, args.rebuild_index)
    return 0
