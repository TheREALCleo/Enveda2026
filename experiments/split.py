"""Stage 3: query pseudo-molecules, structure-disjoint folds, final holdout.

    python -m experiments split [--config FILE]

Queries are timsTOF structures (enveda-180 and enveda-np-examples) under the ten test adducts, one
pseudo-molecule per (source library, metric key). Each gets 1 to 16 spectra drawn to follow the hosts'
description of the hidden test (median 3), in the exact test.parquet schema. Spectra a structure has
beyond the drawn ones stay in the reference library and are hidden by the exclusion map at feature time.

Folds (column `fold` of molecules.parquet), assigned per metric key so no structure is in two folds,
whatever source library or stored key it appears under:

    -1      train-only: trained on by every model, never scored
     0      final holdout: scored only by `evaluate --final`; no ablation ever reads it
     1..K   cross-validation: every one of these molecules is scored by a model that never trained on it

Strata, reported separately everywhere: `np` (enveda-np-examples), `e180_xref` (Enveda-180 structures
that also have spectra in another source library, so a class-1 regime exists for them) and `e180`.
Only 45 natural-product structures are outside the development sample, so by default all of them go
to cross-validation and the holdout holds Enveda-180 structures only (split.holdout_fraction.np).

The 400 development-sample structures (features/tools/build_sample.py) are the molecules the feature
families chose their matching settings on. They always carry their own strata, `np_dev` and
`e180_dev`, and split.dev_sample decides what is done with them:

    score_flagged (default)  they are dealt into the cross-validation folds 1..K like the others,
                             structure-disjoint, and scored out of fold, but only ever reported as
                             `np_dev` and `e180_dev`: never pooled into `np`, `e180`, `e180_xref` or `all`
    train_only               fold -1: trained on, never scored

In neither mode does a development-sample structure enter the holdout, and the folds of every other
molecule are the same in both modes (the development sample is dealt from its own random streams).
experiments/train.py says what that does to early stopping and to the clean numbers.

`split.group_by: scaffold` keeps every structure of a Murcko scaffold in one fold. In either mode the
stage reports how many held-out structures share a scaffold with the molecules their model trains on
and with the rest of the training file. A development-sample molecule then takes the fold of its
scaffold; one whose scaffold fell into the holdout stays train-only.

Spectra are drawn at random among a structure's eligible rows, so a molecule keeps whatever mix of
single-energy and merged spectra the draw gives it (ledger item 8); molecules.parquet records
n_merged_spectra and merged_only, and the families decide for themselves which spectra are redundant.

Writes <work>/split/: structures.parquet (one row per metric key in train.parquet), molecules.parquet,
queries.parquet, query_rows.parquet, summary.json. Uses labels only to choose and label queries.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from experiments import config as cfgmod
from experiments import util
from experiments.keys import load_train_keys
from features.common import chem

NP_SOURCE = "enveda-np-examples"
LIGHT = ["ingest_lib", "normalized_smiles", "inchikey14", "molecular_formula", "adduct", "instrument_type",
         "precursor_error_ppm", "base_peak_intensity"]
STRATUM_ORDER = {"np": 0, "e180_xref": 1, "e180": 2}
DEV_ORDER = {"np_dev": 0, "e180_dev": 1}
DEV_STRATA = tuple(DEV_ORDER)
DEV_MODES = ("score_flagged", "train_only")
DEV_REASON = ("development-sample molecules: the feature families chose their matching settings and pruned their "
              "features using diagnostics on these molecules, though no model was ever fitted to them; a gain seen "
              "only here is an upper bound, and no gain even here is good evidence that a set does not help")


def stratum_of(source_lib: str, has_xref: bool, dev: bool = False) -> str:
    if dev:
        return "np_dev" if source_lib == NP_SOURCE else "e180_dev"
    if source_lib == NP_SOURCE:
        return "np"
    return "e180_xref" if has_xref else "e180"


def is_dev_stratum(stratum) -> bool:
    return isinstance(stratum, str) and stratum.endswith("_dev")


def base_stratum(stratum: str) -> str:
    """The clean stratum a development stratum corresponds to (np_dev -> np), for training weights."""
    return stratum[:-4] if is_dev_stratum(stratum) else stratum


def unit_ids(frame: pd.DataFrame, structures: pd.DataFrame, group_by: str) -> np.ndarray:
    """The unit that must stay in one fold: the metric key, or the Murcko scaffold when there is one."""
    if group_by == "scaffold":
        scaf = frame.metric_key.map(structures.set_index("metric_key").scaffold)
        return np.where(scaf.ne(""), "s:" + scaf.astype(str), "k:" + frame.metric_key)
    if group_by == "structure":
        return ("k:" + frame.metric_key).to_numpy()
    raise ValueError("split.group_by must be 'structure' or 'scaffold'")


def fold_units(frame: pd.DataFrame, order: dict) -> pd.DataFrame:
    """One row per unit of `frame` (which has `unit` and `stratum`): its scarcest stratum and its size there."""
    prio = frame.stratum.map(order)
    lead = prio == prio.groupby(frame.unit).transform("min")
    units = pd.DataFrame({"unit": frame.unit, "prio": prio, "lead": lead}).groupby("unit", sort=True).agg(
        prio=("prio", "min"), size=("lead", "sum")).reset_index()
    units["stratum"] = units.prio.map({v: k for k, v in order.items()})
    return units


def derive_dev_sample_keys(light: pd.DataFrame) -> set:
    """The 400 stored keys features.tools.build_sample picks, re-derived from train.parquet.

    Same constants, same generator, same order of calls as build_sample.main, so the result is the
    development sample without needing data/fe_sample on this machine. Checked against
    query_labels.parquet by a test wherever that file exists.
    """
    from features.tools import build_sample as bs
    rng = np.random.default_rng(bs.SEED)
    formula = light.groupby("inchikey14", sort=True).molecular_formula.first()
    mass_of = formula.map(bs._mass)
    q_ok = light[light.instrument_type.eq("timsTOF") & light.adduct.isin(chem.TEST_ADDUCTS)]
    q_ok = q_ok[q_ok.inchikey14.map(mass_of).between(*bs.TEST_MASS_RANGE)]
    np_all = np.sort(q_ok.loc[q_ok.ingest_lib.eq(NP_SOURCE), "inchikey14"].unique())
    np_keys = set(rng.choice(np_all, size=min(bs.N_QUERY_NP, len(np_all)), replace=False))
    e180_pool = q_ok[q_ok.ingest_lib.eq("enveda-180") & ~q_ok.inchikey14.isin(np_keys)]
    e180_all = np.sort(e180_pool.inchikey14.unique())
    e180_keys = set(rng.choice(e180_all, size=min(bs.N_QUERY_E180, len(e180_all)), replace=False))
    return np_keys | e180_keys


def dev_sample_keys(paths, light: pd.DataFrame) -> tuple[set, str]:
    """Stored inchikey14 of the development sample, and where the list came from."""
    if paths.dev_sample_labels.exists():
        return set(pd.read_parquet(paths.dev_sample_labels, columns=["inchikey14"]).inchikey14), str(paths.dev_sample_labels)
    return derive_dev_sample_keys(light), "re-derived from train.parquet with features.tools.build_sample's seed"


def structures_table(light: pd.DataFrame, keys: pd.DataFrame) -> pd.DataFrame:
    """One row per metric key present in training, with its first stored SMILES as the representative."""
    keyed = light[light.metric_key.notna()]
    first = keyed.drop_duplicates("metric_key")[["metric_key", "normalized_smiles"]]
    info = keys.set_index("smiles")[["canon_smiles", "formula", "mono_mass", "charge", "heavy_atoms", "scaffold"]]
    out = first.join(info, on="normalized_smiles").rename(columns={"normalized_smiles": "smiles"})
    g = keyed.groupby("metric_key", sort=False)
    out = out.join(g.size().rename("n_rows"), on="metric_key")
    out = out.join(g.ingest_lib.agg(lambda s: "|".join(sorted(set(s)))).rename("libs"), on="metric_key")
    out = out.join(g.inchikey14.agg(lambda s: "|".join(sorted(set(s)))).rename("stored_keys"), on="metric_key")
    out["scaffold"] = out.scaffold.fillna("")
    return out.sort_values("mono_mass", kind="stable").reset_index(drop=True)


def eligible_rows(light: pd.DataFrame, structures: pd.DataFrame, q) -> pd.DataFrame:
    """Training rows that may serve as query spectra (label-side filters mimic the hosts' test cleaning)."""
    ok = (light.instrument_type.eq(q["instrument"]) & light.ingest_lib.isin(list(q["sources"]))
          & light.adduct.isin(chem.TEST_ADDUCTS) & light.metric_key.notna())
    if q.get("max_abs_precursor_error_ppm") is not None:
        err = light.precursor_error_ppm
        ok &= err.isna() | (err.abs() <= float(q["max_abs_precursor_error_ppm"]))
    if q.get("min_base_peak") is not None:
        bp = light.base_peak_intensity
        ok &= bp.isna() | (bp >= float(q["min_base_peak"]))
    mass = light.metric_key.map(structures.set_index("metric_key").mono_mass)
    ok &= mass.between(float(q["mass_range"][0]), float(q["mass_range"][1]))
    return light[ok]


def assign_folds(units: pd.DataFrame, n_folds: int, holdout_fraction: dict, seed: int) -> pd.Series:
    """Fold per unit. `units` has columns unit (id), stratum, size (molecules in the unit).

    Per stratum, in a seeded shuffle: units go to fold 0 until it holds the stratum's holdout share of
    molecules, then each remaining unit goes to the cross-validation fold with the fewest molecules of
    that stratum so far (ties to the lowest fold). With units of size 1 that is a round-robin deal.
    """
    fold = {}
    for stratum, part in units.groupby("stratum", sort=True):
        rng = np.random.default_rng(util.stable_seed(seed, "folds", stratum))
        part = part.sort_values("unit", kind="stable")
        part = part.iloc[rng.permutation(len(part))]
        target = float(holdout_fraction.get(stratum, 0.0)) * part["size"].sum()
        held, load = 0.0, np.zeros(n_folds)
        for unit, size in zip(part["unit"], part["size"]):
            if held + size <= target + 1e-9 or (held < target and held + size / 2.0 <= target):
                fold[unit] = 0
                held += size
            else:
                k = int(np.argmin(load))
                fold[unit] = k + 1
                load[k] += size
    return units["unit"].map(fold)


def scaffold_flags(mols: pd.DataFrame, structures: pd.DataFrame) -> pd.DataFrame:
    """Per molecule: does its scaffold occur on the training side of its own evaluation, and elsewhere in training.

    scaffold_shared_train: another query structure with the same (non-empty) Murcko scaffold sits in a
    fold this molecule's model trains or early-stops on (any fold but its own and, for cross-validation
    molecules, the holdout). scaffold_n_library: other structures of train.parquet with that scaffold.
    """
    lib_n = structures[structures.scaffold.ne("")].groupby("scaffold").size()
    by_scaffold: dict = {}
    for scaf, fold, key in zip(mols.scaffold, mols.fold, mols.metric_key):
        if scaf:
            by_scaffold.setdefault(scaf, set()).add((int(fold), key))
    shared, n_lib = [], []
    for scaf, fold, key in zip(mols.scaffold, mols.fold, mols.metric_key):
        if not scaf:
            shared.append(False)
            n_lib.append(0)
            continue
        others = [(f, k) for f, k in by_scaffold[scaf] if k != key and f != fold and (f != 0 or fold == 0)]
        shared.append(bool(others))
        n_lib.append(int(lib_n.get(scaf, 1)) - 1)
    return pd.DataFrame({"scaffold_shared_train": shared, "scaffold_n_library": n_lib}, index=mols.index)


def build_split(light: pd.DataFrame, keys: pd.DataFrame, dev_stored: set, cfg) -> dict:
    """Everything but reading the spectra: structures, molecules with folds, and the rows drawn for each."""
    seed, q, sp = int(cfg["seed"]), cfg["queries"], cfg["split"]
    light = light.copy()
    light["row_id"] = np.arange(len(light), dtype=np.int64)
    light["metric_key"] = light.normalized_smiles.map(keys.set_index("smiles").metric_key)
    structures = structures_table(light, keys)
    dev_metric = set(light.loc[light.inchikey14.isin(dev_stored), "metric_key"].dropna())

    rows = eligible_rows(light, structures, q)
    grouped = rows.groupby(["ingest_lib", "metric_key"], sort=True).row_id.agg(list).reset_index()
    grouped = grouped.rename(columns={"ingest_lib": "source_lib", "row_id": "rows"})
    libs = structures.set_index("metric_key").libs
    grouped["xref_sources"] = [
        "|".join(x for x in libs[k].split("|") if x != s) for s, k in zip(grouped.source_lib, grouped.metric_key)]
    grouped["has_xref"] = grouped.xref_sources.ne("")
    grouped["dev_sample"] = grouped.metric_key.isin(dev_metric)
    grouped["stratum"] = [stratum_of(s, x, d) for s, x, d in zip(grouped.source_lib, grouped.has_xref, grouped.dev_sample)]
    dev_mode = sp.get("dev_sample", "score_flagged")
    if dev_mode not in DEV_MODES:
        raise ValueError(f"split.dev_sample must be one of {DEV_MODES}")

    # --- which structures become queries
    rng = np.random.default_rng(util.stable_seed(seed, "choose"))
    keep = grouped.stratum.eq("np") | grouped.dev_sample
    for stratum, n in (("e180_xref", q.get("n_e180_xref")), ("e180", q.get("n_e180_random"))):
        pool = grouped.index[grouped.stratum.eq(stratum)].to_numpy()        # development molecules have their own strata
        if n is not None and len(pool) > int(n):
            pool = np.sort(rng.choice(pool, size=int(n), replace=False))
        keep.loc[pool] = True
    mols = grouped[keep].reset_index(drop=True)

    # --- folds: one unit per metric key, or per scaffold. The clean molecules are dealt first and on their own,
    #     so their folds do not depend on what is done with the development sample.
    free = mols[~mols.dev_sample]
    free = free.assign(unit=unit_ids(free, structures, sp["group_by"]))
    # a unit is balanced within its scarcest stratum (np before e180_xref before e180), counting its molecules there
    units = fold_units(free, STRATUM_ORDER)
    units["fold"] = assign_folds(units, int(sp["n_folds"]), dict(sp["holdout_fraction"]), seed)
    fold_of_unit = units.set_index("unit").fold
    mols["fold"] = -1
    mols.loc[free.index, "fold"] = free.unit.map(fold_of_unit).to_numpy()
    dev = mols[mols.dev_sample]
    if dev_mode == "score_flagged" and len(dev):
        dev = dev.assign(unit=unit_ids(dev, structures, sp["group_by"]))
        # a development molecule whose scaffold already has a fold shares it (scaffold grouping only); the holdout
        # never takes one, so a scaffold that fell into the holdout leaves its development molecules train-only
        shared = dev.unit.isin(fold_of_unit.index)
        if shared.any():
            taken = dev.unit[shared].map(fold_of_unit)
            mols.loc[taken.index, "fold"] = np.where(taken >= 1, taken, -1)
        rest = dev[~shared]
        if len(rest):
            dev_units = fold_units(rest, DEV_ORDER)
            dev_units["fold"] = assign_folds(dev_units, int(sp["n_folds"]), {}, seed)       # no holdout share
            mols.loc[rest.index, "fold"] = rest.unit.map(dev_units.set_index("unit").fold).to_numpy()
    mols["role"] = np.where(mols.fold < 0, "train_only", np.where(mols.fold == 0, "holdout",
                                                                 np.where(mols.dev_sample, "dev_cv", "cv")))

    # --- spectra per pseudo-molecule
    probs = np.asarray(q["spectra_count_probs"], dtype=np.float64)
    probs = probs / probs.sum()
    ids, drawn = [], []
    for lib, key, avail in zip(mols.source_lib, mols.metric_key, mols.rows):
        r = np.random.default_rng(util.stable_seed(seed, "spectra", lib, key))
        k = int(r.choice(np.arange(1, len(probs) + 1), p=probs))
        avail = np.asarray(avail, dtype=np.int64)
        drawn.append(np.sort(r.choice(avail, size=min(k, len(avail)), replace=False)))
        ids.append("q_" + util.stable_hash(seed, lib, key, n=12))
    mols["molecule_id"] = ids
    mols["n_available"] = mols.rows.map(len)
    mols["n_spectra"] = [len(d) for d in drawn]
    if mols.molecule_id.duplicated().any():
        raise RuntimeError("molecule_id collision; change the seed")
    s = structures.set_index("metric_key")
    for col in ("smiles", "canon_smiles", "formula", "mono_mass", "charge", "heavy_atoms", "scaffold", "n_rows", "libs"):
        mols[col] = mols.metric_key.map(s[col]).to_numpy()
    mols = pd.concat([mols, scaffold_flags(mols, structures)], axis=1)
    query_rows = pd.DataFrame({"molecule_id": np.repeat(mols.molecule_id.to_numpy(), mols.n_spectra.to_numpy()),
                               "row_id": np.concatenate(drawn) if drawn else np.zeros(0, np.int64)})
    return {"structures": structures, "molecules": mols.drop(columns=["rows"]), "query_rows": query_rows}


def check_split(mols: pd.DataFrame, dev_mode: str | None = None) -> None:
    """The invariants the evaluation rests on; raises if one is broken.

    Whatever split.dev_sample says: one fold per metric key, no development-sample structure in the
    holdout, development-sample molecules in the `_dev` strata and nobody else there, and nobody
    else train-only. With dev_mode='train_only' the development sample must be entirely fold -1.
    """
    per_key = mols.groupby("metric_key").fold.nunique()
    if (per_key > 1).any():
        raise AssertionError(f"{int((per_key > 1).sum())} metric keys appear in more than one fold")
    if (mols.dev_sample & (mols.fold == 0)).any():
        raise AssertionError("a development-sample structure is in the final holdout")
    if dev_mode == "train_only" and (mols.dev_sample & (mols.fold != -1)).any():
        raise AssertionError("a development-sample structure was given an evaluation fold")
    if (mols.dev_sample != mols.stratum.map(is_dev_stratum)).any():
        raise AssertionError("the _dev strata must hold the development-sample molecules and nothing else")
    if ((mols.fold == -1) & ~mols.dev_sample).any():
        raise AssertionError("a structure outside the development sample is train-only")
    if mols.metric_key.isna().any() or mols.molecule_id.duplicated().any():
        raise AssertionError("molecules need a metric key and a unique id")


def read_query_spectra(train_path, query_rows: pd.DataFrame) -> pd.DataFrame:
    """Pull the drawn rows from train.parquet (one pass over its row groups) in the test.parquet schema."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from features.tools.build_sample import TEST_COLUMNS
    pf = pq.ParquetFile(str(train_path))
    cols = [c for c in TEST_COLUMNS if c in pf.schema_arrow.names]
    order = query_rows.sort_values("row_id", kind="stable")
    idx = order.row_id.to_numpy()
    parts, offset = [], 0
    prog = util.Progress(pf.metadata.num_row_groups, "split: reading query spectra", "row groups", every=10.0)
    for rg in range(pf.metadata.num_row_groups):
        n = pf.metadata.row_group(rg).num_rows
        lo, hi = np.searchsorted(idx, [offset, offset + n])
        if hi > lo:
            tbl = pf.read_row_group(rg, columns=cols).take(pa.array(idx[lo:hi] - offset))
            parts.append(tbl.to_pandas())
        offset += n
        prog.update()
    out = pd.concat(parts, ignore_index=True)
    out["molecule_id"] = order.molecule_id.to_numpy()
    out["row_id"] = idx
    out = out.sort_values(["molecule_id", "row_id"], kind="stable").reset_index(drop=True)
    out["spectrum_id"] = [f"qs_{r:08d}" for r in out.row_id]
    return out[TEST_COLUMNS]


def summarize(mols: pd.DataFrame) -> dict:
    counts = mols.groupby(["stratum", "fold"]).size().unstack(fill_value=0)
    ev = mols[mols.fold >= 0]
    scaf = ev.assign(acyclic=ev.scaffold.eq("")).groupby(["stratum", "role"]).agg(
        n=("molecule_id", "size"), shares_scaffold_with_training_queries=("scaffold_shared_train", "sum"),
        scaffold_elsewhere_in_train_file=("scaffold_n_library", lambda s: int((s > 0).sum())),
        acyclic=("acyclic", "sum")).reset_index()
    dev = mols[mols.dev_sample]
    return {
        "molecules": int(len(mols)), "spectra": int(mols.n_spectra.sum()),
        "development_sample": {"molecules": int(len(dev)), "scored_out_of_fold": int((dev.fold >= 1).sum()),
                               "train_only": int((dev.fold < 0).sum()), "in_holdout": int((dev.fold == 0).sum())},
        "by_stratum_and_fold": {str(s): {str(f): int(v) for f, v in row.items()} for s, row in counts.iterrows()},
        "class1_capable": {str(k): int(v) for k, v in mols[mols.has_xref].groupby("stratum").size().items()},
        "merged_spectra_only": ({str(k): round(float(v), 3) for k, v in mols.groupby("stratum").merged_only.mean().items()}
                                if "merged_only" in mols else {}),
        "spectra_per_molecule": {"min": int(mols.n_spectra.min()), "median": float(mols.n_spectra.median()),
                                 "mean": round(float(mols.n_spectra.mean()), 3), "max": int(mols.n_spectra.max()),
                                 "histogram": {str(k): int(v) for k, v in mols.n_spectra.value_counts().sort_index().items()}},
        "scaffolds_of_evaluated_molecules": scaf.to_dict("records"),
    }


def load_split(paths) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = paths.work / "split"
    if not (d / "molecules.parquet").exists():
        raise FileNotFoundError(f"{d / 'molecules.parquet'} is missing: run `python -m experiments split` first")
    return pd.read_parquet(d / "molecules.parquet"), pd.read_parquet(d / "queries.parquet")


def run(cfg) -> dict:
    import pyarrow.parquet as pq
    t0 = time.time()
    paths = cfgmod.Paths(cfg)
    out = paths.stage("split")
    keys = load_train_keys(paths)
    light = pq.read_table(paths.train, columns=LIGHT).to_pandas()
    dev_stored, dev_source = dev_sample_keys(paths, light)
    util.log(f"split: {len(light):,} training rows; development sample {len(dev_stored)} stored keys ({dev_source})")
    res = build_split(light, keys, dev_stored, cfg)
    mols = res["molecules"]
    dev_mode = cfg["split"].get("dev_sample", "score_flagged")
    check_split(mols, dev_mode)
    queries = read_query_spectra(paths.train, res["query_rows"])
    if queries.groupby("molecule_id").size().reindex(mols.molecule_id).to_numpy().tolist() != mols.n_spectra.tolist():
        raise RuntimeError("split: spectra read back do not match the rows drawn")
    # ledger item 8: a spectrum listing several collision energies is a merged one; energy-series features
    # do not exist for a molecule that has only such spectra, so the share is recorded per molecule
    is_merged = queries.collision_energy_ev.map(lambda v: v is not None and len(v) > 1)
    per_mol = is_merged.groupby(queries.molecule_id).agg(["sum", "all"]).reindex(mols.molecule_id)
    mols["n_merged_spectra"] = per_mol["sum"].to_numpy(int)
    mols["merged_only"] = per_mol["all"].to_numpy(bool)
    util.write_parquet(res["structures"], out / "structures.parquet")
    util.write_parquet(mols, out / "molecules.parquet")
    util.write_parquet(queries, out / "queries.parquet")
    util.write_parquet(res["query_rows"], out / "query_rows.parquet")
    info = summarize(mols)
    info.update(dev_sample_source=dev_source, n_dev_stored_keys=len(dev_stored), group_by=cfg["split"]["group_by"],
                dev_sample_mode=dev_mode, dev_sample_reason=DEV_REASON,
                n_folds=int(cfg["split"]["n_folds"]), structures=int(len(res["structures"])),
                split_id=util.stable_hash(cfg["seed"], cfgmod.config_hash(cfg, ["queries", "split"])))
    util.write_json(out / "summary.json", info)
    util.log(f"split: {info['molecules']:,} pseudo-molecules, {info['spectra']:,} spectra "
             f"(per molecule: median {info['spectra_per_molecule']['median']:g}, mean {info['spectra_per_molecule']['mean']}, "
             f"max {info['spectra_per_molecule']['max']}); split id {info['split_id']}")
    util.log("split: molecules by stratum and fold (-1 train-only, 0 holdout):")
    for stratum, row in info["by_stratum_and_fold"].items():
        util.log(f"    {stratum:10s} " + "  ".join(f"fold {f}: {n}" for f, n in row.items()))
    util.log(f"split: share of molecules with merged-energy spectra only, by stratum: {info['merged_spectra_only']}")
    d = info["development_sample"]
    util.log(f"split: development sample (split.dev_sample = {dev_mode}): {d['molecules']} molecules in the strata np_dev and "
             f"e180_dev, {d['scored_out_of_fold']} scored out of fold and reported apart, {d['train_only']} train-only, "
             f"{d['in_holdout']} in the holdout")
    for rec in info["scaffolds_of_evaluated_molecules"]:
        util.log(f"    {rec['stratum']:10s} {rec['role']:8s} n {rec['n']}: {rec['shares_scaffold_with_training_queries']} share a "
                 f"scaffold with training queries, {rec['scaffold_elsewhere_in_train_file']} have it elsewhere in "
                 f"train.parquet, {rec['acyclic']} acyclic")
    util.write_stage(paths, "split", cfg, t0, **info)
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m experiments split", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="YAML merged over experiments/default.yaml")
    args = ap.parse_args(argv)
    run(cfgmod.load(args.config))
    return 0
