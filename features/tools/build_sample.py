"""Build the small local sample every feature family develops against.

    python -m features.tools.build_sample

Writes to data/fe_sample/ (git-ignored; derived competition data, never commit):

  queries.parquet        400 pseudo-molecules in the exact test.parquet schema
  query_labels.parquet   their true structure (kept apart so features cannot read it)
  candidates.parquet     per query: truth + training structures within 10 ppm
  library.parquet        training rows (18 columns + row_id) for candidate,
                         query and background structures, minus the query rows
  structures.parquet     every training structure: key, SMILES, formula, mass
  build_info.json        seed, counts, source hash

Queries are timsTOF only and restricted to the ten test adducts, 1-16 spectra
each, to resemble the hidden test. The query rows themselves are removed from
the library; other spectra of the same structure stay, which gives a class-1
style setting. Drop a query's structure from the library to simulate class 2.
"""
from __future__ import annotations

import hashlib
import json
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from features.common import chem
from features.common.paths import SAMPLE_DIR, metric_key, raw_dir

SEED = 20261009
N_QUERY_NP, N_QUERY_E180 = 200, 200
MAX_QUERY_SPECTRA = 16
CAND_PPM = 10.0
MAX_DECOYS = 40
N_BACKGROUND = 2500
MAX_LIB_SPECTRA_PER_STRUCT_LIB = 12
TEST_MASS_RANGE = (157.0, 1159.0)

TEST_COLUMNS = [
    "molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities",
    "base_peak_intensity", "adduct", "ionization_mode", "instrument_type",
    "precursor_mz", "collision_energy_orig", "collision_energy_ev",
    "collision_energy_orig_units",
]
LIGHT = ["ingest_lib", "inchikey14", "normalized_smiles", "molecular_formula",
         "adduct", "instrument_type"]


def _mass(formula):
    try:
        return chem.formula_mass(formula)
    except ValueError:
        return np.nan


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    train_path = raw_dir() / "train.parquet"
    light = pq.read_table(train_path, columns=LIGHT).to_pandas()
    light["row_id"] = np.arange(len(light), dtype=np.int64)

    structures = (light.groupby("inchikey14", sort=True)
                  .agg(normalized_smiles=("normalized_smiles", "first"),
                       molecular_formula=("molecular_formula", "first"),
                       n_spectra=("row_id", "size"),
                       libs=("ingest_lib", lambda s: "|".join(sorted(set(s)))))
                  .reset_index())
    structures["mono_mass"] = structures.molecular_formula.map(_mass)
    structures = structures.sort_values("mono_mass").reset_index(drop=True)
    masses = structures.mono_mass.to_numpy()

    # --- queries: timsTOF rows with a test adduct
    q_ok = light[light.instrument_type.eq("timsTOF") & light.adduct.isin(chem.TEST_ADDUCTS)]
    mass_of = structures.set_index("inchikey14").mono_mass
    in_range = q_ok.inchikey14.map(mass_of).between(*TEST_MASS_RANGE)
    q_ok = q_ok[in_range]

    def pick(lib, n):
        keys = np.sort(q_ok.loc[q_ok.ingest_lib.eq(lib), "inchikey14"].unique())
        return set(rng.choice(keys, size=min(n, len(keys)), replace=False))

    np_keys = pick("enveda-np-examples", N_QUERY_NP)
    e180_pool = q_ok[q_ok.ingest_lib.eq("enveda-180") & ~q_ok.inchikey14.isin(np_keys)]
    e180_keys = np.sort(e180_pool.inchikey14.unique())
    e180_keys = set(rng.choice(e180_keys, size=N_QUERY_E180, replace=False))
    wanted = ([("enveda-np-examples", k) for k in sorted(np_keys)]
              + [("enveda-180", k) for k in sorted(e180_keys)])

    by_pair = {k: g.row_id.to_numpy() for k, g in q_ok.groupby(["ingest_lib", "inchikey14"])}
    query_rows, labels = {}, []
    for lib, key in wanted:
        rows = by_pair[(lib, key)]
        if len(rows) > MAX_QUERY_SPECTRA:
            rows = np.sort(rng.choice(rows, size=MAX_QUERY_SPECTRA, replace=False))
        mid = "q_" + hashlib.sha1(f"{SEED}|{lib}|{key}".encode()).hexdigest()[:8]
        for r in rows:
            query_rows[int(r)] = mid
        labels.append((mid, key, lib))
    labels = pd.DataFrame(labels, columns=["molecule_id", "inchikey14", "source_lib"])
    labels = labels.merge(structures, on="inchikey14", how="left")

    # --- candidates: truth + nearest-mass training structures within the window
    cand_rows = []
    for mid, key, m in labels[["molecule_id", "inchikey14", "mono_mass"]].itertuples(index=False):
        lo, hi = np.searchsorted(masses, [m * (1 - CAND_PPM * 1e-6), m * (1 + CAND_PPM * 1e-6)])
        win = structures.iloc[lo:hi]
        truth = win[win.inchikey14.eq(key)]
        decoys = win[~win.inchikey14.eq(key)].copy()
        true_formula = truth.molecular_formula.iloc[0]
        decoys["same_formula"] = decoys.molecular_formula.eq(true_formula)
        decoys["dm"] = (decoys.mono_mass - m).abs()
        decoys = decoys.sort_values(["same_formula", "dm"], ascending=[False, True]).head(MAX_DECOYS)
        for is_true, part in ((True, truth), (False, decoys)):
            for r in part.itertuples(index=False):
                cand_rows.append((mid, r.inchikey14, r.normalized_smiles, r.molecular_formula,
                                  r.mono_mass, is_true, r.molecular_formula == true_formula,
                                  r.n_spectra, len(win) - 1))
    cands = pd.DataFrame(cand_rows, columns=[
        "molecule_id", "inchikey14", "smiles", "formula", "mono_mass", "is_true",
        "same_formula", "n_train_spectra", "n_window_decoys_total"])

    # --- official metric key for everything a ranker would deduplicate on
    uniq = pd.concat([cands.smiles, labels.normalized_smiles]).drop_duplicates().tolist()
    with Pool(6) as pool:
        keys = pool.map(metric_key, uniq, chunksize=64)
    key_of = dict(zip(uniq, keys))
    cands["cand_key"] = cands.smiles.map(key_of)
    labels["metric_key"] = labels.normalized_smiles.map(key_of)
    # Stored keys that collapse to one metric key are one answer; the truth row comes first.
    n_before = len(cands)
    cands = cands.drop_duplicates(["molecule_id", "cand_key"], keep="first").reset_index(drop=True)
    n_tautomer_dups = n_before - len(cands)

    # --- library rows
    bg_pool = np.setdiff1d(structures.inchikey14.to_numpy(), cands.inchikey14.unique())
    background = set(rng.choice(np.sort(bg_pool), size=N_BACKGROUND, replace=False))
    lib_keys = set(cands.inchikey14) | background
    lib = light[light.inchikey14.isin(lib_keys) & ~light.row_id.isin(list(query_rows))]
    order = rng.permutation(len(lib))
    lib = lib.iloc[order]
    lib = lib[lib.groupby(["inchikey14", "ingest_lib"]).cumcount() < MAX_LIB_SPECTRA_PER_STRUCT_LIB]
    lib_rows = np.sort(lib.row_id.to_numpy())

    # --- second pass: pull full rows
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(train_path)
    q_idx = np.array(sorted(query_rows), dtype=np.int64)
    q_parts, l_parts, offset = [], [], 0
    for rg in range(pf.metadata.num_row_groups):
        n = pf.metadata.row_group(rg).num_rows
        for idx, parts in ((q_idx, q_parts), (lib_rows, l_parts)):
            local = idx[(idx >= offset) & (idx < offset + n)] - offset
            if len(local):
                tbl = pf.read_row_group(rg).take(pa.array(local))
                parts.append(tbl.append_column("row_id", pa.array(local + offset)))
        offset += n
    q_tbl = pa.concat_tables(q_parts).to_pandas()
    q_tbl["molecule_id"] = q_tbl.row_id.map(query_rows)
    q_tbl = q_tbl.sort_values(["molecule_id", "row_id"]).reset_index(drop=True)
    q_tbl["spectrum_id"] = [f"qs_{i:06d}" for i in range(len(q_tbl))]
    q_tbl[TEST_COLUMNS].to_parquet(SAMPLE_DIR / "queries.parquet", index=False)
    labels.merge(q_tbl.groupby("molecule_id").size().rename("n_spectra_query").reset_index(),
                 on="molecule_id").to_parquet(SAMPLE_DIR / "query_labels.parquet", index=False)
    cands.to_parquet(SAMPLE_DIR / "candidates.parquet", index=False)
    pq.write_table(pa.concat_tables(l_parts), SAMPLE_DIR / "library.parquet")
    structures.to_parquet(SAMPLE_DIR / "structures.parquet", index=False)

    info = {
        "seed": SEED, "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "train_bytes": train_path.stat().st_size,
        "queries": int(labels.shape[0]), "query_spectra": int(len(q_tbl)),
        "candidate_rows": int(len(cands)), "candidate_structures": int(cands.inchikey14.nunique()),
        "metric_key_failures": int(cands.cand_key.isna().sum()),
        "tautomer_duplicate_candidates_removed": int(n_tautomer_dups),
        "library_spectra": int(len(lib_rows)), "library_structures": int(lib.inchikey14.nunique()),
        "structures": int(len(structures)), "seconds": round(time.time() - t0, 1),
    }
    (SAMPLE_DIR / "build_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
