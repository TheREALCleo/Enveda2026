"""Folds: disjoint by metric key across source libraries, development sample train-only, honest holdout."""
import numpy as np
import pandas as pd
import pytest

from experiments import config as cfgmod
from experiments import split

NP, E180 = "enveda-np-examples", "enveda-180"


def _cfg(**over):
    cfg = cfgmod.load(overrides={"queries": {"n_e180_random": 60, "n_e180_xref": None}, "split": {"n_folds": 4}})
    return cfgmod.Cfg(cfgmod.deep_merge(cfg, over))


def _toy(n_e180=90, n_xref=20, n_np=24, seed=0):
    """Synthetic training rows and a hand-made key table (no RDKit needed)."""
    rng = np.random.default_rng(seed)
    rows, keys = [], []

    def add_structure(i, libs, scaffold, stored=None, smiles=None):
        key = f"METRICKEY{i:05d}"
        smiles = smiles or [f"SMI{i}"]
        for s in smiles:
            keys.append(dict(smiles=s, metric_key=key, canon_smiles=f"CANON{i}", formula="C10H12O2", charge=0,
                             mono_mass=200.0 + i * 0.37, heavy_atoms=14, scaffold=scaffold))
        for lib, n in libs:
            for j in range(n):
                s = smiles[j % len(smiles)]
                rows.append(dict(ingest_lib=lib, normalized_smiles=s, inchikey14=(stored or [f"STORED{i:05d}"])[j % len(stored or [0])],
                                 molecular_formula="C10H12O2",
                                 adduct="[M+H]+" if j % 3 else "[M-H]-",
                                 instrument_type="timsTOF" if lib in (NP, E180) else "Orbitrap",
                                 precursor_error_ppm=float(rng.normal(1, 1)), base_peak_intensity=5000.0))
        return key

    i = 0
    for k in range(n_e180):
        libs = [(E180, int(rng.integers(1, 9)))] + ([("gnps", 2)] if k < n_xref else [])
        add_structure(i, libs, scaffold=f"scaf{k % 15}" if k % 7 else "")
        i += 1
    for k in range(n_np):
        add_structure(i, [(NP, int(rng.integers(1, 20))), ("riken", 3)], scaffold=f"scaf{k % 6}")
        i += 1
    # one structure stored under two keys and two SMILES, measured in both timsTOF sources
    twin = add_structure(i, [(E180, 4), (NP, 4)], scaffold="twin", stored=["TWINSTOREDAAAA", "TWINSTOREDBBBB"],
                         smiles=["TWIN_A", "TWIN_B"])
    light = pd.DataFrame(rows)
    return light, pd.DataFrame(keys), twin


def test_every_metric_key_is_in_exactly_one_fold_across_sources():
    light, keys, twin = _toy()
    mols = split.build_split(light, keys, set(), _cfg())["molecules"]
    split.check_split(mols)
    assert (mols.groupby("metric_key").fold.nunique() == 1).all()
    both = mols[mols.metric_key == twin]
    assert set(both.source_lib) == {NP, E180} and both.fold.nunique() == 1     # same structure, two libraries, one fold
    assert mols.molecule_id.is_unique


DEV = {"STORED00003", "STORED00095", "TWINSTOREDAAAA"}          # the twin is tuned-on under either stored key


def test_train_only_keeps_the_development_sample_out_of_every_fold():
    light, keys, _ = _toy()
    mols = split.build_split(light, keys, DEV, _cfg(split={"dev_sample": "train_only"}))["molecules"]
    split.check_split(mols, "train_only")
    assert (mols[mols.dev_sample].fold == -1).all() and (mols[mols.dev_sample].role == "train_only").all()
    assert (mols[~mols.dev_sample].fold >= 0).all()
    assert mols[mols.metric_key == "METRICKEY00003"].dev_sample.all()
    assert mols.dev_sample.sum() == 4                           # two plain structures and both twin molecules
    assert set(mols[mols.dev_sample].stratum) == {"np_dev", "e180_dev"}      # their own strata in both modes
    with pytest.raises(AssertionError, match="evaluation fold"):
        bad = mols.copy()
        bad.loc[bad.dev_sample.idxmax(), "fold"] = 2
        split.check_split(bad, "train_only")


def test_score_flagged_cross_validates_the_development_sample_apart():
    light, keys, twin = _toy()
    dev = DEV | {f"STORED{i:05d}" for i in range(20, 40)} | {f"STORED{i:05d}" for i in range(96, 104)}
    flagged = split.build_split(light, keys, dev, _cfg())["molecules"]                      # the default mode
    train_only = split.build_split(light, keys, dev, _cfg(split={"dev_sample": "train_only"}))["molecules"]
    split.check_split(flagged, "score_flagged")
    d = flagged[flagged.dev_sample]
    assert _cfg()["split"]["dev_sample"] == "score_flagged"
    assert len(d) == 32 and d.fold.between(1, 4).all() and (d.role == "dev_cv").all()   # scored, and never in the holdout
    assert not (flagged.dev_sample & (flagged.fold == 0)).any()
    assert set(d.stratum) == {"np_dev", "e180_dev"} and not flagged[~flagged.dev_sample].stratum.str.endswith("_dev").any()
    assert (flagged.groupby("metric_key").fold.nunique() == 1).all()          # still one fold per structure
    both = flagged[flagged.metric_key == twin]
    assert set(both.source_lib) == {NP, E180} and both.fold.nunique() == 1 and set(both.stratum) == {"np_dev", "e180_dev"}
    for stratum, part in d[d.metric_key != twin].groupby("stratum"):          # dealt evenly over the folds
        counts = part.fold.value_counts()
        assert len(counts) == 4 and counts.max() - counts.min() <= 1, stratum
    # nothing else moves: the same molecules, and every clean molecule in the same fold as under train_only
    by = ["source_lib", "metric_key"]
    j = flagged[by + ["fold", "dev_sample", "molecule_id", "n_spectra"]].merge(
        train_only[by + ["fold", "molecule_id", "n_spectra"]], on=by, suffixes=("", "_t"))
    assert len(j) == len(flagged) == len(train_only)
    assert (j.molecule_id == j.molecule_id_t).all() and (j.n_spectra == j.n_spectra_t).all()
    assert (j[~j.dev_sample].fold == j[~j.dev_sample].fold_t).all()
    assert (j[j.dev_sample].fold_t == -1).all()


def test_no_mode_lets_a_development_structure_into_the_holdout():
    light, keys, _ = _toy()
    for mode in split.DEV_MODES:
        mols = split.build_split(light, keys, DEV, _cfg(split={"dev_sample": mode}))["molecules"]
        assert not (mols.dev_sample & (mols.fold == 0)).any()
        bad = mols.copy()
        bad.loc[bad.dev_sample.idxmax(), "fold"] = 0
        with pytest.raises(AssertionError, match="holdout"):
            split.check_split(bad, mode)
    mislabelled = mols.copy()
    mislabelled.loc[mislabelled.dev_sample.idxmax(), "stratum"] = "np"
    with pytest.raises(AssertionError, match="_dev strata"):
        split.check_split(mislabelled)
    with pytest.raises(ValueError):
        split.build_split(light, keys, DEV, _cfg(split={"dev_sample": "pooled"}))


def test_score_flagged_with_scaffold_grouping():
    light, keys, _ = _toy()
    dev = {f"STORED{i:05d}" for i in range(0, 90, 2)}                         # every scaffold has development and clean members
    hold = {"np": 0.0, "e180_xref": 0.4, "e180": 0.4}
    cfg = _cfg(split={"group_by": "scaffold", "dev_sample": "score_flagged", "holdout_fraction": hold})
    mols = split.build_split(light, keys, dev, cfg)["molecules"]
    split.check_split(mols, "score_flagged")
    clean_only = split.build_split(light, keys, dev, _cfg(split={"group_by": "scaffold", "dev_sample": "train_only",
                                                                 "holdout_fraction": hold}))["molecules"]
    ring = mols[mols.scaffold != ""]
    scored = ring[ring.fold >= 0]
    assert (scored.groupby("scaffold").fold.nunique() == 1).all()             # a scaffold is in one fold, development or not
    holdout_scaffolds = set(ring[ring.fold == 0].scaffold)
    d = ring[ring.dev_sample]
    assert len(holdout_scaffolds) and d.scaffold.isin(holdout_scaffolds).any()
    assert (d[d.scaffold.isin(holdout_scaffolds)].fold == -1).all()          # a holdout scaffold keeps them train-only
    assert (d[~d.scaffold.isin(holdout_scaffolds)].fold >= 1).all()
    assert not (mols.dev_sample & (mols.fold == 0)).any()
    j = mols.merge(clean_only, on=["source_lib", "metric_key"], suffixes=("", "_t"))
    assert (j[~j.dev_sample].fold == j[~j.dev_sample].fold_t).all()          # the clean folds do not depend on the mode


def test_holdout_share_and_balanced_folds_per_stratum():
    light, keys, _ = _toy()
    mols = split.build_split(light, keys, set(), _cfg())["molecules"]
    for stratum, part in mols.groupby("stratum"):
        frac = float(_cfg()["split"]["holdout_fraction"][stratum])
        assert abs((part.fold == 0).sum() - frac * len(part)) <= 1.0, stratum
        cv = part[part.fold >= 1].fold.value_counts()
        assert len(cv) == 4 and cv.max() - cv.min() <= 1, stratum
    assert (mols[mols.stratum == "np"].fold >= 1).all()         # natural products are all cross-validated


def test_strata_follow_source_and_cross_references():
    light, keys, _ = _toy()
    mols = split.build_split(light, keys, set(), _cfg())["molecules"]
    assert set(mols.stratum) == {"np", "e180_xref", "e180"}
    assert (mols[mols.stratum == "e180_xref"].xref_sources.str.len() > 0).all()
    assert (mols[mols.stratum == "e180"].xref_sources == "").all()
    assert mols[mols.stratum == "np"].has_xref.all()


def test_spectra_are_drawn_from_the_structures_own_eligible_rows():
    light, keys, _ = _toy()
    res = split.build_split(light, keys, set(), _cfg())
    mols, qrows = res["molecules"], res["query_rows"]
    assert mols.n_spectra.between(1, 16).all() and (mols.n_spectra <= mols.n_available).all()
    assert not qrows.row_id.duplicated().any()
    light = light.assign(row_id=np.arange(len(light)), metric_key=light.normalized_smiles.map(keys.set_index("smiles").metric_key))
    j = qrows.merge(light, on="row_id").merge(mols[["molecule_id", "metric_key", "source_lib"]], on="molecule_id",
                                              suffixes=("", "_mol"))
    assert (j.metric_key == j.metric_key_mol).all() and (j.ingest_lib == j.source_lib).all()
    assert (j.instrument_type == "timsTOF").all()


def test_eligible_rows_apply_the_test_cleaning_rules():
    light, keys, _ = _toy(n_e180=6, n_xref=0, n_np=0)
    light.loc[0, "adduct"] = "[2M+H]+"                          # not a test adduct
    light.loc[1, "precursor_error_ppm"] = 45.0
    light.loc[2, "base_peak_intensity"] = 400.0
    cfg = _cfg()
    lt = light.assign(row_id=np.arange(len(light)), metric_key=light.normalized_smiles.map(keys.set_index("smiles").metric_key))
    el = split.eligible_rows(lt, split.structures_table(lt, keys), cfg["queries"])
    assert not {0, 1, 2} & set(el.row_id)
    assert (el.instrument_type == "timsTOF").all() and not (el.ingest_lib == "gnps").any()
    narrow = cfgmod.deep_merge(cfg["queries"], {"mass_range": [0.0, 1.0]})
    assert len(split.eligible_rows(lt, split.structures_table(lt, keys), narrow)) == 0


def test_split_is_deterministic_and_seeded():
    light, keys, _ = _toy()
    a = split.build_split(light, keys, set(), _cfg())["molecules"]
    b = split.build_split(light, keys, set(), _cfg())["molecules"]
    c = split.build_split(light, keys, set(), _cfg(seed=7))["molecules"]
    assert a.equals(b)
    by = ["source_lib", "metric_key"]
    j = a[by + ["fold"]].merge(c[by + ["fold"]], on=by, suffixes=("_a", "_c"))
    assert len(j) > 50 and (j.fold_a != j.fold_c).any()         # another seed deals the folds differently


def test_scaffold_grouping_keeps_a_scaffold_in_one_fold():
    light, keys, _ = _toy()
    mols = split.build_split(light, keys, set(), _cfg(split={"group_by": "scaffold"}))["molecules"]
    split.check_split(mols)
    ring = mols[mols.scaffold != ""]
    assert (ring.groupby("scaffold").fold.nunique() == 1).all()
    assert not ring.scaffold_shared_train.any()                 # by construction nothing held out shares a scaffold
    plain = split.build_split(light, keys, set(), _cfg())["molecules"]
    assert plain[plain.scaffold != ""].scaffold_shared_train.mean() > 0.8      # by structure only, most do


def test_scaffold_flags_count_the_rest_of_the_training_file():
    light, keys, _ = _toy()
    mols = split.build_split(light, keys, set(), _cfg())["molecules"]
    acyclic = mols[mols.scaffold == ""]
    assert len(acyclic) and (acyclic.scaffold_n_library == 0).all() and not acyclic.scaffold_shared_train.any()
    assert (mols[mols.scaffold == "twin"].scaffold_n_library == 0).all()        # only itself carries that scaffold


def test_assign_folds_handles_units_of_several_molecules():
    units = pd.DataFrame({"unit": [f"u{i}" for i in range(40)], "stratum": "e180", "size": [3] * 10 + [1] * 30})
    fold = split.assign_folds(units, 5, {"e180": 0.2}, seed=1)
    sizes = units.assign(fold=fold).groupby("fold")["size"].sum()
    assert abs(sizes[0] - 0.2 * 60) <= 2 and sizes[1:].max() - sizes[1:].min() <= 3


def test_rederived_development_sample_equals_the_stored_one():
    paths = cfgmod.Paths(cfgmod.load())
    if not paths.train.exists() or not paths.dev_sample_labels.exists():
        pytest.skip("needs train.parquet and data/fe_sample/query_labels.parquet")
    import pyarrow.parquet as pq
    light = pq.read_table(paths.train, columns=["ingest_lib", "inchikey14", "molecular_formula", "adduct",
                                                "instrument_type"]).to_pandas()
    stored = set(pd.read_parquet(paths.dev_sample_labels, columns=["inchikey14"]).inchikey14)
    assert split.derive_dev_sample_keys(light) == stored and len(stored) == 400
