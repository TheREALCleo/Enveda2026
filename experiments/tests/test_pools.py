"""Candidate index and pools: label-free selection, filters, truth exactly once after deduplication."""
import gzip
import zipfile

import numpy as np
import pandas as pd
import pytest

from experiments import candidates as cands
from experiments import config as cfgmod
from experiments import metric, pools
from features.common import chem

SAL, HB3, HB4 = "O=C(O)c1ccccc1O", "O=C(O)c1cccc(O)c1", "O=C(O)c1ccc(O)cc1"      # C7H6O3 isomers
M = chem.formula_mass("C7H6O3")
PUBCHEM = [  # cid, formula, monoisotopic mass, SMILES
    (1, "C7H6O3", M, SAL),
    (2, "C7H6O3", M, HB3),
    (3, "C7H6O3", M, HB4),
    (4, "C7H6O3", M, "OC(=O)C1=CC=CC=C1O"),                      # salicylic acid again, written differently
    (5, "C6H12O6", 180.0633881, "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O"),
    (6, "C6H12O6", 180.0633881, "OC[C@@H]1OC(O)[C@H](O)[C@@H](O)[C@H]1O"),   # a stereoisomer: same 2D proxy
    (7, "C9H18NO4+", 204.1236, "CC(=O)OC(CC(=O)O)C[N+](C)(C)C"),  # net charge
    (8, "C7H5NaO3", 160.0136, "O=C([O-])c1ccccc1O.[Na+]"),        # salt
    (9, "C7H3D3O3", 141.05, "[2H]c1cc([2H])c(O)c(C(=O)O)c1[2H]"),  # isotope label
    (10, "C6H6", 78.04695, "c1ccccc1"),                           # under the mass range
    (11, "C6H5Cl2Fe", 187.9, "Cl[Fe]Clc1ccccc1"),                 # element outside the list
    (12, "C7H6O3", M, "O=Cc1ccc(O)c(O)c1"),                       # protocatechualdehyde, another isomer
]


@pytest.fixture(scope="module")
def pcfg():
    return cfgmod.load(overrides={"pools": {"max_train": 2, "max_coconut": 2, "n_pubchem": 3, "pubchem_oversample": 2.0}})["pools"]


@pytest.fixture(scope="module")
def index(tmp_path_factory, pcfg):
    d = tmp_path_factory.mktemp("cand")
    src = d / "pubchem"
    src.mkdir()
    with gzip.open(src / "CID-Mass.gz", "wt") as fh:
        fh.writelines(f"{c}\t{f}\t{m}\t{m}\n" for c, f, m, _ in PUBCHEM)
    with gzip.open(src / "CID-SMILES.gz", "wt") as fh:
        fh.writelines(f"{c}\t{s}\n" for c, _, _, s in PUBCHEM)
    meta_p = cands.build_pubchem(src, d / "db" / "pubchem", pcfg, chunksize=5)
    csrc = d / "coconut"
    csrc.mkdir()
    rows = [("CNP1.0", SAL, "YGSDEFSMJLZEOE-UHFFFAOYSA-N", M, "C7H6O3", 0),
            ("CNP2.0", HB4, "FJKROLUGYXJWQN-UHFFFAOYSA-N", M, "C7H6O3", 0),
            ("CNP2.1", HB4, "FJKROLUGYXJWQN-UHFFFAOYSA-N", M, "C7H6O3", 0),         # the same structure listed twice
            ("CNP3.0", "C[N+](C)(C)CCO", "OEYIOHPDSNJKLS-UHFFFAOYSA-N", 104.1075, "C5H14NO+", 1),
            ("CNP4.0", "O=C(O)c1ccccc1O.O", "XXXXXXXXXXXXXX-UHFFFAOYSA-N", 156.04, "C7H8O4", 0),
            ("CNP5.0", "COc1ccccc1C=O", "PKZJLOCLABXVMC-UHFFFAOYSA-N", chem.formula_mass("C8H8O2"), "C8H8O2", 0)]
    frame = pd.DataFrame(rows, columns=["identifier", "canonical_smiles", "standard_inchi_key", "exact_molecular_weight",
                                        "molecular_formula", "formal_charge"])
    frame["np_likeness"] = 1.0
    with zipfile.ZipFile(csrc / "coconut_csv-test.zip", "w") as zf:
        zf.writestr("coconut_csv-test.csv", frame.to_csv(index=False))
    meta_c = cands.build_coconut(csrc, d / "db" / "coconut", pcfg, chunksize=2)
    return {"pubchem": cands.CandIndex(d / "db" / "pubchem"), "coconut": cands.CandIndex(d / "db" / "coconut"),
            "meta_p": meta_p, "meta_c": meta_c}


def test_pubchem_index_filters_and_counts(index):
    c = index["meta_p"]["counts"]
    assert c["lines_mass"] == 12 and c["kept"] == 7
    assert (c["charged"], c["out_of_range"], c["elements"], c["multicomponent"]) == (1, 1, 2, 0)
    assert c["isotope_formula"] + c["isotope_smiles"] == 1
    idx = index["pubchem"]
    assert np.all(np.diff(idx.mass) >= 0) and len(idx) == 7
    kept = {int(idx.ident[i]): idx.smiles(i) for i in range(len(idx))}
    assert kept == {c: s for c, _, _, s in PUBCHEM if c in (1, 2, 3, 4, 5, 6, 12)}


def test_window_and_two_dimensional_proxy(index):
    idx = index["pubchem"]
    i0, i1 = idx.window(M, 10.0)
    assert sorted(int(x) for x in idx.ident[i0:i1]) == [1, 2, 3, 4, 12]
    assert idx.window(float("nan"), 10.0) == (0, 0)
    g0, g1 = idx.window(180.0633881, 5.0)
    assert g1 - g0 == 2 and len(set(np.asarray(idx.proxy[g0:g1]).tolist())) == 1     # stereoisomers share the proxy
    assert len(set(np.asarray(idx.fhash[i0:i1]).tolist())) == 1


def test_coconut_index_filters(index):
    c = index["meta_c"]["counts"]
    assert c["rows"] == 6 and c["kept"] == 4 and c["charged"] == 1 and c["multicomponent"] == 1
    idx = index["coconut"]
    i0, i1 = idx.window(M, 10.0)
    assert i1 - i0 == 3 and len(set(np.asarray(idx.proxy[i0:i1]).tolist())) == 2       # the double listing collapses


def test_helpers():
    assert cands.stereo_free(pd.Series(["C[C@H](O)/C=C\\C", "C[C@@](N)(O)C"])).tolist() == ["CC(O)C=CC", "CC(N)(O)C"]
    pat = cands.allowed_pattern(["C", "H", "N", "O", "Cl", "Br", "S", "Si"])
    ok = pd.Series(["C6H12O6", "C2H5Cl", "CH4", "C3H9BrSi"]).str.match(pat)
    bad = pd.Series(["C6H5Co", "C2H3NaO2", "C4H9Sn", "C2H3D3O"]).str.match(pat)
    assert ok.all() and not bad.any()
    assert (cands.hash_strings(["a", "b", "a"])[[0, 2]] == cands.hash_strings(["a"])[0]).all()


def test_neutral_mass_comes_from_the_spectra_alone():
    spectra = pd.DataFrame({"precursor_mz": [chem.ion_mz(M, "[M+H]+"), chem.ion_mz(M, "[M-H]-") + 0.0004, 500.0],
                            "adduct": ["[M+H]+", "[M-H]-", "not an adduct"]})
    est = pools.neutral_mass_estimate(spectra)
    assert abs(est - (M + 0.0002)) < 1e-6
    assert np.isnan(pools.neutral_mass_estimate(spectra.iloc[2:]))


def _train():
    keys = np.array(["KEY_TRUTH", "KEY_A", "KEY_B", "KEY_C", "KEY_FAR"], dtype=object)
    mass = np.array([M, M, M, M + 0.0005, M + 5.0])
    order = np.argsort(mass, kind="stable")
    return {"mass": mass[order], "key": keys[order]}


def test_selection_respects_caps_and_weights(index, pcfg):
    mol = dict(molecule_id="q1", metric_key="KEY_TRUTH", stored_keys="YGSDEFSMJLZEOE", formula="C7H6O3")
    rows, stats = pools.select_candidates(mol, M, _train(), index, pcfg, seed=1)
    tiers = pd.Series([r["tier"] for r in rows]).value_counts()
    assert rows[0]["tier"] == "truth" and tiers["truth"] == 1
    assert tiers["train"] == 2 and stats["w_train"] == 3                  # three in the window besides the truth, cap 2
    assert all(r["weight"] == 1.5 for r in rows if r["tier"] == "train")
    assert stats["w_pubchem"] == 5 and stats["w_pubchem_same_formula"] == 5 and tiers["pubchem"] == 5   # 3 x 2.0 oversample > 5
    assert stats["truth_in_coconut"] and stats["w_coconut"] == 1 and tiers["coconut"] == 1    # salicylic acid left out
    assert "KEY_TRUTH" not in [r["cand_key"] for r in rows[1:]]


def test_selection_does_not_depend_on_the_label(index, pcfg):
    """Which decoys are drawn from PubChem and COCONUT is a function of the spectra-derived mass, not of the truth."""
    base = dict(molecule_id="q1", metric_key="KEY_TRUTH", stored_keys="", formula="C7H6O3")
    other = dict(molecule_id="q1", metric_key="KEY_B", stored_keys="", formula="C8H8O2")
    a, _ = pools.select_candidates(base, M, _train(), index, pcfg, seed=1)
    b, _ = pools.select_candidates(other, M, _train(), index, pcfg, seed=1)
    drawn = lambda rows: [(r["tier"], r["ident"]) for r in rows if r["tier"] in ("coconut", "pubchem")]
    assert drawn(a) == drawn(b)
    assert {r["cand_key"] for r in a if r["tier"] == "train"} | {"KEY_TRUTH"} >= {"KEY_TRUTH"}


def _finalize(index, pcfg, mol, rows, representation="canonical"):
    info = {r["src_smiles"]: metric.describe(r["src_smiles"]) for r in rows if r["src_smiles"]}
    truth = metric.describe(SAL)
    structures = {truth["metric_key"]: dict(smiles=SAL, n_rows=5, **{k: truth[k] for k in ("canon_smiles", "formula", "mono_mass", "charge", "heavy_atoms", "has_isotope")})}
    hb3 = metric.describe(HB3)
    structures[hb3["metric_key"]] = dict(smiles=HB3, n_rows=2, **{k: hb3[k] for k in ("canon_smiles", "formula", "mono_mass", "charge", "heavy_atoms", "has_isotope")})
    return pools.finalize_pool(mol, rows, info, structures, pcfg, representation), truth, hb3


def test_truth_is_present_exactly_once_after_deduplication(index, pcfg):
    truth_key, hb3_key = metric.metric_key(SAL), metric.metric_key(HB3)
    mol = dict(molecule_id="q1", metric_key=truth_key, formula="C7H6O3")
    rows = [dict(tier="truth", cand_key=truth_key, src_smiles=None, ident=truth_key, weight=1.0),
            dict(tier="train", cand_key=hb3_key, src_smiles=None, ident=hb3_key, weight=1.0),
            dict(tier="coconut", cand_key=None, src_smiles=SAL, ident="c1", weight=1.0),                   # the truth itself
            dict(tier="pubchem", cand_key=None, src_smiles="OC(=O)C1=CC=CC=C1O", ident="4", weight=2.0),   # the truth, rewritten
            dict(tier="pubchem", cand_key=None, src_smiles=HB3, ident="2", weight=2.0),                    # duplicate of a decoy
            dict(tier="pubchem", cand_key=None, src_smiles=HB4, ident="3", weight=2.0),
            dict(tier="pubchem", cand_key=None, src_smiles="not a smiles", ident="x", weight=2.0)]
    (pool, drops), truth, _ = _finalize(index, pcfg, mol, rows)
    frame = pd.DataFrame(pool)
    assert frame.is_true.sum() == 1 and frame.is_true.iloc[0] and frame.cand_key.iloc[0] == truth_key
    assert (frame.cand_key == truth_key).sum() == 1 and frame.cand_key.is_unique
    assert drops["duplicate_of_truth"] == 2 and drops["duplicate"] == 1 and drops["unkeyed"] == 1
    assert frame.cand_key.tolist() == [truth_key, hb3_key, metric.metric_key(HB4)]
    assert frame.in_train.tolist() == [True, True, False] and frame.n_train_rows.tolist() == [5, 2, 0]
    assert frame.same_formula.all()
    pools.check_pools(frame, pd.DataFrame({"molecule_id": ["q1"], "metric_key": [truth_key]}))


def test_decoy_filters_and_trim(index, pcfg):
    truth_key = metric.metric_key(SAL)
    mol = dict(molecule_id="q1", metric_key=truth_key, formula="C7H6O3")
    smiles = ["C[N+](C)(C)CCO", "[2H]C([2H])O", "Cl[Fe]Cl", HB3, HB4, "O=Cc1ccc(O)c(O)c1", "COc1ccccc1C=O", "CCO", "CCCO"]
    rows = [dict(tier="truth", cand_key=truth_key, src_smiles=None, ident=truth_key, weight=1.0)]
    rows += [dict(tier="pubchem", cand_key=None, src_smiles=s, ident=str(i), weight=10.0) for i, s in enumerate(smiles)]
    (pool, drops), _, _ = _finalize(index, pcfg, mol, rows)
    frame = pd.DataFrame(pool)
    assert (drops["charged"], drops["isotope"], drops["elements"]) == (1, 1, 1)
    assert (frame.tier == "pubchem").sum() == 3 and drops["trimmed"] == 3      # n_pubchem = 3; the reserve is not used
    # six of the nine drawn were examined to find three: each stands for 10 * 9 / 6 window structures
    assert frame[frame.tier == "pubchem"].ht_weight.tolist() == pytest.approx([15.0] * 3)
    assert frame[frame.tier == "truth"].ht_weight.iloc[0] == 1.0


def test_representation_switch(index, pcfg):
    truth_key = metric.metric_key(SAL)
    mol = dict(molecule_id="q1", metric_key=truth_key, formula="C7H6O3")
    kekule = "OC(=O)C1=CC=C(O)C=C1"                                      # 4-hydroxybenzoic acid as PubChem writes it
    rows = [dict(tier="truth", cand_key=truth_key, src_smiles=None, ident=truth_key, weight=1.0),
            dict(tier="pubchem", cand_key=None, src_smiles=kekule, ident="3", weight=1.0)]
    (canon, _), _, _ = _finalize(index, pcfg, mol, rows, "canonical")
    (stored, _), _, _ = _finalize(index, pcfg, mol, rows, "stored")
    assert stored[1]["smiles"] == kekule and stored[0]["smiles"] == SAL
    assert canon[1]["smiles"] == metric.describe(kekule)["canon_smiles"] != kekule
    assert canon[1]["src_smiles"] == kekule                              # the string whose key is cand_key is kept


def test_check_pools_catches_a_missing_or_doubled_truth():
    mols = pd.DataFrame({"molecule_id": ["a", "b"], "metric_key": ["K1", "K2"]})
    good = pd.DataFrame({"molecule_id": ["a", "a", "b"], "cand_key": ["K1", "X", "K2"], "is_true": [True, False, True],
                         "smiles": ["C", "CC", "CCC"]})
    pools.check_pools(good, mols)
    with pytest.raises(AssertionError):
        pools.check_pools(good.assign(is_true=[True, False, False]), mols)
    with pytest.raises(AssertionError):
        pools.check_pools(good.assign(is_true=[True, True, True]), mols)
    with pytest.raises(AssertionError):
        pools.check_pools(good.assign(cand_key=["X", "K1", "K2"]), mols)      # the flagged row is not the truth
    with pytest.raises(AssertionError):
        pools.check_pools(pd.concat([good, good.iloc[[1]]]), mols)            # the same key twice
