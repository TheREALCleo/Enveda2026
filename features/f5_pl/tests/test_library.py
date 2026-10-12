import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rdkit")

from features.f5_pl import library as L
from features.f5_pl.tests import synth as S


def test_instrument_family():
    fam = L.instrument_family
    assert fam("timsTOF") == L.INST_TIMS
    for name in ("Orbitrap", "ESI-QFT", "LC-ESI-ITFT", "Hybrid FT", "Q-Exactive Plus", "LC-ESI-QEHF"):
        assert fam(name) == L.INST_FT, name
    for name in ("LC-ESI-QTOF", "qTof", "Maxis II HD Q-TOF Bruker", "impact HD", "LC-ESI-ITTOF"):
        assert fam(name) == L.INST_QTOF, name
    for name in ("LC-ESI-QQ", "Flow-injection QqQ/MS", "Linear Ion Trap", "QIT", "LC-ESI-IT", "Quattro_QQQ:10eV"):
        assert fam(name) == L.INST_LOW, name
    for name in (None, "", "nan", "N/A", "in source CID"):
        assert fam(name) == L.INST_UNKNOWN, name


def test_redundant_merged_definition():
    groups = ["a", "a", "a", "a", "b"]
    energies = [(20.0,), (40.0,), (20.0, 40.0), (20.0, 60.0), (20.0, 40.0)]
    assert L.redundant_merged(groups, energies).tolist() == [False, False, True, False, False]


def test_build_groups_rows_by_metric_key():
    rows = S.base_library_rows()
    # same compound drawn with opposite stereo: one metric key, one structure
    rows += [S.lib_row(("C[C@H](N)C(=O)O", "C3H7NO2"), ([44.05], [1.0])),
             S.lib_row(("C[C@@H](N)C(=O)O", "C3H7NO2"), ([44.05], [1.0]), src="mona")]
    lib = L.build_library(pd.DataFrame(rows))
    assert lib.n_rows == len(rows) and lib.n_struct == 6
    s = lib.key_to_struct[S.metric_key("CC(N)C(=O)O")]
    assert lib.struct_ptr[s + 1] - lib.struct_ptr[s] == 2
    assert np.all(np.diff(lib.row_struct) >= 0)
    sal = lib.key_to_struct[S.key(S.SAL)]
    assert lib.struct_mass[sal] == pytest.approx(138.0317, abs=1e-3)
    assert lib.row_mass_ok.all() and (lib.row_nmol == 1).all()
    assert lib.structs_in_window(138.0317, 10.0).size == 3          # three C7H6O3 isomers


def test_visible_masks_by_key_and_by_key_source():
    lib = L.build_library(pd.DataFrame(S.base_library_rows()))
    sal = lib.key_to_struct[S.key(S.SAL)]
    rows = np.arange(lib.struct_ptr[sal], lib.struct_ptr[sal + 1])
    assert lib.visible(None).all()
    vis = lib.visible([S.key(S.SAL)])
    assert not vis[rows].any() and vis.sum() == lib.n_rows - 2
    vis = lib.visible([(S.key(S.SAL), "riken")])
    assert vis[rows].sum() == 1 and vis.sum() == lib.n_rows - 1
    assert lib.visible(["NOTAKEYATALL00", (S.key(S.SAL), "no-such-library")]).all()


def test_tautomer_aliases_share_one_structure():
    a, b = "Oc1ccccn1", "O=c1cccc[nH]1"          # 2-hydroxypyridine / 2-pyridone
    if S.metric_key(a) != S.metric_key(b):
        pytest.skip("this RDKit build does not unify the pair")
    rows = [S.lib_row((a, "C5H5NO"), ([78.03], [1.0])), S.lib_row((b, "C5H5NO"), ([78.03], [1.0]), src="mona")]
    lib = L.build_library(pd.DataFrame(rows))
    assert lib.n_struct == 1
    assert not lib.visible([S.metric_key(a)]).any()


def test_save_and_load_round_trip(tmp_path):
    lib = L.build_library(pd.DataFrame(S.base_library_rows()))
    lib.save(tmp_path / "lib.npz")
    back = L.Library.load(tmp_path / "lib.npz")
    assert back.n_rows == lib.n_rows and back.struct_key.tolist() == lib.struct_key.tolist()
    assert np.array_equal(back.pk_mz, lib.pk_mz) and np.array_equal(back.row_redundant, lib.row_redundant)


def test_binned_matrices_follow_visible_rows_only_at_query_time():
    lib = L.build_library(pd.DataFrame(S.base_library_rows()))
    B = lib.binned(1)
    assert B["rows"].size == lib.n_rows and B["LT"].shape[1] == lib.n_rows
    assert lib.binned(-1)["rows"].size == 0
    # one row per structure block, in structure order
    assert np.array_equal(B["sidx"], np.unique(lib.row_struct))
