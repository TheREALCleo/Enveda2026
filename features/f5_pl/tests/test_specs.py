import collections

import pytest

from features.f5_pl.specs import SPECS


def test_specs_are_valid_ledger_rows():
    problems = [p for s in SPECS for p in s.problems()]
    assert problems == []
    names = [s.name for s in SPECS]
    assert [n for n, k in collections.Counter(names).items() if k > 1] == []
    for s in SPECS:
        assert s.family == "f5_pl" and s.name.startswith("pl_")
        assert s.needs_library and s.leakage == "oof", s.name
        assert s.group in ("ref", "own", "hit", "ana", "te"), s.name
        assert s.name.split("_")[1] == s.group, s.name
        if s.status == "dropped":
            assert s.notes.strip(), f"{s.name}: a dropped row needs its reason in notes"


def test_feature_names_match_the_live_specs():
    pytest.importorskip("rdkit")
    from features.f5_pl import compute as C
    live = [s.name for s in SPECS if s.status != "dropped"]
    assert C.FEATURE_NAMES == live
    assert C.ALL_NAMES == [s.name for s in SPECS]


def test_placeholder_test_file_runs():
    """Interface check only: compute must run unchanged on the visible test.parquet."""
    pytest.importorskip("rdkit")
    import numpy as np
    import pandas as pd
    from features.common import sample
    from features.f5_pl import build_cache
    from features.f5_pl import compute as C
    try:
        test = sample.load_test_placeholder()
    except Exception:
        pytest.skip("test.parquet not available")
    if not build_cache.LIB_NPZ.exists():
        pytest.skip("sample library cache not built")
    lib = build_cache.load_sample_library()
    mids = test.molecule_id.drop_duplicates().head(5).tolist()
    sub = test[test.molecule_id.isin(mids)]
    dummy = [("CCO", "LFQSCWFLJHTTHZ"), ("O=C(O)c1ccccc1O", "YGSDEFSMJLZEOE"), ("c1ccccc1", "UHOVQNZJYSORNB"),
             ("not a smiles", "XXXXXXXXXXXXXX")]
    pairs = pd.DataFrame([dict(molecule_id=m, cand_key=k, smiles=s) for m in mids for s, k in dummy])
    out = C.compute(sub, pairs, lib)
    assert list(out.columns) == C.FEATURE_NAMES and len(out) == len(pairs)
    assert (out.dtypes == "float32").all() and not np.isinf(out.to_numpy()).any()
    assert out.notna().any(axis=None)
