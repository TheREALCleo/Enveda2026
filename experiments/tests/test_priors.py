"""Prior tables with a structure hidden equal prior tables that never held it, and are restored afterwards."""
import copy

import numpy as np
import pandas as pd
import pytest

from experiments import metric
from experiments.priors import PRIOR_COLUMNS, HidingPriors, prior_frame
from features.f3_cs.compute import parse
from features.f3_cs.priors import PriorTables

SMILES = ["O=C(O)c1ccccc1O", "O=C(O)c1cccc(O)c1", "O=C(O)c1ccc(O)cc1", "COC(=O)c1ccccc1O", "CCOC(=O)c1ccccc1O",
          "CCN(CC)CC", "CCCCCCCCCN", "c1ccc2[nH]ccc2c1", "Cc1c[nH]c2ccccc12", "OCC1OC(O)C(O)C(O)C1O", "O=c1cc(-c2ccccc2)oc2ccccc12",
          "O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12"]
OUTSIDE = "O=Cc1ccc(O)c(O)c1"       # C7H6O3 isomer that is not a training structure
TRUTH = SMILES[0]


def _tables(smiles):
    df = pd.DataFrame({"smiles": smiles, "metric_key": [metric.metric_key(s) for s in smiles]})
    return PriorTables.build(df, smiles_col="smiles", key_col=None), df.metric_key.tolist()


@pytest.fixture()
def hp():
    return HidingPriors(*_tables(SMILES))


def _row(d):
    return np.array([d[c] for c in PRIOR_COLUMNS], dtype=np.float64)


def test_own_row_is_left_out_like_the_feature_code_does(hp):
    for s in SMILES:
        mol = parse(s)
        assert np.allclose(_row(hp.features(mol, metric.metric_key(s))), _row(hp.t.features(mol)), equal_nan=True)


def test_hiding_the_truth_equals_tables_built_without_it(hp):
    truth_key = metric.metric_key(TRUTH)
    without, keys_without = _tables([s for s in SMILES if s != TRUTH])
    ref = HidingPriors(without, keys_without)
    with hp.hidden([truth_key]):
        for s in SMILES + [OUTSIDE]:
            mol, key = parse(s), metric.metric_key(s)
            got = _row(hp.features(mol, key))
            want = _row(ref.features(mol, key))
            assert np.allclose(got, want, equal_nan=True), s


def test_the_leak_this_closes(hp):
    """With the truth still in the tables, an outside isomer counts one more same-formula structure than the truth."""
    truth_key = metric.metric_key(TRUTH)
    truth_row = hp.features(parse(TRUTH), truth_key)
    visible = hp.features(parse(OUTSIDE), metric.metric_key(OUTSIDE))
    assert visible["cs_prior_formula_logn"] > truth_row["cs_prior_formula_logn"]
    with hp.hidden([truth_key]):
        hidden = hp.features(parse(OUTSIDE), metric.metric_key(OUTSIDE))
        assert hidden["cs_prior_formula_logn"] == pytest.approx(truth_row["cs_prior_formula_logn"])
        assert hp.features(parse(TRUTH), truth_key) == pytest.approx(truth_row, nan_ok=True)


def test_tables_are_restored_exactly(hp):
    t = hp.t
    before = (copy.deepcopy(t.scaffold_n), copy.deepcopy(t.ringsys_n), copy.deepcopy(t.formula_n), t.fps.copy(), dict(t.key_index))
    with hp.hidden([metric.metric_key(SMILES[0]), metric.metric_key(SMILES[7]), "NOTAKEY"]):
        hp.features(parse(SMILES[3]), metric.metric_key(SMILES[3]))
        with hp.hidden([metric.metric_key(SMILES[0])]):              # nesting the same key is harmless
            pass
        assert t.fps[int(t.rank[0])].sum() == 0
    after = (t.scaffold_n, t.ringsys_n, t.formula_n, t.fps, t.key_index)
    assert before[0] == after[0] and before[1] == after[1] and before[2] == after[2] and before[4] == after[4]
    assert np.array_equal(before[3], after[3]) and not hp._hidden


def test_restored_even_when_the_block_raises(hp):
    key = metric.metric_key(SMILES[0])
    n = hp.t.formula_n[hp.t.row_formula[0]]
    with pytest.raises(RuntimeError):
        with hp.hidden([key]):
            raise RuntimeError("boom")
    assert hp.t.formula_n[hp.t.row_formula[0]] == n and not hp._hidden


def test_prior_frame_hides_the_truth_for_class2_groups_only(hp):
    truth_key = metric.metric_key(TRUTH)
    cand = [TRUTH, SMILES[1], OUTSIDE, "not a smiles"]
    pairs = pd.DataFrame({"molecule_id": ["m|class2"] * 4 + ["m|class1_strict"] * 4, "smiles": cand * 2,
                          "cand_key": [metric.metric_key(s) or "NOKEY" for s in cand] * 2})
    out = prior_frame(pairs, hp, {"m|class2": [truth_key], "m|class1_strict": []})
    assert out.shape == (8, 4) and out.dtype == np.float32
    f = PRIOR_COLUMNS.index("cs_prior_formula_logn")
    assert out[2, f] < out[6, f]                    # the outside isomer counts the truth only where the truth is public
    assert out[0, f] == out[4, f]                   # the truth never counts itself
    assert np.isnan(out[3]).all() and np.isnan(out[7]).all()
    assert np.allclose(out[4], _row(hp.features(parse(TRUTH), truth_key)), equal_nan=True)
