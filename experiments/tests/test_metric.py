"""The official key against the documented examples, and MRR@25 arithmetic."""
import numpy as np
import pytest

from experiments import metric
from features.common.paths import metric_key as official

GLUCOSE_STEREO = "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O"
GLUCOSE_FLAT = "OCC1OC(O)C(O)C(O)C1O"


def test_glucose_with_and_without_stereo_is_the_documented_key():
    assert metric.metric_key(GLUCOSE_STEREO) == "WQZGKKKJIJFFOK"
    assert metric.metric_key(GLUCOSE_FLAT) == "WQZGKKKJIJFFOK"
    assert metric.describe(GLUCOSE_STEREO)["metric_key"] == "WQZGKKKJIJFFOK"


def test_describe_agrees_with_the_reference_implementation():
    smiles = [GLUCOSE_STEREO, "CC(=O)Oc1ccccc1C(=O)O", "Oc1ccccn1", "O=c1cccc[nH]1", "C[N+](C)(C)CC(=O)[O-]",
              "CC/C=C\\C[C@H](O)CC(=O)O", "c1ccc2[nH]ccc2c1", "CCO", "COC"]
    for s in smiles:
        assert metric.describe(s)["metric_key"] == official(s)


def test_tautomers_share_a_key_and_constitutional_isomers_do_not():
    assert metric.metric_key("Oc1ccccn1") == metric.metric_key("O=c1cccc[nH]1")
    assert metric.metric_key("CCO") != metric.metric_key("COC")


def test_unparseable_smiles_has_no_key():
    assert metric.metric_key("not a smiles") is None
    assert metric.metric_key("") is None
    assert metric.metric_key(None) is None
    assert metric.describe("C1CC")["metric_key"] is None


def test_describe_by_products():
    d = metric.describe(GLUCOSE_STEREO)
    assert d["formula"] == "C6H12O6"
    assert abs(d["mono_mass"] - 180.0633881) < 1e-5
    assert d["charge"] == 0 and d["heavy_atoms"] == 12 and not d["has_isotope"]
    assert "@" not in d["canon_smiles"]                       # stereo is gone
    assert metric.metric_key(d["canon_smiles"]) == d["metric_key"]
    assert metric.describe("CC(=O)Oc1ccccc1C(=O)O")["scaffold"] == "c1ccccc1"
    assert metric.describe("CCCCO")["scaffold"] == ""
    assert metric.describe("[13CH3]O")["has_isotope"]
    assert metric.describe("C[N+](C)(C)C")["charge"] == 1


def test_reciprocal_rank_values_and_cutoff():
    assert metric.reciprocal_rank(0) == 1.0
    assert metric.reciprocal_rank(1) == 0.5
    assert metric.reciprocal_rank(24) == pytest.approx(0.04)
    assert metric.reciprocal_rank(25) == 0.0                  # rank 26 is past the list
    assert metric.reciprocal_rank(0, 1) == pytest.approx((1.0 + 0.5) / 2)       # tie for first: rank 1 or 2
    assert metric.reciprocal_rank(24, 1) == pytest.approx((1 / 25 + 0.0) / 2)   # tie across the cutoff
    assert metric.reciprocal_rank(3, 2) == pytest.approx((1 / 4 + 1 / 5 + 1 / 6) / 3)


def test_group_rr_ranks_ties_missing_truth_and_nan():
    group = ["a"] * 4 + ["b"] * 3 + ["c"] * 2 + ["d"] * 3
    score = [0.9, 0.8, 0.7, 0.1, 0.5, 0.5, 0.2, 0.3, 0.1, np.nan, 0.4, np.nan]
    truth = [0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0]
    out = metric.group_rr(group, score, np.array(truth, bool))
    assert out.loc["a", "rr"] == pytest.approx(0.5)           # one decoy ahead
    assert out.loc["b", "rr"] == pytest.approx(0.75)          # tied with one decoy for first
    assert out.loc["c", "rr"] == 0.0 and not out.loc["c", "has_truth"]   # truth not in the pool
    assert out.loc["d", "rr"] == pytest.approx((1 / 2 + 1 / 3) / 2)      # NaN ranks last, tied with the other NaN
    assert out.rr.mean() == pytest.approx((0.5 + 0.75 + 0.0 + (1 / 2 + 1 / 3) / 2) / 4)


def test_group_rr_rejects_two_true_candidates():
    with pytest.raises(ValueError):
        metric.group_rr(["a", "a"], [1.0, 0.5], np.array([True, True]))


def test_group_rr_cutoff_at_25():
    n = 40
    score = np.arange(n, 0, -1, dtype=float)
    for pos, want in ((0, 1.0), (24, 1 / 25), (25, 0.0), (39, 0.0)):
        truth = np.zeros(n, bool)
        truth[pos] = True
        assert metric.group_rr(["g"] * n, score, truth).rr.iloc[0] == pytest.approx(want)


def test_window_extrapolation_uses_sampling_weights():
    # one sampled decoy ahead that stands for 30 window structures puts the truth at rank 31
    out = metric.group_rr(["g"] * 3, [0.9, 0.5, 0.1], np.array([False, True, False]), weight=[30.0, 1.0, 30.0])
    assert out.rr.iloc[0] == 0.5 and out.rank_window.iloc[0] == 31.0 and out.rr_window.iloc[0] == 0.0
    out = metric.group_rr(["g"] * 3, [0.9, 0.5, 0.1], np.array([False, True, False]), weight=[4.0, 1.0, 30.0])
    assert out.rr_window.iloc[0] == pytest.approx(1 / 5)


def test_top_k_keeps_the_best_distinct_candidates():
    out = metric.top_k(["g"] * 4, ["x", "y", "x", "z"], [0.1, 0.9, 0.8, 0.5], k=2)
    assert out.cand.tolist() == ["y", "x"]


def test_scorer_duplicates_occupy_ranks_and_later_copies_add_nothing():
    sol = {"m1": GLUCOSE_STEREO, "m2": "CCO", "m3": "CCO", "m4": "CCO"}
    sub = {"m1": f"CCO;CCO;{GLUCOSE_FLAT};{GLUCOSE_FLAT}",     # two wasted slots, truth third, its copy adds nothing
           "m2": " CCO ; ;COC",                                # whitespace and empty pieces are dropped
           "m3": "not_a_smiles;CCO"}                           # an unparseable guess still occupies rank 1
    mrr, per = metric.score_submission(sol, sub)
    assert per == {"m1": pytest.approx(1 / 3), "m2": 1.0, "m3": 0.5, "m4": 0.0}   # m4 is missing: scores 0
    assert mrr == pytest.approx((1 / 3 + 1.0 + 0.5 + 0.0) / 4)


def test_scorer_accepts_tautomers_and_several_answers_and_enforces_limits():
    mrr, _ = metric.score_submission({"m": "Oc1ccccn1"}, {"m": "O=c1cccc[nH]1"})
    assert mrr == 1.0
    mrr, _ = metric.score_submission({"m": "CCO,COC"}, {"m": "CCC;COC"})
    assert mrr == 0.5
    with pytest.raises(ValueError):
        metric.score_submission({"m": "CCO"}, {"m": ";".join(["CCC"] * 26)})
    with pytest.raises(ValueError):
        metric.score_submission({"m": "CCO"}, {"m": " ; "})


def test_scorer_agrees_with_group_rr_on_keys():
    cands = {"CCO": 0.2, "COC": 0.9, "CCC": 0.5, "CCN": 0.4}
    keys = {s: metric.metric_key(s) for s in cands}
    order = sorted(cands, key=cands.get, reverse=True)
    mrr, _ = metric.score_submission({"m": "CCO"}, {"m": ";".join(order)})
    rr = metric.group_rr(["m"] * 4, [cands[s] for s in cands], np.array([s == "CCO" for s in cands])).rr.iloc[0]
    assert mrr == pytest.approx(rr) == pytest.approx(1 / 4)
    assert len(set(keys.values())) == 4
