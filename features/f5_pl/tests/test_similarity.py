import numpy as np
import pytest

from features.f5_pl import similarity as sim


def _blk(*spectra, pmz=None):
    prepared = [(np.asarray(m, float), np.asarray(i, float)) for m, i in spectra]
    return sim.Block.from_spectra(prepared, [np.nan] * len(prepared) if pmz is None else pmz)


def test_identical_spectra_score_one():
    mz, it = np.array([65.04, 93.03, 121.03]), np.array([0.3, 0.6, 1.0])
    r = sim.score_block(mz, it, 139.04, _blk((mz, it), pmz=[139.04]))
    for k in ("ent", "entw", "cos", "wcos", "qshare", "rshare"):
        assert r[k][0] == pytest.approx(1.0, abs=1e-12)
    assert r["nmatch"][0] == 3 and r["nq"][0] == 3 and r["nr"][0] == 3


def test_disjoint_spectra_score_zero_and_empty_is_nan():
    mz, it = np.array([65.04, 93.03]), np.array([1.0, 0.5])
    blk = _blk(([70.0, 80.0], [1.0, 1.0]), (np.zeros(0), np.zeros(0)))
    r = sim.score_block(mz, it, np.nan, blk)
    assert r["entw"][0] == 0.0 and r["cos"][0] == 0.0 and r["nmatch"][0] == 0
    assert np.isnan(r["entw"][1]) and np.isnan(r["cos"][1])
    empty_q = sim.score_block(np.zeros(0), np.zeros(0), np.nan, blk)
    assert np.isnan(empty_q["entw"]).all()


def test_cosine_worked_example():
    # query (1, 0.25) against reference (1, 1) on the same two m/z: (1 + 0.5) / sqrt(1.25 * 2)
    r = sim.score_block(np.array([100.0, 200.0]), np.array([1.0, 0.25]), np.nan, _blk(([100.0, 200.0], [1.0, 1.0])))
    assert r["cos"][0] == pytest.approx(1.5 / np.sqrt(2.5), abs=1e-12)
    assert round(float(r["cos"][0]), 3) == 0.949


def test_entropy_similarity_matches_jensen_shannon():
    a = np.array([100.0, 50.0]) / 150.0
    b = np.array([0.5, 0.5])
    h = lambda p: -(p * np.log(p)).sum()
    expected = 1.0 - (2 * h((a + b) / 2) - h(a) - h(b)) / np.log(4)
    r = sim.score_block(np.array([100.0, 200.0]), np.array([1.0, 0.5]), np.nan, _blk(([100.0, 200.0], [1.0, 1.0])))
    assert r["ent"][0] == pytest.approx(expected, abs=1e-12)
    assert round(float(r["ent"][0]), 3) == 0.979


def test_entropy_weight_follows_li_2021():
    it = np.array([1.0, 0.5])
    p = it / it.sum()
    s = -(p * np.log(p)).sum()
    assert np.allclose(sim.entropy_weight(it), it ** (0.25 + 0.25 * s))
    many = np.ones(40)                      # entropy ln 40 = 3.69 >= 3: untouched
    assert np.allclose(sim.entropy_weight(many), many)


def test_tolerance_is_one_hundredth_dalton():
    blk = _blk(([100.009], [1.0]), ([100.011], [1.0]))
    r = sim.score_block(np.array([100.0]), np.array([1.0]), np.nan, blk)
    assert r["nmatch"][0] == 1 and r["nmatch"][1] == 0


def test_ch2_shift_is_seen_by_modified_cosine_only():
    ch2 = 14.01565
    mz, it = np.array([65.04, 92.02, 120.02, 136.05]), np.array([0.2, 0.5, 1.0, 0.4])
    r = sim.hybrid_block(mz + ch2, it, 153.05 + ch2, _blk((mz, it), pmz=[153.05]))
    assert r["cos"][0] == 0.0
    assert r["hcos"][0] == pytest.approx(1.0, abs=1e-9)
    assert r["hentw"][0] == pytest.approx(1.0, abs=1e-9)
    assert r["shift_share"][0] == pytest.approx(1.0) and r["hnmatch"][0] == 4
    same = sim.hybrid_block(mz, it, 153.05, _blk((mz, it), pmz=[153.05]))
    assert same["cos"][0] == pytest.approx(1.0) and same["shift_share"][0] == 0.0


def test_hybrid_assignment_is_greedy_by_product():
    # methyl ester chemistry: 121.03 + CH2 lands on the reference peak at 135.04, so the shifted
    # query peak at 135.046 has a weak direct partner (135.04, 0.4) and a strong shifted one (121.03, 1.0)
    ch2 = 14.01565
    mz, it = np.array([65.04, 92.02, 121.03, 135.04]), np.array([0.2, 0.5, 1.0, 0.4])
    r = sim.hybrid_block(mz + ch2, it, 153.05 + ch2, _blk((mz, it), pmz=[153.05]))
    assert r["cos"][0] == pytest.approx(np.sqrt(0.4) / 2.1, abs=1e-9)        # 0.301: the one direct pair
    assert r["hcos"][0] == pytest.approx(1.0, abs=1e-9) and r["hnmatch"][0] == 4
    # equal products: the direct pair wins and blocks the shifted one
    tie = sim.hybrid_block(np.array([100.0, 110.0]), np.array([1.0, 1.0]), 210.0, _blk(([100.0], [1.0]), pmz=[200.0]))
    assert tie["hnmatch"][0] == 1 and tie["shift_share"][0] == 0.0


def test_pair_cut_across_adducts():
    # the heavier ion has a peak inside the lighter ion's precursor region; the pair cut removes it
    q_mz, q_it = np.array([80.0, 100.0]), np.array([1.0, 1.0])
    blk = _blk(([80.0, 100.0, 139.0], [1.0, 1.0, 1.0]), pmz=[161.0])
    cut = sim.score_block(q_mz, q_it, 139.04, blk)
    assert cut["nr"][0] == 2 and cut["cos"][0] == pytest.approx(1.0)
    uncut = sim.score_block(q_mz, q_it, 139.04, blk, restrict=False)
    assert uncut["nr"][0] == 3 and uncut["cos"][0] < 1.0


def test_range_cut_ignores_peaks_below_the_reference_range():
    q_mz, q_it = np.array([41.0, 57.0, 121.0]), np.array([1.0, 1.0, 1.0])
    blk = _blk(([85.0, 121.0], [0.5, 1.0]))
    assert sim.score_block(q_mz, q_it, np.nan, blk)["nq"][0] == 3
    r = sim.score_block(q_mz, q_it, np.nan, blk, range_cut=True)
    assert r["nq"][0] == 1 and r["nr"][0] == 2 and r["nmatch"][0] == 1


def test_top_k_keeps_strongest_peaks():
    mz = np.arange(50.0, 60.0)
    it = np.linspace(0.1, 1.0, 10)
    r = sim.score_block(mz, it, np.nan, _blk((mz, it[::-1].copy())), top=5)
    assert r["nq"][0] == 5 and r["nr"][0] == 5 and r["nmatch"][0] == 0


def test_prep_peaks_cleaning_and_order_invariance():
    mz = np.array([50.0, 50.012, 80.0, 120.0, 199.0, 200.0, 201.5, 300.0])
    it = np.array([0.2, 0.2, 0.004, 1.0, 0.5, 9.0, 0.3, 0.9])
    pm, pi = sim.prep_peaks(mz, it, 200.0)
    # 199 to 201.5 sit in the precursor guard, 300 is above the +2 Da ceiling, 80 is under the 1 % floor
    assert np.allclose(pm, [50.006, 120.0]) and np.allclose(pi, [0.4, 1.0])
    order = np.random.default_rng(0).permutation(mz.size)
    pm2, pi2 = sim.prep_peaks(mz[order], it[order], 200.0)
    assert np.allclose(pm, pm2) and np.allclose(pi, pi2)
    assert sim.prep_peaks(None, None, 200.0)[0].size == 0
    assert sim.prep_peaks([], [], np.nan)[0].size == 0
    assert sim.prep_peaks([1.0, 2.0], [1.0], 200.0)[0].size == 0        # ragged input


def test_consensus_merges_and_renormalises():
    a = (np.array([100.0, 150.0]), np.array([1.0, 0.5]))
    b = (np.array([100.004, 180.0]), np.array([1.0, 1.0]))
    mz, it = sim.consensus([a[0], b[0]], [a[1], b[1]])
    assert np.allclose(mz, [100.002, 150.0, 180.0]) and np.allclose(it, [1.0, 0.25, 0.5])
