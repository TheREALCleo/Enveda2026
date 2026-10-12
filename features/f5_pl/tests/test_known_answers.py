"""Known answers for the features the other test files do not pin down."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rdkit")

from rdkit import Chem, DataStructs
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

from features.f5_pl import compute as C
from features.f5_pl import library as L
from features.f5_pl import similarity as sim
from features.f5_pl.tests import synth as S

_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def _fp(smiles):
    return _GEN.GetFingerprint(Chem.MolFromSmiles(smiles))


def _tani(a, b):
    return DataStructs.TanimotoSimilarity(_fp(a), _fp(b))


def _maccs(smiles):
    v = np.zeros(167)
    v[list(MACCSkeys.GenMACCSKeys(Chem.MolFromSmiles(smiles)).GetOnBits())] = 1
    return v[1:]


def _run(spectra, pairs, lib, **kw):
    return C.compute(pd.DataFrame(spectra), pairs, lib, all_features=True, **kw)


def test_replicates_consensus_and_competitor_details():
    second = ([65.04, 93.03, 121.03, 77.04], [1.0, 0.2, 0.3, 0.6])       # a second, different spectrum of SAL
    rows = [S.lib_row(S.SAL, S.S_SAL), S.lib_row(S.SAL, second, src="riken", ce=(60.0,)),
            S.lib_row(S.HB3, S.S_HB3), S.lib_row(S.HB4, S.S_HB4)]
    lib = L.build_library(pd.DataFrame(rows))
    pmz = S.mh(S.SAL)
    out = _run([S.query_row("m1", "s1", S.S_SAL, pmz)], S.pairs_for("m1", [S.SAL, S.HB3, S.HB4]), lib)
    sal, hb3, hb4 = (out.loc[("m1", S.key(x))] for x in (S.SAL, S.HB3, S.HB4))
    q_mz, q_it = np.array(S.S_SAL[0]), np.array(S.S_SAL[1])
    prep = lambda p: sim.prep_peaks(np.array(p[0]), np.array(p[1]), pmz)
    score = lambda p: sim.score_block(q_mz, q_it, pmz, sim.Block.from_spectra([prep(p)], [pmz]))
    s2 = float(score(second)["entw"][0])
    assert 0.2 < s2 < 0.95
    assert sal["pl_own_2nd_ref"] == pytest.approx(s2, abs=1e-6)                 # the best row scores 1.0
    assert sal["pl_own_ref_median"] == pytest.approx((1.0 + s2) / 2, abs=1e-6)
    assert sal["pl_own_top5_entw"] == pytest.approx(1.0, abs=1e-6)
    assert sal["pl_own_nmatch_max"] == 3 and hb4["pl_own_nmatch_max"] == 2
    assert np.isnan(hb3["pl_own_2nd_ref"])                                       # a single row has no replicate
    # consensus of the two SAL rows holds a peak (77.04) the query lacks: all of the query is found, not all of the reference
    assert sal["pl_own_cons_qshare"] == pytest.approx(1.0, abs=1e-6) and 0.5 < sal["pl_own_cons_rshare"] < 1.0
    # HB3 shares only 65.04 with the query: 0.3 of 1.9 query intensity, 1.0 of 1.7 reference intensity
    assert hb3["pl_own_cons_qshare"] == pytest.approx(0.3 / 1.9, abs=1e-6)
    assert hb3["pl_own_cons_rshare"] == pytest.approx(1.0 / 1.7, abs=1e-6)
    # every structure in the window is an isomer here, so the isomer competition equals the general one
    assert sal["pl_hit_best_isomer"] == pytest.approx(sal["pl_hit_best_other"])
    assert hb3["pl_hit_best_isomer"] == pytest.approx(1.0, abs=1e-6)
    # for HB3 the best competing hit is SAL: Tanimoto to it, and its three matched peaks
    assert hb3["pl_hit_other_tanimoto"] == pytest.approx(_tani(S.HB3[0], S.SAL[0]), abs=1e-6)
    assert hb3["pl_hit_best_other_nmatch"] == 3
    winner = S.HB4 if hb4["pl_own_entw_max"] > hb3["pl_own_entw_max"] else S.HB3
    assert sal["pl_hit_other_tanimoto"] == pytest.approx(_tani(S.SAL[0], winner[0]), abs=1e-6)
    assert sal["pl_hit_best_other_nmatch"] == out.loc[("m1", S.key(winner)), "pl_own_nmatch_best"]


def test_single_neighbour_makes_every_analog_summary_explicit():
    msal_peaks = ([65.04, 92.02, 120.02, 136.05], [0.2, 0.5, 1.0, 0.4])
    lib = L.build_library(pd.DataFrame([S.lib_row(S.MSAL, msal_peaks), S.lib_row(S.TEA, S.S_TEA),
                                        S.lib_row(S.HB3, S.S_HB3)]))
    peaks = ([m + S.CH2 for m in msal_peaks[0]], msal_peaks[1])
    out = _run([S.query_row("m1", "s1", peaks, S.mh(S.ESAL))], S.pairs_for("m1", [S.ESAL, S.NON]), lib)
    esal = out.loc[("m1", S.key(S.ESAL))]
    t = _tani(S.ESAL[0], S.MSAL[0])
    a, b = _fp(S.ESAL[0]), _fp(S.MSAL[0])
    inter = len(set(a.GetOnBits()) & set(b.GetOnBits()))
    assert esal["pl_ana_n_ge06"] == 1                                            # methyl salicylate is the only neighbour
    for name in ("pl_ana_prop_wmean", "pl_ana_tani_max10", "pl_ana_tani_mean10", "pl_ana_pos_prop_max"):
        assert esal[name] == pytest.approx(t, abs=1e-6), name
    assert np.isnan(esal["pl_ana_neg_prop_max"])                                 # no negative spectrum
    assert esal["pl_ana_cover_wmean"] == pytest.approx(inter / a.GetNumOnBits(), abs=1e-6)
    assert esal["pl_ana_contain_wmean"] == pytest.approx(inter / b.GetNumOnBits(), abs=1e-6)
    assert esal["pl_ana_dform_atoms_w"] == 1                                     # one carbon apart
    # MACCS log-likelihood with one neighbour of weight 1: p_k = (key_k + prior_k) / 2
    lib_keys = np.stack([_maccs(s[0]) for s in (S.MSAL, S.TEA, S.HB3)])
    prior = np.clip(lib_keys.mean(0), 0.01, 0.99)
    p = np.clip((_maccs(S.MSAL[0]) + prior) / 2.0, 1e-4, 1 - 1e-4)
    x = _maccs(S.ESAL[0])
    expected = np.mean(x * np.log(p / prior) + (1 - x) * np.log((1 - p) / (1 - prior)))
    assert esal["pl_ana_knn_maccs_ll"] == pytest.approx(expected, abs=1e-6)
    assert esal["pl_ana_knn_maccs_ll"] > out.loc[("m1", S.key(S.NON)), "pl_ana_knn_maccs_ll"]


NITRO = ["O=[N+]([O-])c1ccccc1", "Cc1ccc([N+](=O)[O-])cc1", "O=[N+]([O-])c1ccc(Cl)cc1", "CC[N+](=O)[O-]",
         "O=[N+]([O-])c1ccc(O)cc1", "O=[N+]([O-])c1cccc(C)c1", "CCC[N+](=O)[O-]", "O=[N+]([O-])c1ccncc1"]
PLAIN = ["c1ccccc1C", "Cc1ccc(C)cc1", "Clc1ccc(C)cc1", "CCCC", "Oc1ccc(C)cc1", "Cc1cccc(C)c1", "CCCCC", "Cc1ccncc1"]
CAND_NITRO, CAND_PLAIN = ("O=[N+]([O-])c1ccc(F)cc1", ""), ("Fc1ccc(C)cc1", "")
SUPPORT = np.log((8 + 2.5) / 13 / 0.5)             # ln(P/prior) for a key all 8 structures of the unit have, prior 0.5
AGAINST = np.log((1 - (8 + 2.5) / 13) / 0.5)


def test_fragment_table_summaries():
    rows = [S.lib_row((smi, "C6H5NO2"), ([46.005, 60.0 + i], [1.0, 0.5]), pmz=200.0 + i) for i, smi in enumerate(NITRO)]
    rows += [S.lib_row((smi, "C7H8"), ([71.049, 80.0 + i], [1.0, 0.5]), pmz=200.0 + i) for i, smi in enumerate(PLAIN)]
    lib = L.build_library(pd.DataFrame(rows))
    q = S.query_row("m1", "s1", ([46.005, 150.0], [1.0, 0.3]), 250.0)          # two units; 150.0 is in no library row
    out = _run([q], S.pairs_for("m1", [CAND_NITRO, CAND_PLAIN]), lib)
    yes, no = out.iloc[0], out.iloc[1]
    for row in (yes, no):
        assert row["pl_te_frag_present_llr"] + row["pl_te_frag_absent_llr"] == pytest.approx(row["pl_te_frag_llr"], abs=1e-6)
    # the silent unit contributes exactly 0, so the informative unit is twice the mean
    assert yes["pl_te_frag_best_unit"] == pytest.approx(2 * yes["pl_te_frag_llr"], abs=1e-6) and yes["pl_te_frag_worst_unit"] == 0
    assert no["pl_te_frag_worst_unit"] == pytest.approx(2 * no["pl_te_frag_llr"], abs=1e-6) and no["pl_te_frag_best_unit"] == 0
    assert yes["pl_te_frag_frac_units_pos"] == 0.5 and no["pl_te_frag_frac_units_pos"] == 0.0
    assert yes["pl_te_frag_n_keys_pos"] >= 1 and no["pl_te_frag_n_keys_neg"] >= 1
    assert yes["pl_te_frag_n_keys_pos"] > no["pl_te_frag_n_keys_pos"]
    assert yes["pl_te_frag_n_keys_neg"] < no["pl_te_frag_n_keys_neg"]
    # one eligible unit (46.005, eight nitro structures): mean Tanimoto to them is both the mean and the max
    expected = np.mean([_tani(CAND_NITRO[0], s) for s in NITRO])
    assert yes["pl_te_bin_tanimoto"] == pytest.approx(expected, abs=1e-6)
    assert yes["pl_te_bin_tanimoto_max"] == pytest.approx(expected, abs=1e-6)
    assert yes["pl_te_bin_tanimoto_max"] > no["pl_te_bin_tanimoto_max"]
    # nothing in this library shares a neutral loss with the query
    assert yes["pl_te_loss_llr"] == 0 and yes["pl_te_loss_frac_units_pos"] == 0


def test_loss_table_summaries():
    # here the nitro structures share a LOSS of 46.005 from different precursors; fragment m/z never coincide
    rows = [S.lib_row((smi, "C6H5NO2"), ([200.0 + 3 * i - 46.005, 60.0 + i], [1.0, 0.5]), pmz=200.0 + 3 * i)
            for i, smi in enumerate(NITRO)]
    rows += [S.lib_row((smi, "C7H8"), ([200.5 + 3 * i - 71.049, 80.0 + i], [1.0, 0.5]), pmz=200.5 + 3 * i)
             for i, smi in enumerate(PLAIN)]
    lib = L.build_library(pd.DataFrame(rows))
    q = S.query_row("m1", "s1", ([260.0 - 46.005, 33.3], [1.0, 0.3]), 260.0)
    out = _run([q], S.pairs_for("m1", [CAND_NITRO, CAND_PLAIN]), lib)
    yes, no = out.iloc[0], out.iloc[1]
    assert yes["pl_te_frag_llr"] == 0                                           # fragment table is silent
    assert yes["pl_te_loss_llr"] > 0 > no["pl_te_loss_llr"]
    assert yes["pl_te_loss_best_key"] == pytest.approx(SUPPORT / 2, abs=1e-3)   # mean over two units, one silent
    assert no["pl_te_loss_worst_key"] == pytest.approx(AGAINST / 2, abs=1e-3)
    assert yes["pl_te_loss_frac_units_pos"] == 0.5 and no["pl_te_loss_frac_units_pos"] == 0.0
    assert yes["pl_te_loss_cos"] > 0 > no["pl_te_loss_cos"]
    assert yes["pl_te_morgan_loss_llr"] > 0 > no["pl_te_morgan_loss_llr"]
