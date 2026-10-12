"""Known-answer and invariance tests for F3-cs. Run from the repo root:

    python -m pytest features/f3_cs/tests -q
"""
import numpy as np
import pandas as pd
import pytest

from features.common import vocab
from features.f3_cs import compute as cs
from features.f3_cs.smarts import SUBSTRUCTURE_DEFS

Q3G = "OCC1OC(Oc2c(-c3ccc(O)c(O)c3)oc3cc(O)cc(O)c3c2=O)C(O)C(O)C1O"       # quercetin 3-O-glucoside
Q3G_STEREO = "OC[C@H]1O[C@@H](Oc2c(-c3ccc(O)c(O)c3)oc3cc(O)cc(O)c3c2=O)[C@H](O)[C@@H](O)[C@@H]1O"
RUTIN = "CC1OC(OCC2OC(Oc3c(-c4ccc(O)c(O)c4)oc4cc(O)cc(O)c4c3=O)C(O)C(O)C2O)C(O)C(O)C1O"
VITEXIN = "OCC1OC(c2c(O)cc(O)c3c(=O)cc(-c4ccc(O)cc4)oc23)C(O)C(O)C1O"
CHLOROGENIC = "O=C(C=Cc1ccc(O)c(O)c1)OC1CC(O)(C(=O)O)CC(O)C1O"
CAFFEINE = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
NICOTINE = "CN1CCCC1c1cccnc1"
PHE = "NC(Cc1ccccc1)C(=O)O"
CHOLINE = "C[N+](C)(C)CCO"


def one(smiles, names=None):
    frame = pd.DataFrame({"cand_key": ["k"], "smiles": [smiles]})
    return cs.compute(frame, names=names or cs.ALL_NAMES).iloc[0]


def test_every_vocab_id_has_a_column_and_a_definition():
    assert set(SUBSTRUCTURE_DEFS) == set(vocab.SUBSTRUCTURES)
    for sid in vocab.SUBSTRUCTURES:
        assert f"cs_n_{sid}" in cs.ALL_NAMES
        assert f"cs_n_{sid}" in cs.FEATURE_NAMES, "interface columns are never dropped"


@pytest.mark.parametrize("sid", sorted(SUBSTRUCTURE_DEFS))
def test_positive_and_negative_molecule(sid):
    d = SUBSTRUCTURE_DEFS[sid]
    assert one(d["pos"][0])[f"cs_n_{sid}"] == d["pos"][1], f"{sid} positive {d['pos'][0]}"
    assert one(d["neg"][0])[f"cs_n_{sid}"] == 0, f"{sid} negative {d['neg'][0]}"


def test_quercetin_3_o_glucoside_known_answers():
    r = one(Q3G)
    # the 3-OH carries the sugar, so four phenolic hydroxyls remain (5, 7, 3', 4') and the sugar adds four aliphatic ones
    assert r.cs_n_hexoside_o == 1 and r.cs_n_oh_phenol == 4 and r.cs_n_oh_aliphatic == 4
    assert r.cs_n_hexoside_c == 0 and r.cs_n_deoxyhexoside == 0 and r.cs_n_pentoside == 0
    assert r.cs_n_sugar_any == 1 and r.cs_n_catechol == 1 and r.cs_n_flav_a57 == 1
    assert r.cs_n_ketone == 1 and r.cs_n_lactone == 0 and r.cs_n_ester == 0
    assert (r.cs_f_n_c, r.cs_f_n_h, r.cs_f_n_o, r.cs_f_n_n) == (21, 20, 12, 0)
    assert r.cs_f_rdbe == 12
    assert r.cs_f_h_per_c == pytest.approx(20 / 21, abs=1e-6)
    assert r.cs_f_rel_mass_defect == pytest.approx(1e6 * 0.095476 / 464.095476, abs=0.5)
    assert r.cs_f_iso_m1 == pytest.approx(21 * 0.010816 + 20 * 0.000115 + 12 * 0.000381, abs=1e-6)
    assert r.cs_f_golden_viol == 0
    assert (r.cs_sk_n_rings, r.cs_sk_n_arom_rings, r.cs_sk_n_ring_systems) == (4, 3, 3)
    assert r.cs_sk_largest_ring_system == 10 and r.cs_sk_max_ring_size == 6
    assert r.cs_sk_n_stereo == 5
    assert r.cs_ion_n_hbd == 8 and r.cs_ion_acid_class == 2 and r.cs_ion_pa_class == 2
    assert r.cs_lab_n_glycosidic == 1 and r.cs_lab_n_hetero_cut == 2
    assert r.cs_lab_rigid_frac == pytest.approx(13 / 33, abs=1e-6)
    # heavier side of the best cut is the aglycone; lighter side is O-glucosyl C6H11O6 = 179.0556
    assert r.cs_lab_cut_balance == pytest.approx(179.0556 / 464.0955, abs=1e-4)


def test_sugar_types_and_linkage():
    r = one(RUTIN)
    assert r.cs_n_hexoside_o == 1 and r.cs_n_deoxyhexoside == 1 and r.cs_n_sugar_any == 2
    assert r.cs_lab_n_glycosidic == 2
    v = one(VITEXIN)
    assert v.cs_n_hexoside_c == 1 and v.cs_n_hexoside_o == 0 and v.cs_n_sugar_any == 1
    assert v.cs_lab_n_glycosidic == 0
    free_glucose = one("OCC1OC(O)C(O)C(O)C1O")
    assert free_glucose.cs_n_hexoside_o == 0 and free_glucose.cs_n_sugar_any == 1
    sucrose = one("OCC1OC(OC2(CO)OC(CO)C(O)C2O)C(O)C(O)C1O")
    assert sucrose.cs_n_hexoside_o == 2 and sucrose.cs_n_sugar_any == 2
    # an ether on a plain tetrahydropyran is not a glycoside
    assert one("COC1CCOCC1").cs_n_sugar_any == 0 and one("COC1CCOCC1").cs_lab_n_glycosidic == 0


def test_acyl_groups_do_not_cross_match():
    r = one(CHLOROGENIC)
    assert r.cs_n_caffeoyl_ester == 1 and r.cs_n_coumaroyl_ester == 0 and r.cs_n_feruloyl_ester == 0
    assert r.cs_n_quinic_acid == 1 and r.cs_n_cooh == 1 and r.cs_n_ester == 1 and r.cs_n_catechol == 1
    amide = one("O=C(C=Cc1ccc(O)c(O)c1)NCCc1ccc(O)cc1")       # caffeoyl AMIDE
    assert amide.cs_n_caffeoyl_ester == 0 and amide.cs_n_amide == 1


def test_ester_lactone_and_ether_partitions():
    assert one("CC(=O)OCC").cs_n_ester == 1 and one("CC(=O)OCC").cs_n_lactone == 0
    assert one("O=C1CCCO1").cs_n_ester == 0 and one("O=C1CCCO1").cs_n_lactone == 1
    r = one("COC(=O)c1ccc(OC)cc1COC")                        # methyl ester, aryl OMe, alkyl OMe
    assert (r.cs_n_methyl_ester, r.cs_n_methoxy_aryl, r.cs_n_methoxy_alkyl) == (1, 1, 1)
    assert one("COC").cs_n_methoxy_alkyl == 2                # both methyls of dimethyl ether


def test_nitrogen_classes():
    r = one(NICOTINE)
    assert r.cs_n_amine_tertiary == 1 and r.cs_n_n_methyl == 1 and r.cs_n_n_arom == 1
    assert r.cs_ion_n_basic_n == 1 and r.cs_ion_pa_class == 5
    c = one(CAFFEINE)
    assert c.cs_n_n_methyl == 3 and c.cs_n_amine_tertiary == 0 and c.cs_ion_n_basic_n == 0
    assert c.cs_ion_pa_class == 4
    assert one("NC(=N)NCCCC(N)C(=O)O").cs_ion_pa_class == 6
    assert one("CCCCCC").cs_ion_pa_class == 0 and one("CCOCC").cs_ion_pa_class == 1
    p = one(PHE)
    assert p.cs_n_amine_primary == 1 and p.cs_ion_zwitterion == 1 and p.cs_ion_acid_class == 3
    assert one("[NH3+]C(Cc1ccccc1)C(=O)[O-]").cs_ion_zwitterion == 1     # drawn charged: same flag
    ch = one(CHOLINE)
    assert ch.cs_ion_n_perm_pos == 1 and ch.cs_n_n_quaternary == 1 and ch.cs_n_n_trimethyl == 1
    assert one("O=[N+]([O-])c1ccccc1").cs_ion_n_perm_pos == 0            # nitro is not a fixed cation


def test_keto_enol_forms_count_the_same():
    keto, enol = one("CC(=O)CC(C)=O"), one("CC(O)=CC(C)=O")
    assert keto.cs_n_ketone == enol.cs_n_ketone == 2


def test_stereo_is_ignored():
    a, b = one(Q3G), one(Q3G_STEREO)
    assert np.allclose(a.to_numpy(), b.to_numpy(), equal_nan=True)


def test_unparseable_and_empty_give_nan_rows():
    frame = pd.DataFrame({"cand_key": ["a", "b", "c", "d"], "smiles": ["not a smiles", "", None, Q3G]})
    out = cs.compute(frame)
    assert list(out.columns) == cs.FEATURE_NAMES and out.dtypes.eq("float32").all()
    assert out.iloc[:3].isna().all().all()
    assert out.iloc[3][[n for n in cs.FEATURE_NAMES if n not in cs.PRIOR_NAMES]].notna().all()
    assert out.iloc[3][cs.PRIOR_NAMES].isna().all()          # no prior tables passed
    assert not np.isinf(out.to_numpy(dtype="float64")).any()


def test_golden_rules_flag_implausible_formulas():
    assert cs.golden_violations({"C": 10, "H": 60, "O": 1}) >= 1         # H/C = 6
    assert cs.golden_violations({"C": 2, "H": 6, "O": 5}) >= 1           # O/C = 2.5
    assert cs.golden_violations({"C": 6, "H": 12, "O": 6}) == 0


def test_prior_tables_leave_one_structure_out():
    from features.f3_cs.priors import PriorTables
    train = pd.DataFrame({"normalized_smiles": ["c1ccccc1O", "c1ccccc1N", "c1ccccc1CC", "OC1CCCCC1", "CCO"]})
    tables = PriorTables.build(train)
    frame = pd.DataFrame({"cand_key": ["phenol", "toluene", "ethanol", "bad"],
                          "smiles": ["Oc1ccccc1", "Cc1ccccc1", "OCC", "xx"]})
    out = cs.compute(frame, priors=tables, names=cs.PRIOR_NAMES)
    # phenol is in the table: its own entry is removed, two other benzene scaffolds remain
    assert out.loc["phenol", "cs_prior_scaffold_logn"] == pytest.approx(np.log1p(2), abs=1e-6)
    # toluene is not in the table: all three benzene scaffolds count
    assert out.loc["toluene", "cs_prior_scaffold_logn"] == pytest.approx(np.log1p(3), abs=1e-6)
    assert out.loc["toluene", "cs_prior_ringsys_logn"] == pytest.approx(np.log1p(3), abs=1e-6)
    assert out.loc["phenol", "cs_prior_formula_logn"] == 0.0             # no OTHER C6H6O in the table
    assert out.loc["phenol", "cs_prior_max_tanimoto"] < 1.0              # the self-match is excluded
    assert np.isnan(out.loc["ethanol", "cs_prior_scaffold_logn"])        # acyclic
    assert out.loc["ethanol", "cs_prior_max_tanimoto"] < 1.0
    assert out.loc["bad"].isna().all()
