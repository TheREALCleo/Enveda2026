"""Ground-truth groups on the sample's label SMILES. VALIDATION ONLY.

Nothing in compute.py imports this module. It needs RDKit and the sample
labels, and exists so that every detector can be checked against the group
it claims to indicate (P(group | detector fires) against the base rate).
The SMARTS here are deliberately local: F3 owns the shared substructure
definitions; these are only a yardstick for F2's own precision numbers.

    python -m features.f2_qc.truth_groups     # writes data/fe_sample/cache_f2/truth_groups.parquet
"""
from __future__ import annotations

import pandas as pd

from features.common import chem, sample
from features.common.paths import SAMPLE_DIR

CACHE = SAMPLE_DIR / "cache_f2"
_SUG = "[CX4;R1]([OX2])[CX4;R1]([OX2])[CX4;R1]1[OX2]"   # C4, C3, C2; ring closure on the anomeric C
_GLY_O = "[OX2;!$([OH])]([#6])"                          # exocyclic glycosidic oxygen

GROUPS = {
    "oh_aliph": "[OX2H][CX4]", "oh_phenol": "[OX2H]c", "cooh": "[CX3](=O)[OX2H1,OX1-]",
    "ester": "[#6][CX3](=O)[OX2][#6]", "lactone": "[#6;R][CX3;R](=O)[OX2;R][#6;R]",
    "carbonyl": "[CX3]=O", "ketone": "[#6][CX3](=O)[#6]",
    "methoxy_aryl": "[CH3][OX2]c", "methoxy_any": "[CH3][OX2][#6]", "methoxy_alkyl": "[CH3][OX2][CX4]",
    "methyl_ester": "[CH3][OX2][CX3]=O", "ethyl_on": "[CH3][CH2][O,N]",
    "ethyl_ester": "[CH3][CH2][OX2][CX3]=O", "methylenedioxy": "c1cc2OCOc2cc1", "ch2oh": "[CH2][OX2H]",
    "acetyl_o": "[CH3][CX3](=O)[OX2][#6]", "acetyl_n": "[CH3][CX3](=O)[NX3]",
    "acetyl_any": "[CH3][CX3](=O)[OX2,NX3]",
    "amine_primary": "[NX3;H2;!$(NC=[O,S,N]);!$(N[a])][CX4]", "amide_nh2": "[NX3H2][CX3]=[O,S]",
    "nh2_any": "[NX3H2]", "n_methyl": "[CH3][NX3,NX4+]", "n_dimethyl": "[CH3][NX3,NX4+][CH3]",
    "n_trimethyl": "[CH3][NX4+]([CH3])[CH3]", "n_arom": "[n]", "nitrile": "C#N",
    "aniline": "[NX3;H2,H1]c", "nitro": "[N+](=O)[O-]", "n_oxide": "[#7+][O-]",
    "amide": "[NX3][CX3]=O", "guanidine": "NC(=N)N", "urea_carbamate": "[NX3]C(=O)[NX3,OX2]",
    "sulfate": "[#6][OX2]S(=O)(=O)[OX2H,OX1-]", "sulfonyl": "[#6,#7]S(=O)(=O)[#6,#7]",
    "sulfonamide": "[#6]S(=O)(=O)[NX3]", "sulfonic": "[#6]S(=O)(=O)[OX2H,OX1-]",
    "so2_any": "S(=O)(=O)", "thioether": "[#6][SX2][#6]", "thiol": "[SX2H]",
    "s_methyl": "[CH3][SX2]", "s_arom": "[s]",
    "phosphate": "P(=O)([OX2,OX1-])([OX2,OX1-])", "phosphocholine": "C[N+](C)(C)CCOP",
    "prenyl": "[CH3]C([CH3])=[CH][CH2]", "tert_butyl": "[CX4]([CH3])([CH3])[CH3]",
    "isopropyl": "[CH3][CX4H]([CH3])", "gem_dimethyl": "[CH3][CX4]([CH3])",
    "hexoside_o": _GLY_O + "[CX4;R1]1[OX2;R1][CX4;R1]([CX4H2][OX2])" + _SUG,
    "hexosyl_ester": "[OX2]([CX3]=O)[CX4;R1]1[OX2;R1][CX4;R1]([CX4H2][OX2])" + _SUG,
    "hexoside_c": "[#6;!$([#6]=O)][CX4H;R1;!$(C([OX2])[OX2])]1[OX2;R1][CX4;R1]([CX4H2][OX2])" + _SUG,
    "deoxyhexoside": _GLY_O + "[CX4;R1]1[OX2;R1][CX4;R1]([CH3])" + _SUG,
    "pentoside_p": _GLY_O + "[CX4;R1]1[OX2;R1][CX4H2;R1]" + _SUG,
    "pentoside_f": _GLY_O + "[CX4;R1]1[OX2;R1][CX4;R1]([CX4H2][OX2])[CX4;R1]([OX2])[CX4;R1]1[OX2]",
    "glucuronide": _GLY_O + "[CX4;R1]1[OX2;R1][CX4;R1]([CX3](=O)[OX2,OX1-])" + _SUG,
    "hexnac": "[CX4;R1]1([OX2])[OX2;R1][CX4;R1]([CX4H2][OX2])[CX4;R1]([OX2])[CX4;R1]([OX2])"
              "[CX4;R1]1[NX3][CX3](=O)[CH3]",
    "malonyl": "[OX2][CX3](=O)[CH2][CX3](=O)[OX2H,OX1-]",
    "caffeoyl": "[OX2,NX3][CX3](=O)[CH]=[CH]c1ccc([OH])c([OH])c1",
    "coumaroyl": "[OX2,NX3][CX3](=O)[CH]=[CH]c1ccc([OH])cc1",
    "feruloyl": "[OX2,NX3][CX3](=O)[CH]=[CH]c1ccc([OH])c(O[CH3])c1",
    "sinapoyl": "[OX2,NX3][CX3](=O)[CH]=[CH]c1cc(O[CH3])c([OH])c(O[CH3])c1",
    "cinnamoyl_any": "[OX2,NX3][CX3](=O)[CH]=[CH]c1ccccc1",
    "caffeic_any": "[CX3](=O)([OX2,OX1-])[CH]=[CH]c1ccc([OH])c([OH])c1",
    "coumaric_any": "[CX3](=O)([OX2,OX1-])[CH]=[CH]c1ccc([OH])cc1",
    "ferulic_any": "[CX3](=O)([OX2,OX1-])[CH]=[CH]c1ccc([OH])c(O[CH3])c1",
    "galloyl": "[OX2][CX3](=O)c1cc([OH])c([OH])c([OH])c1",
    "gallic_any": "[CX3](=O)([OX2,OX1-])c1cc([OH])c([OH])c([OH])c1",
    "benzoyl": "[OX2,NX3][CX3](=O)c1ccccc1", "benzoyl_c": "[CX3](=O)c1[cH][cH][cH][cH][cH]1",
    "benzoyl_unsub": "[OX2,NX3,#6][CX3](=O)c1[cH][cH][cH][cH][cH]1",
    "c5_unsat_acyl": "[CH3][#6]=,:[#6]([CH3,#1])[CX3](=O)[OX2][#6]",
    "benzyl": "[CX4H2]c1ccccc1", "benzyl_unsub": "[CX4H2,CX4H1]c1[cH][cH][cH][cH][cH]1",
    "phenyl_unsub": "c1[cH][cH][cH][cH][cH]1", "hydroxybenzyl": "[CX4H2]c1ccc([OX2H])cc1",
    "methoxybenzyl": "[CX4H2]c1ccc(O[CH3])cc1", "hydroxybenzoyl": "[CX3](=O)c1ccc([OH])cc1",
    "quinic": "[OX2]C1CC([OX2])(CC([OX2])C1[OX2])C(=O)[OX2,OX1-]",
    "flavonoid": "[#6]1(-,:c2ccccc2)[#6][#6](=O)c2ccccc2[#8]1",
    "isoflavonoid": "c1ccccc1[#6]1[#6][#8]c2ccccc2[#6]1=O",
    "chromone_57": "[OX2]c1cc([OX2])cc2[#8][#6][#6][#6](=O)c12",
    "indole": "c1ccc2c(c1)cc[nX3]2", "indole_3c": "[CX4]c1c[nX3]c2ccccc12",
    "tryptamine_like": "[NX3,NX4+][CX4][CX4]c1c[nX3]c2ccccc12",
    "phe_like": "[NX3][CX4H]([CH2]c1[cH][cH][cH][cH][cH]1)",
    "tyr_like": "[NX3][CX4H]([CH2]c1ccc([OX2])cc1)",
    "phenethylamine": "[NX3,NX4+][CX4][CX4]c1ccccc1",
    "pro_like": "[NX3]1[CH2][CH2][CH2][CX4H]1[CX3]=O", "pyrrolidine": "[NX3,NX4+]1[CX4][CX4][CX4][CX4]1",
    "n_me_pyrrolidine": "[CH3][NX3,NX4+]1[CX4][CX4][CX4][CX4]1",
    "leu_ile_like": "[NX3][CX4H]([CX3]=O)[CX4]([#6])[#6;!$([#6]=O)]",
    "val_like": "[NX3][CX4H]([CX3]=O)[CH]([CH3])[CH3]",
    "aa_backbone": "[NX3][CX4][CX3](=O)[OX2,NX3,OX1-]",
    "peptide_bond2": "[NX3][CX4][CX3](=O)[NX3][CX4][CX3](=O)",
    "tropane": "C1CC2CCC(C1)N2", "isoquinoline_thq": "c1ccc2c(c1)CCN[CX4]2",
    "piperidine": "[NX3,NX4+]1[CX4][CX4][CX4][CX4][CX4]1", "pyridine": "n1ccccc1",
    "purine": "c1ncc2nc[nX3]c2n1", "adenine": "Nc1ncnc2[nX3]cnc12",
    "steroid": "C1CCC2C(C1)CCC1C2CCC2CCCC12",
    "alkyl6": "[CH2][CH2][CH2][CH2][CH2][CH2]", "alkyl8": "[CH2][CH2][CH2][CH2][CH2][CH2][CH2][CH2]",
    "choline": "C[N+](C)(C)CC[OX2]", "quat_n": "[NX4+]",
    "arom_ring": "c1ccccc1", "catechol": "c([OH])c[OH]", "coumarin": "O=c1ccc2ccccc2o1",
    "acyl_c5_ester": "[#6][#6]([#6])[#6][CX3](=O)[OX2]", "tigloyl_like": "[CH3][CH]=C([CH3])[CX3](=O)[OX2]",
    "carbamate": "[NX3]C(=O)[OX2]", "tetrazole": "c1nnn[nX3]1", "n_n": "[#7]~[#7]",
    "cf3": "C(F)(F)F", "aryl_f": "cF", "aryl_cl": "cCl", "alkyl_cl": "[CX4]Cl", "aryl_br": "cBr",
}
ELEMENTS = ("C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I")


def build() -> pd.DataFrame:
    """One row per sample molecule: group match counts, element counts, mass, source."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    patt = {k: Chem.MolFromSmarts(v) for k, v in GROUPS.items()}
    bad = [k for k, v in patt.items() if v is None]
    if bad:
        raise ValueError(f"bad SMARTS: {bad}")
    rows = []
    for r in sample.load_labels().itertuples():
        mol = Chem.MolFromSmiles(r.normalized_smiles)
        comp = chem.parse_formula(r.molecular_formula)
        d = {"molecule_id": r.molecule_id}
        for k, p in patt.items():
            d[k] = len(mol.GetSubstructMatches(p))
        for el in ELEMENTS:
            d["el_" + el] = comp.get(el, 0)
        d["mono_mass"], d["source"], d["rdbe"] = r.mono_mass, r.source_lib, chem.rdbe(comp)
        rows.append(d)
    return pd.DataFrame(rows).set_index("molecule_id")


def load() -> pd.DataFrame:
    path = CACHE / "truth_groups.parquet"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        build().to_parquet(path)
    return pd.read_parquet(path)


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    t = build()
    t.to_parquet(CACHE / "truth_groups.parquet")
    g = t.drop(columns=["mono_mass", "source", "rdbe"]) > 0
    counts = pd.DataFrame({"np": g[t.source == "enveda-np-examples"].sum(),
                           "e180": g[t.source == "enveda-180"].sum()})
    pd.set_option("display.max_rows", 300)
    print(counts.to_string())
