"""Substructure definitions behind the `cs_n_<id>` interface columns.

Pure data: importable without RDKit, so specs.py can build its rows from it.

Every pattern is matched on the stereo-stripped molecule with RDKit's default
aromaticity. A count is the number of DISTINCT anchor atoms (the atoms mapped
`:1`, and `:2` when the unit is a pair) over all patterns of an id, so
symmetric matches and overlapping alternative patterns never double count.

Each entry: definition (plain words), patterns, a positive example
(SMILES, expected count) and a negative example (SMILES, expected count 0,
chosen to be the nearest thing that must NOT match).

`sugar_any` is not a SMARTS; it is the ring walk in compute.count_sugar_rings.
"""
from __future__ import annotations

# carboxyl-type carbon: bonded to at least one carbon, or a formyl CH
_ACYL = "[CX3;$(C[#6]),$([CH1])"
# amine nitrogen: not amide / thioamide / amidine, not on S, P, N or O
_AMINE = "!$(N[#6]=[O,S,N]);!$(N[S,P,#7,#8])"
# pyranose ring written from the anomeric carbon: C1, ring O, C5(R), C4, C3, C2
_PYR = "[CH1:1]1[OX2][CH1]({c5})[CH1]([OX2])[CH1]([OX2])[CH1]1{c2}"


def _pyr(c5: str, c2: str = "[OX2]") -> str:
    return _PYR.format(c5=c5, c2=c2)


SUBSTRUCTURE_DEFS: dict[str, dict] = {
    # --- oxygen functions -------------------------------------------------
    "oh_aliphatic": dict(
        defn="hydroxyl O-H on an sp3 carbon (alcohols, sugar and hemiacetal OH); not acids, phenols or enols",
        smarts=["[OX2H1:1][CX4]"],
        pos=("OCC(O)CO", 3), neg=("Oc1ccccc1", 0)),
    "oh_phenol": dict(
        defn="O-H or O- on an aromatic carbon that has no aromatic N, O or S neighbour (2-hydroxypyridine-type "
             "lactim forms are left out because they tautomerise to lactams)",
        smarts=["[OX2H1,OX1-:1][c;!$(c:[n,o,s])]"],
        pos=("Oc1ccc(O)cc1", 2), neg=("OCc1ccccc1", 0)),
    "cooh": dict(
        defn="carboxylic acid or carboxylate on a carbon (or formic CH); carbamic and carbonic acids excluded",
        smarts=[_ACYL + ":1](=[OX1])[OX2H1,OX1-]"],
        pos=("OC(=O)CCC(=O)O", 2), neg=("COC(C)=O", 0)),
    "ester": dict(
        defn="acyclic carboxylic ester: acyl C(=O)-O-C whose C-O bond is not in a ring (lactones are counted "
             "separately; carbonates and carbamates excluded)",
        smarts=[_ACYL + ":1](=[OX1])!@[OX2;H0][#6]"],
        pos=("CC(=O)OCC", 1), neg=("O=C1CCCO1", 0)),
    "lactone": dict(
        defn="cyclic ester: ring carbonyl carbon with a carbon neighbour, bonded in-ring to a two-connected "
             "ring oxygen; includes aromatic pyranones such as coumarin",
        smarts=["[#6;R;$([#6]~[#6]):1](=[OX1])@[#8X2;R]"],
        pos=("O=c1ccc2ccccc2o1", 1), neg=("CC(=O)OCC", 0)),
    "methyl_ester": dict(
        defn="methyl ester O-CH3 of a carboxylic acid",
        smarts=["[CH3:1][OX2]" + _ACYL + "]=[OX1]"],
        pos=("COC(=O)c1ccccc1", 1), neg=("COc1ccccc1", 0)),
    "methoxy_aryl": dict(
        defn="methyl ether on an aromatic carbon",
        smarts=["[CH3:1][OX2]c"],
        pos=("COc1ccc(OC)cc1", 2), neg=("COC(=O)c1ccccc1", 0)),
    "methoxy_alkyl": dict(
        defn="methyl ether on a non-aromatic carbon that is not a C=O, C=S or C=N carbon (alkyl ethers, "
             "methyl acetals and glycosides, enol ethers)",
        smarts=["[CH3:1][OX2][#6;!a;!$([CX3]=[OX1,SX1,NX2])]"],
        pos=("COC1CCCCC1", 1), neg=("COc1ccccc1", 0)),
    "acetyl_ester": dict(
        defn="O-acetyl: CH3-C(=O)-O-C",
        smarts=["[CH3][CX3:1](=[OX1])[OX2;H0][#6]"],
        pos=("CC(=O)Oc1ccccc1C(=O)O", 1), neg=("CC(=O)Nc1ccccc1", 0)),
    "n_acetyl": dict(
        defn="N-acetyl: CH3-C(=O)-N",
        smarts=["[CH3][CX3:1](=[OX1])[#7]"],
        pos=("CC(=O)Nc1ccc(O)cc1", 1), neg=("CC(=O)Oc1ccccc1", 0)),
    "ketone": dict(
        defn="ketone carbonyl flanked by two carbons, including ring carbonyls of aromatic systems "
             "(chromone, 4-pyridone, quinone), plus the enol form C(OH)(C)=C so that keto-enol tautomers agree",
        smarts=["[#6][#6X3:1](=[OX1])[#6]", "[OX2H1][CX3:1]([#6])=[CX3]"],
        pos=("O=c1cc(-c2ccccc2)oc2ccccc12", 1), neg=("CC(=O)OC", 0)),
    "aldehyde": dict(
        defn="aldehyde CH=O on a carbon, plus its enol form HC(OH)=C",
        smarts=["[CX3H1:1](=[OX1])[#6]", "[OX2H1][CX3H1:1]=[CX3]"],
        pos=("O=Cc1ccc(O)cc1", 1), neg=("CC(C)=O", 0)),
    # --- nitrogen functions -----------------------------------------------
    "amide": dict(
        defn="carboxamide C(=O)-N on a carbon-bound (or formyl) carbonyl, lactams and N-acyl aromatic N "
             "included; ureas and carbamates excluded; an imide counts once per carbonyl",
        smarts=[_ACYL + ":1](=[OX1])[#7X3]"],
        pos=("CC(=O)NCC(=O)N", 2), neg=("NC(=O)N", 0)),
    "amine_primary": dict(
        defn="NH2 (or NH3+) on carbon, alkyl or aryl; not amide, amidine, sulfonamide, hydrazine or hydroxylamine",
        smarts=["[NX3;H2;" + _AMINE + ":1][#6]", "[NX4+;H3:1][#6]"],
        pos=("NCCc1ccc(O)cc1", 1), neg=("NC(=O)c1ccccc1", 0)),
    "amine_secondary": dict(
        defn="non-aromatic NH (or NH2+) bonded to two carbons; same exclusions as amine_primary",
        smarts=["[NX3;H1;" + _AMINE + ":1]([#6])[#6]", "[NX4+;H2:1]([#6])[#6]"],
        pos=("CNCCc1ccccc1", 1), neg=("CC(=O)NC", 0)),
    "amine_tertiary": dict(
        defn="non-aromatic N (or NH+) bonded to three carbons; same exclusions as amine_primary",
        smarts=["[NX3;H0;" + _AMINE + ":1]([#6])([#6])[#6]", "[NX4+;H1:1]([#6])([#6])[#6]"],
        pos=("CN1CCCC1c1cccnc1", 1), neg=("CN(C)C(C)=O", 0)),
    "n_methyl": dict(
        defn="methyl on any nitrogen (amine, amide, aromatic N, ammonium)",
        smarts=["[CH3:1][#7]"],
        pos=("Cn1cnc2c1c(=O)n(C)c(=O)n2C", 3), neg=("COc1ccccc1N", 0)),
    "n_quaternary": dict(
        defn="tetra-substituted sp3 ammonium N+ with four carbon neighbours",
        smarts=["[NX4+;H0:1]([#6])([#6])([#6])[#6]"],
        pos=("C[N+](C)(C)CCO", 1), neg=("C[NH+](C)C", 0)),
    "nitrile": dict(
        defn="C#N", smarts=["[CX2:1]#[NX1]"],
        pos=("N#Cc1ccccc1", 1), neg=("[C-]#[N+]c1ccccc1", 0)),
    "nitro": dict(
        defn="nitro group in either drawing, N(=O)=O or [N+](=O)[O-]",
        smarts=["[NX3:1](=[OX1])=[OX1]", "[NX3+:1](=[OX1])[OX1-]"],
        pos=("O=[N+]([O-])c1ccccc1", 1), neg=("O=Nc1ccccc1", 0)),
    # --- sulfur, phosphorus, halogens -------------------------------------
    "sulfate": dict(
        defn="sulfate monoester C-O-SO3H / C-O-SO3- (and N-O-SO3 as in glucosinolates)",
        smarts=["[#6,#7][OX2][SX4:1](=[OX1])(=[OX1])[OX2H1,OX1-]"],
        pos=("O=S(=O)(O)Oc1ccccc1", 1), neg=("O=S(=O)(O)c1ccccc1", 0)),
    "sulfonyl": dict(
        defn="S(=O)(=O) with a C-S bond: sulfone, sulfonamide, sulfonic acid or ester (sulfates excluded)",
        smarts=["[#6][SX4:1](=[OX1])(=[OX1])[#6,#7,#8]"],
        pos=("NS(=O)(=O)c1ccccc1", 1), neg=("O=S(=O)(O)Oc1ccccc1", 0)),
    "thioether": dict(
        defn="non-aromatic two-connected S between two carbons (sulfides, thioesters); thiophene S excluded",
        smarts=["[#6][SX2:1][#6]"],
        pos=("CSCCC(N)C(=O)O", 1), neg=("c1ccsc1", 0)),
    "thiol": dict(
        defn="S-H or S- on carbon", smarts=["[#6][SX2H1,SX1-:1]"],
        pos=("NC(CS)C(=O)O", 1), neg=("CSC", 0)),
    "phosphate": dict(
        defn="phosphate ester P(=O)(O)(O)-O-C, mono-, di- or tri-ester; phosphonates (C-P) excluded",
        smarts=["[PX4:1](=[OX1])([OX2,OX1-])([OX2,OX1-])[OX2][#6]"],
        pos=("OCC(O)COP(=O)(O)O", 1), neg=("CP(=O)(O)O", 0)),
    "chloro": dict(defn="chlorine on carbon", smarts=["[Cl:1][#6]"],
                   pos=("Clc1ccc(Cl)cc1", 2), neg=("[Cl-].C[NH3+]", 0)),
    "bromo": dict(defn="bromine on carbon", smarts=["[Br:1][#6]"],
                  pos=("Brc1ccccc1", 1), neg=("Clc1ccccc1", 0)),
    "fluoro": dict(defn="fluorine on carbon", smarts=["[F:1][#6]"],
                   pos=("FC(F)(F)c1ccccc1", 3), neg=("Clc1ccccc1", 0)),
    "iodo": dict(defn="iodine on carbon", smarts=["[I:1][#6]"],
                 pos=("Ic1ccccc1", 1), neg=("Brc1ccccc1", 0)),
    # --- sugars (stereo-free, so glucose = galactose = mannose) ------------
    "hexoside_o": dict(
        defn="O-glycosidic hexose unit: aldohexopyranose ring (C2, C3, C4 each bear an exocyclic O, C5 bears "
             "CH2-O) whose anomeric carbon is bonded to an exocyclic O that is bonded to carbon; or a "
             "2-ketohexofuranose (fructofuranosyl) linked the same way. Ring O substituents may be H, acyl or sugar",
        smarts=["[#6][OX2;H0]" + _pyr("[CH2][OX2]"),
                "[#6][OX2;H0][CX4H0:1]1([CH2][OX2])[OX2][CH1]([CH2][OX2])[CH1]([OX2])[CH1]1[OX2]"],
        pos=("OCC1OC(Oc2c(-c3ccc(O)c(O)c3)oc3cc(O)cc(O)c3c2=O)C(O)C(O)C1O", 1),
        neg=("OCC1OC(O)C(O)C(O)C1O", 0)),
    "hexoside_c": dict(
        defn="C-glycosidic hexose: the same aldohexopyranose ring with the anomeric carbon bonded to an aromatic carbon",
        smarts=["c" + _pyr("[CH2][OX2]")],
        pos=("OCC1OC(c2c(O)cc(O)c3c(=O)cc(-c4ccc(O)cc4)oc23)C(O)C(O)C1O", 1),
        neg=("OCC1OC(Oc2ccccc2)C(O)C(O)C1O", 0)),
    "deoxyhexoside": dict(
        defn="O-glycosidic 6-deoxyhexopyranose (rhamnose, fucose): as hexoside_o but C5 bears CH3",
        smarts=["[#6][OX2;H0]" + _pyr("[CH3]")],
        pos=("CC1OC(Oc2ccccc2)C(O)C(O)C1O", 1), neg=("OCC1OC(Oc2ccccc2)C(O)C(O)C1O", 0)),
    "pentoside": dict(
        defn="O-glycosidic pentose: pentopyranose (ring C5 is CH2), pentofuranose (C4 bears CH2-O) or apiose "
             "(branched furanose), anomeric carbon bonded to O-C",
        smarts=["[#6][OX2;H0][CH1:1]1[OX2][CH2][CH1]([OX2])[CH1]([OX2])[CH1]1[OX2]",
                "[#6][OX2;H0][CH1:1]1[OX2][CH1]([CH2][OX2])[CH1]([OX2])[CH1]1[OX2]",
                "[#6][OX2;H0][CH1:1]1[OX2][CH2][CX4H0]([OX2])([CH2][OX2])[CH1]1[OX2]"],
        pos=("OC1COC(Oc2ccccc2)C(O)C1O", 1), neg=("OCC1OC(Oc2ccccc2)C(O)C(O)C1O", 0)),
    "glucuronide": dict(
        defn="O-glycosidic hexuronic acid: as hexoside_o but C5 bears a carboxyl (acid, carboxylate or ester)",
        smarts=["[#6][OX2;H0]" + _pyr("[CX3](=[OX1])[OX2,OX1-]")],
        pos=("O=C(O)C1OC(Oc2ccccc2)C(O)C(O)C1O", 1), neg=("OCC1OC(Oc2ccccc2)C(O)C(O)C1O", 0)),
    "hexnac": dict(
        defn="N-acetylhexosamine unit: aldohexopyranose ring whose C2 bears NH-C(=O)-CH3, anomeric carbon on O or N",
        smarts=["[OX2,#7]" + _pyr("[CH2][OX2]", "[NX3H1][CX3](=[OX1])[CH3]")],
        pos=("CC(=O)NC1C(O)OC(CO)C(O)C1O", 1), neg=("OCC1OC(Oc2ccccc2)C(O)C(O)C1O", 0)),
    # --- acyl building blocks ---------------------------------------------
    "malonyl_ester": dict(
        defn="malonyl half-ester C-O-C(=O)-CH2-COOH",
        smarts=["[#6][OX2][CX3](=[OX1])[CH2:1][CX3](=[OX1])[OX2H1,OX1-]"],
        pos=("O=C(O)CC(=O)OCC1CCCCC1", 1), neg=("O=C(O)CCC(=O)OCC1CCCCC1", 0)),
    "caffeoyl_ester": dict(
        defn="ester of 3,4-dihydroxycinnamic acid, ring otherwise unsubstituted, both hydroxyls free",
        smarts=["[#6][OX2;H0][CX3:1](=[OX1])[CH1]=[CH1]c1[cH][cH]c([OX2H1])c([OX2H1])[cH]1"],
        pos=("O=C(C=Cc1ccc(O)c(O)c1)OC1CC(O)(C(=O)O)CC(O)C1O", 1),
        neg=("COc1cc(C=CC(=O)OC2CCCCC2)ccc1O", 0)),
    "coumaroyl_ester": dict(
        defn="ester of 4-hydroxycinnamic acid, ring otherwise unsubstituted",
        smarts=["[#6][OX2;H0][CX3:1](=[OX1])[CH1]=[CH1]c1[cH][cH]c([OX2H1])[cH][cH]1"],
        pos=("O=C(C=Cc1ccc(O)cc1)OC1CCCCC1", 1), neg=("O=C(C=Cc1ccc(O)c(O)c1)OC1CCCCC1", 0)),
    "feruloyl_ester": dict(
        defn="ester of 4-hydroxy-3-methoxycinnamic acid or its 3-hydroxy-4-methoxy isomer (same loss mass)",
        smarts=["[#6][OX2;H0][CX3:1](=[OX1])[CH1]=[CH1]c1[cH][cH]c([OX2H1])c([OX2][CH3])[cH]1",
                "[#6][OX2;H0][CX3:1](=[OX1])[CH1]=[CH1]c1[cH][cH]c([OX2][CH3])c([OX2H1])[cH]1"],
        pos=("COc1cc(C=CC(=O)OC2CCCCC2)ccc1O", 1), neg=("O=C(C=Cc1ccc(O)c(O)c1)OC1CCCCC1", 0)),
    "galloyl_ester": dict(
        defn="ester of 3,4,5-trihydroxybenzoic acid, all three hydroxyls free",
        smarts=["[#6][OX2;H0][CX3:1](=[OX1])c1[cH]c([OX2H1])c([OX2H1])c([OX2H1])[cH]1"],
        pos=("O=C(OC1CCCCC1)c1cc(O)c(O)c(O)c1", 1), neg=("O=C(OC1CCCCC1)c1ccc(O)c(O)c1", 0)),
    # --- alkyl building blocks --------------------------------------------
    "prenyl": dict(
        defn="3-methylbut-2-enyl CH2-CH=C(CH3)2 or 3-methylbut-3-enyl CH2-CH2-C(=CH2)CH3 on C, N or O",
        smarts=["[#6,#7,#8][CH2:1][CH1]=[CX3]([CH3])[CH3]", "[#6,#7,#8][CH2:1][CH2][CX3](=[CH2])[CH3]"],
        pos=("CC(C)=CCc1c(O)cc(O)cc1O", 1), neg=("CC(C)CCc1ccccc1", 0)),
    "tert_butyl": dict(
        defn="sp3 carbon without H carrying three methyls",
        smarts=["[CX4;H0:1]([CH3])([CH3])([CH3])[!#1]"],
        pos=("CC(C)(C)c1ccccc1", 1), neg=("CC(C)c1ccccc1", 0)),
    "isopropyl": dict(
        defn="sp3 CH carrying two methyls",
        smarts=["[CX4;H1:1]([CH3])([CH3])[!#1]"],
        pos=("CC(C)CC(N)C(=O)O", 1), neg=("CC(C)(C)c1ccccc1", 0)),
    # --- additions by F3 (2026-10-09) --------------------------------------
    "amide_primary": dict(
        defn="primary carboxamide C(=O)-NH2 on a carbon-bound carbonyl",
        smarts=["[CX3;$(C[#6]):1](=[OX1])[NX3H2]"],
        pos=("NC(=O)c1cccnc1", 1), neg=("CNC(=O)c1cccnc1", 0)),
    "methylenedioxy": dict(
        defn="O-CH2-O bridging two adjacent aromatic carbons (1,3-benzodioxole)",
        smarts=["[CH2:1]1[OX2]c:c[OX2]1"],
        pos=("C=CCc1ccc2OCOc2c1", 1), neg=("COc1ccc(CC=C)cc1OC", 0)),
    "n_dimethyl": dict(
        defn="N,N-dimethylamino on a non-methyl carbon (neutral or protonated); amides excluded",
        smarts=["[NX3;H0;" + _AMINE + ":1]([CH3])([CH3])[#6;!$([CH3])]",
                "[NX4+;H1:1]([CH3])([CH3])[#6;!$([CH3])]"],
        pos=("CN(C)CCc1c[nH]c2ccccc12", 1), neg=("CNCCc1c[nH]c2ccccc12", 0)),
    "n_trimethyl": dict(
        defn="trimethylammonium N+(CH3)3 on carbon (choline, betaines, carnitine)",
        smarts=["[NX4+;H0:1]([CH3])([CH3])([CH3])[#6]"],
        pos=("C[N+](C)(C)CC(=O)[O-]", 1), neg=("CN(C)CC(=O)O", 0)),
    "s_methyl": dict(
        defn="methyl on a two-connected sulfur that is bonded to another carbon",
        smarts=["[CH3:1][SX2][#6]"],
        pos=("CSCCC(N)C(=O)O", 1), neg=("CCSCC", 0)),
    "ethoxy": dict(
        defn="ethyl on oxygen, CH3-CH2-O-C (ethyl ethers and ethyl esters)",
        smarts=["[CH3][CH2:1][OX2][#6]"],
        pos=("CCOC(=O)c1ccccc1", 1), neg=("COC(=O)c1ccccc1", 0)),
    "guanidine": dict(
        defn="non-aromatic carbon bonded to three nitrogens with one C=N (guanidine, guanidinium)",
        smarts=["[CX3;!$(C=[O,S]):1]([#7])([#7])=[#7]"],
        pos=("NC(=N)NCCCC(N)C(=O)O", 1), neg=("NC(=O)NCCCC(N)C(=O)O", 0)),
    "n_arom": dict(
        defn="aromatic ring nitrogen of any kind (pyridine-type, pyrrole-type, N-substituted, charged)",
        smarts=["[n:1]"],
        pos=("Cn1cnc2c1c(=O)n(C)c(=O)n2C", 4), neg=("C1CCNCC1", 0)),
    "indole": dict(
        defn="indole nucleus: pyrrole-type aromatic N in a five-ring fused to an all-carbon benzene ring "
             "(carbazoles and beta-carbolines match once)",
        smarts=["[nX3:1]1ccc2ccccc12"],
        pos=("NCCc1c[nH]c2ccc(O)cc12", 1), neg=("c1ccc2[nH]cnc2c1", 0)),
    "catechol": dict(
        defn="pair of free hydroxyls on adjacent aromatic carbons; a pyrogallol counts two pairs",
        smarts=["[OX2H1:1]c:c[OX2H1:2]"],
        pos=("O=C(O)C=Cc1ccc(O)c(O)c1", 1), neg=("COc1cc(C=CC(=O)O)ccc1O", 0)),
    "pentoside_n": dict(
        defn="N-glycosidic pentofuranose (nucleoside ribose or arabinose): furanose ring with C2 and C3 "
             "oxygenated, C4 bearing CH2-O, anomeric carbon bonded to nitrogen",
        smarts=["[#7][CH1:1]1[OX2][CH1]([CH2][OX2])[CH1]([OX2])[CH1]1[OX2]"],
        pos=("Nc1ncnc2c1ncn2C1OC(CO)C(O)C1O", 1), neg=("Nc1ncnc2c1ncn2C1CC(O)C(CO)O1", 0)),
    "sugar_any": dict(
        defn="any sugar-like ring: a non-aromatic 5- or 6-membered ring of sp3 carbons and exactly one oxygen, "
             "with an anomeric carbon (ring C next to the ring O that carries an exocyclic O or N, or an aromatic "
             "carbon as in C-glycosides) and exocyclic single-bonded O or N on at least 3 ring carbons "
             "(6-ring) or 2 ring carbons (5-ring), the anomeric one included",
        smarts=[],
        pos=("CC1OC(OC2CCCCC2)CC(O)C1O", 1), neg=("OC1CCOCC1", 0)),
    # --- additions answering F2's diagnostic ions (2026-10-09, second batch) ----
    "phosphocholine": dict(
        defn="phosphocholine head group: phosphate P bonded through O-CH2-CH2 to a trimethylammonium N",
        smarts=["[PX4:1](=[OX1])([OX2,OX1-])([OX2,OX1-])[OX2][CH2][CH2][NX4+]([CH3])([CH3])[CH3]"],
        pos=("C[N+](C)(C)CCOP(=O)([O-])OCC(O)CO", 1), neg=("NCCOP(=O)(O)OCC(O)CO", 0)),
    "hydroxybenzyl": dict(
        defn="benzene ring with one free OH (ortho, meta or para), one sp3 carbon substituent and four ring H",
        smarts=["[OX2H1]c1[cH][cH]c([CX4:1])[cH][cH]1", "[OX2H1]c1c([CX4:1])[cH][cH][cH][cH]1",
                "[OX2H1]c1[cH]c([CX4:1])[cH][cH][cH]1"],
        pos=("NCCc1ccc(O)cc1", 1), neg=("COc1ccc(CCN)cc1", 0)),
    "methoxybenzyl": dict(
        defn="benzene ring with one methoxy (ortho, meta or para), one sp3 carbon substituent and four ring H",
        smarts=["[CH3][OX2]c1[cH][cH]c([CX4:1])[cH][cH]1", "[CH3][OX2]c1c([CX4:1])[cH][cH][cH][cH]1",
                "[CH3][OX2]c1[cH]c([CX4:1])[cH][cH][cH]1"],
        pos=("COc1ccc(CCN)cc1", 1), neg=("NCCc1ccc(O)cc1", 0)),
    "flav_a57": dict(
        defn="5,7-dihydroxy A ring of a flavonoid or chromone: benzene ring with free OH at C5 and C7, H at C6 and C8, "
             "a ring oxygen on C8a and a ring carbonyl carbon on C4a (flavones, flavonols, flavanones, isoflavones)",
        smarts=["[OX2H1]c1[cH]c([#8X2;R])c([#6X3;R:1]=[OX1])c([OX2H1])[cH]1"],
        pos=("O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12", 1), neg=("O=c1cc(-c2ccccc2)oc2cc(O)ccc12", 0)),
    "piperidine": dict(
        defn="saturated six-membered ring of five sp3 carbons and one non-aromatic N, or an N-methylpyrrolidine ring "
             "(both give C5H10N+)",
        smarts=["[NX3,NX4+;R:1]1[CX4][CX4][CX4][CX4][CX4]1", "[CH3][NX3,NX4+;R:1]1[CX4][CX4][CX4][CX4]1"],
        pos=("CN1CCCC1c1cccnc1", 1), neg=("C1CCNC1", 0)),
    "tropane": dict(
        defn="N-methyl-8-azabicyclo[3.2.1]octane nucleus (tropane); nortropanes without the N-methyl do not count",
        smarts=["[CH3][#7:1]1[#6;!a]2[#6;!a][#6;!a][#6;!a]1[#6;!a][#6;!a][#6;!a]2"],
        pos=("CN1C2CCC1CC(O)C2", 1), neg=("OC1CC2CCC(C1)N2", 0)),
    "thiq": dict(
        defn="1,2,3,4-tetrahydroisoquinoline nucleus: N and three sp3 carbons fused to a benzene ring "
             "(benzylisoquinolines, aporphines, protoberberines with a saturated B ring)",
        smarts=["[#7;!a:1]1[CX4][CX4]c2ccccc2[CX4]1"],
        pos=("CC1NCCc2cc(O)c(O)cc12", 1), neg=("c1ccc2cnccc2c1", 0)),
    "adenine": dict(
        defn="6-aminopurine nucleus, exocyclic N free or substituted, any ring N substituted (adenosine, cytokinins)",
        smarts=["[NX3:1]c1ncnc2ncnc12"],
        pos=("Nc1ncnc2c1ncn2C1OC(CO)C(O)C1O", 1), neg=("O=c1[nH]cnc2[nH]cnc12", 0)),
    "guanine": dict(
        defn="2-amino-6-oxopurine nucleus in its lactam or lactim form",
        smarts=["[NX3:1]c1nc2ncnc2c(=[OX1])n1", "[NX3:1]c1nc2ncnc2c([OX2H1])n1"],
        pos=("Nc1nc2c(ncn2C2OC(CO)C(O)C2O)c(=O)[nH]1", 1), neg=("Nc1ncnc2c1ncn2C1OC(CO)C(O)C1O", 0)),
    "quinic_acid": dict(
        defn="quinic acid core: cyclohexane with C1 bearing O and a carboxyl (acid or ester), C3, C4, C5 each bearing O "
             "(free or acylated), C2 and C6 as CH2",
        smarts=["[CX4:1]1([OX2])([CX3](=[OX1])[OX2,OX1-])[CH2][CH1]([OX2])[CH1]([OX2])[CH1]([OX2])[CH2]1"],
        pos=("O=C(C=Cc1ccc(O)c(O)c1)OC1CC(O)(C(=O)O)CC(O)C1O", 1), neg=("OC1CC(C(=O)O)=CC(O)C1O", 0)),
    # --- additions answering F2's second vocabulary batch (2026-10-09) -------------
    "benzoyl": dict(
        defn="unsubstituted benzoyl: carbonyl carbon bonded to a phenyl ring with five ring H and to an O, N or C "
             "(benzoate esters, benzamides, phenyl ketones, benzoic acid)",
        smarts=["[cH]1[cH][cH][cH][cH]c1[CX3:1](=[OX1])[#6,#7,#8]"],
        pos=("O=C(OC1CCCCC1)c1ccccc1", 1), neg=("O=C(OC1CCCCC1)c1ccc(O)cc1", 0)),
    "tigloyl_ester": dict(
        defn="ester of a C5 alpha,beta-unsaturated acid: 2-methylbut-2-enoate (tiglate, angelate) or "
             "3-methylbut-2-enoate (senecioate)",
        smarts=["[#6][OX2;H0][CX3:1](=[OX1])[CX3]([CH3])=[CH1][CH3]",
                "[#6][OX2;H0][CX3:1](=[OX1])[CH1]=[CX3]([CH3])[CH3]"],
        pos=("CC=C(C)C(=O)OC1CCCCC1", 1), neg=("CCC(C)C(=O)OC1CCCCC1", 0)),
}

SEED_IDS = (
    "oh_aliphatic", "oh_phenol", "cooh", "ester", "lactone", "methyl_ester", "methoxy_aryl",
    "methoxy_alkyl", "acetyl_ester", "n_acetyl", "amide", "amine_primary", "amine_secondary",
    "amine_tertiary", "n_methyl", "n_quaternary", "nitrile", "nitro", "ketone", "aldehyde",
    "sulfate", "sulfonyl", "thioether", "thiol", "phosphate", "chloro", "bromo", "fluoro", "iodo",
    "hexoside_o", "hexoside_c", "deoxyhexoside", "pentoside", "glucuronide", "hexnac",
    "malonyl_ester", "caffeoyl_ester", "coumaroyl_ester", "feruloyl_ester", "galloyl_ester",
    "prenyl", "tert_butyl", "isopropyl",
)
ADDED_IDS = (
    "amide_primary", "methylenedioxy", "n_dimethyl", "n_trimethyl", "s_methyl", "ethoxy",
    "guanidine", "n_arom", "indole", "catechol", "pentoside_n", "sugar_any",
    "phosphocholine", "hydroxybenzyl", "methoxybenzyl", "flav_a57", "piperidine", "tropane",
    "thiq", "adenine", "guanine", "quinic_acid",
    "benzoyl", "tigloyl_ester",
)
# description strings appended to vocab.SUBSTRUCTURES for the added ids
ADDED_DESCRIPTIONS = {
    "amide_primary": "primary carboxamide", "methylenedioxy": "methylenedioxy on arene",
    "n_dimethyl": "N,N-dimethylamino", "n_trimethyl": "trimethylammonium",
    "s_methyl": "S-methyl", "ethoxy": "O-ethyl (ether or ester)", "guanidine": "guanidine",
    "n_arom": "aromatic ring nitrogen", "indole": "indole nucleus",
    "catechol": "ortho-dihydroxy arene pair", "pentoside_n": "N-linked pentofuranose (nucleoside)",
    "sugar_any": "any sugar-like ring",
    "phosphocholine": "phosphocholine head group", "hydroxybenzyl": "hydroxybenzyl (one free OH)",
    "methoxybenzyl": "methoxybenzyl (one OMe)", "flav_a57": "5,7-dihydroxy flavonoid A ring",
    "piperidine": "piperidine or N-methylpyrrolidine ring", "tropane": "tropane nucleus",
    "thiq": "tetrahydroisoquinoline nucleus", "adenine": "adenine nucleus",
    "guanine": "guanine nucleus", "quinic_acid": "quinic acid core",
    "benzoyl": "unsubstituted benzoyl", "tigloyl_ester": "tigloyl / angeloyl / senecioyl ester",
}
