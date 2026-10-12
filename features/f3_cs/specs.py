"""F3-cs ledger rows: descriptors of a candidate structure, no spectrum needed.

Shared conventions (every row):
- Input is the candidate SMILES. The molecule is parsed with RDKit 2026.03.3
  and stereochemistry is removed before anything is computed, so stereoisomers
  give identical rows. An unparseable SMILES gives NaN in every column.
- Tautomers share a metric key but may be stored in different forms. Columns
  whose value differed between the stored form and the metric's canonical
  tautomer on the sample are flagged 'tautomer-sensitive' in `notes` with the
  measured share of molecules affected (REPORT.md has the table).
- Worked examples use quercetin 3-O-glucoside (isoquercitrin, C21H20O12),
  SMILES OCC1OC(Oc2c(-c3ccc(O)c(O)c3)oc3cc(O)cc(O)c3c2=O)C(O)C(O)C1O, called Q3G.
- Priors (group 'prior') read training STRUCTURES only, never spectra or
  labels of the query. They are computed leave-one-structure-out: the
  candidate's own training entry is removed before counting.

Import-safe without RDKit (pure data).
"""
from __future__ import annotations

from features.common.spec import FeatureSpec
from features.f3_cs.smarts import ADDED_IDS, SEED_IDS, SUBSTRUCTURE_DEFS

FAMILY = "f3_cs"
SMILES_IN = ("smiles",)

# id -> (what spectral evidence the count answers, status, notes)
_SUB = {
    "oh_aliphatic": "Each aliphatic OH is a site for H2O loss (18.0106); the number of consecutive water losses seen cannot exceed it by much.",
    "oh_phenol": "Phenols give CO loss (27.9949) after ring contraction and carry the charge in [M-H]-; they do not lose water easily, unlike aliphatic OH.",
    "cooh": "Carboxylic acids lose CO2 (43.9898) in negative mode and H2O + CO (46.0055) in positive mode, and make [M-H]- the dominant ion.",
    "ester": "An acyclic ester bond is a low-energy cleavage: the acid or the alcohol half is lost as a neutral, so candidate esters predict a specific pair of fragments.",
    "lactone": "Lactones lose CO2 or CO + H2O without splitting the molecule; isomers that are open-chain esters split instead.",
    "methyl_ester": "Methyl esters lose CH3OH (32.0262) or CH2=C=O-type fragments; separates them from isomeric ethyl or acid forms.",
    "methoxy_aryl": "Aryl methyl ethers lose a methyl RADICAL (15.0235), a rare odd-electron loss that is close to diagnostic, then CO.",
    "methoxy_alkyl": "Alkyl methyl ethers lose CH3OH (32.0262) rather than a methyl radical; contrasts with methoxy_aryl among isomers.",
    "acetyl_ester": "O-acetyl groups lose ketene (42.0106) or acetic acid (60.0211).",
    "n_acetyl": "N-acetyl groups lose ketene (42.0106) but not acetic acid; with acetyl_ester it splits the two readings of a 42 loss.",
    "amide": "The amide C-N bond is the standard cleavage of peptides and alkaloid amides (b/y-type ions); also gates amide-specific losses.",
    "amine_primary": "Primary amines lose NH3 (17.0265); the loss is weak or absent for secondary and tertiary amines.",
    "amine_secondary": "Secondary amines protonate strongly and lose the amine as RNH2 (e.g. CH5N 31.0422 for N-methyl).",
    "amine_tertiary": "Tertiary amines are the most basic common site: they fix the charge and give amine-containing low-mass ions.",
    "n_methyl": "N-methyl groups give CH5N / C2H7N / C3H9N losses depending on substitution and CH3 radical loss from N-methyl aromatics.",
    "n_quaternary": "A fixed positive charge: observed as [M]+, cannot form [M+H]+ or [M+Na]+ without a counter-ion, so it must agree with the observed adducts.",
    "nitrile": "Nitriles lose HCN (27.0109).",
    "nitro": "Nitro groups lose NO (29.998) and NO2 (45.993) radicals and ionise in negative mode.",
    "ketone": "Carbonyls lose CO (27.9949) and direct alpha-cleavage; counted with the enol form so tautomers agree.",
    "aldehyde": "Aldehydes lose CO (27.9949) and H2 + CO readily; contrasts with isomeric ketones and epoxides.",
    "sulfate": "Sulfate esters lose SO3 (79.9568) and give HSO4- (96.960) in negative mode.",
    "sulfonyl": "Sulfonyl groups extrude SO2 (63.9619); separates sulfonamides and sulfones from sulfates.",
    "thioether": "Thioethers lose RSH (CH4S 48.0034 for S-methyl) and carry 34S (M+2 4.5%).",
    "thiol": "Thiols lose H2S (33.9877).",
    "phosphate": "Phosphate esters lose HPO3 (79.9663) and H3PO4 (97.9769) and give PO3- (78.959) in negative mode.",
    "chloro": "C-Cl gives HCl loss (35.9767) and the 3:1 M+2 pattern that persists in every Cl-containing fragment.",
    "bromo": "C-Br gives HBr or Br radical loss and the 1:1 M+2 pattern.",
    "fluoro": "C-F gives HF loss (20.0062); fluorine has no isotope pattern, so this loss is the main spectral trace of it.",
    "iodo": "C-I gives I radical or HI loss and a large negative mass defect.",
    "hexoside_o": "An O-hexoside loses the anhydro-hexose C6H10O5 (162.0528) leaving the aglycone ion Y0; the count bounds how many 162 losses can occur.",
    "hexoside_c": "C-hexosides do not lose 162; they give cross-ring losses of C4H8O4 (120.0423) and C3H6O3 (90.0317). O- versus C-linkage is a classic isomer question.",
    "deoxyhexoside": "A 6-deoxyhexoside (rhamnose, fucose) loses C6H10O4 (146.0579).",
    "pentoside": "An O-pentoside loses C5H8O4 (132.0423).",
    "glucuronide": "A glucuronide loses C6H8O6 (176.0321) and gives m/z 175/113 in negative mode.",
    "hexnac": "HexNAc loses C8H13NO5 (203.0794) and gives the oxonium ion m/z 204.087.",
    "malonyl_ester": "Malonyl esters lose CO2 (43.9898) then the rest of the malonyl group; total C3H2O3 (86.0004).",
    "caffeoyl_ester": "Caffeoyl esters lose C9H6O3 (162.0317), 21 mDa from a hexose, and give m/z 163.039 (+) or 179.034 / 161.024 (-).",
    "coumaroyl_ester": "p-Coumaroyl esters lose C9H6O2 (146.0368), 21 mDa from a deoxyhexose, and give m/z 147.044 (+).",
    "feruloyl_ester": "Feruloyl esters lose C10H8O3 (176.0473), 15 mDa from a glucuronic acid, and give m/z 177.055 (+).",
    "galloyl_ester": "Galloyl esters lose C7H4O4 (152.0110) and give m/z 169.014 (-).",
    "prenyl": "Prenyl groups lose C4H8 (56.0626) and C5H8 (68.0626); the C4H8 loss is the standard marker of prenylated phenolics.",
    "tert_butyl": "tert-Butyl groups lose isobutene C4H8 (56.0626); with prenyl it gives the two readings of a 56 loss.",
    "isopropyl": "Isopropyl groups lose propene C3H6 (42.0470), which differs from ketene (42.0106) by 36 mDa.",
    "amide_primary": "Primary amides lose NH3 (17.0265) like primary amines, and HNCO (43.0058); separates the two NH3-loss readings.",
    "methylenedioxy": "Methylenedioxy arenes lose CH2O (30.0106) and CO; isomeric with a methoxy plus ring unsaturation.",
    "n_dimethyl": "Dimethylamino groups are lost as dimethylamine C2H7N (45.0578) and give m/z 58.065 with a two-carbon tether.",
    "n_trimethyl": "Trimethylammonium loses trimethylamine C3H9N (59.0735) and gives m/z 60.081; a fixed charge.",
    "s_methyl": "S-methyl thioethers lose methanethiol CH4S (48.0034).",
    "ethoxy": "O-ethyl groups lose ethene C2H4 (28.0313), 36 mDa from CO.",
    "guanidine": "Guanidines are the most basic common group (charge is fixed on them) and lose NH3 and CH2N2 (42.0218).",
    "n_arom": "Aromatic ring nitrogens are lost as HCN (27.0109) on ring opening and raise proton affinity; counts the N locked in heteroaromatics.",
    "indole": "Indoles give the m/z 130.065 / 132.081 / 144.081 family and the tryptamine side-chain loss; a frequent alkaloid skeleton.",
    "catechol": "Catechols lose H2O and CO from adjacent hydroxyls and ionise strongly in negative mode; position isomers of dihydroxy arenes differ here.",
    "pentoside_n": "Nucleoside ribose is lost as C5H8O4 (132.0423) leaving the protonated base; same mass as an O-pentoside loss but from nitrogen.",
    "phosphocholine": "Phosphocholine gives the head-group ion m/z 184.0733, among the most specific ions in lipid MS/MS; F2 detects it as qc_ion_phosphocholine.",
    "hydroxybenzyl": "A hydroxybenzyl unit gives the hydroxytropylium ion C7H7O+ (107.0491) by benzylic cleavage.",
    "methoxybenzyl": "A methoxybenzyl unit gives C8H9O+ (121.0648); with hydroxybenzyl it separates O-methyl position isomers.",
    "flav_a57": "Retro-Diels-Alder cleavage of the C ring releases the A ring as 1,3A+ (153.0182) or 1,3A- (151.0037) only when C5 and C7 carry free OH and C6, C8 are unsubstituted.",
    "piperidine": "Piperidine and N-methylpyrrolidine rings give C5H10N+ (84.0808); marks the alkaloid sub-class among isomers.",
    "tropane": "Tropane esters give C8H14N+ (124.1121) after losing the acid.",
    "thiq": "Benzylisoquinolines cleave the benzylic bond to a dihydroisoquinolinium ion (192.1019 for the N-methyl hydroxy-methoxy pattern).",
    "adenine": "Adenine-containing molecules give the protonated base C5H6N5+ (136.0618).",
    "guanine": "Guanine-containing molecules give C5H6N5O+ (152.0567).",
    "quinic_acid": "Quinic acid esters give quinate (191.0561) and dehydrated quinate (173.0455) in negative mode; which one dominates tells the acylation position.",
    "benzoyl": "An unsubstituted benzoyl gives the benzoyl cation C7H5O+ (105.0335); F2 measured it for 29 of 32 such structures.",
    "tigloyl_ester": "Tigloyl, angeloyl and senecioyl esters, common on terpenoid and alkaloid skeletons, lose the C5 acid C5H8O2 (100.0524).",
    "sugar_any": "Catches deoxy, amino and methylated sugars that the typed counts miss; any sugar ring predicts the low-mass sugar ions and a glycosidic cleavage.",
}



def _sub_spec(sid: str) -> FeatureSpec:
    d = SUBSTRUCTURE_DEFS[sid]
    pos, neg = d["pos"], d["neg"]
    how = ("Ring walk, see features/f3_cs/compute.py count_sugar_rings." if not d["smarts"]
           else "SMARTS (anchor atoms mapped :1/:2): " + " OR ".join(d["smarts"]) + ".")
    return FeatureSpec(
        name=f"cs_n_{sid}", family=FAMILY, group="substructure",
        definition=f"Count of: {d['defn']}. Number of distinct anchor atoms matched on the stereo-stripped molecule. {how}",
        example=f"{pos[0]} -> {pos[1]}; {neg[0]} -> 0",
        rationale=_SUB[sid],
        source="own SMARTS; seed id list from the orchestrator" if sid in SEED_IDS else "own SMARTS; id added by F3",
        inputs=SMILES_IN, missing="NaN when the SMILES does not parse", norm="integer count >= 0",
        needs_rdkit=True, cost="low", status="implemented", notes="")


def _s(name, group, definition, example, rationale, source="own", norm="", **kw) -> FeatureSpec:
    kw.setdefault("inputs", SMILES_IN)
    kw.setdefault("missing", "NaN when the SMILES does not parse")
    kw.setdefault("needs_rdkit", True)
    kw.setdefault("status", "implemented")
    return FeatureSpec(name=name, family=FAMILY, group=group, definition=definition, example=example,
                       rationale=rationale, source=source, norm=norm, **kw)


_KF = ("Kind and Fiehn 2007, BMC Bioinformatics 8:105 (Seven Golden Rules; CC BY 2.0). Read 2026-10-09 "
       "(Europe PMC full text, PMC1851972): the ratio limits (Table 2, common range) and the element-count "
       "limits (Table 3) quoted in these rows match the paper")
_FORMULA = [
    _s("cs_f_n_c", "formula", "Number of carbon atoms in the candidate (from the parsed molecule, implicit H included in cs_f_n_h).",
       "Q3G C21H20O12 -> 21", "Carbon count sets the M+1 isotope ratio (1.08% per C) and the scale of every other count; "
       "the ranker needs it to read ratios and F2's element evidence.", norm="integer"),
    _s("cs_f_n_h", "formula", "Number of hydrogen atoms (implicit and explicit).", "Q3G -> 20",
       "With carbon count it fixes saturation; separates candidates of different formula inside one mass window.", norm="integer"),
    _s("cs_f_n_n", "formula", "Number of nitrogen atoms.", "Q3G -> 0; caffeine C8H10N4O2 -> 4",
       "Nitrogen parity rule: an odd N count gives an even-electron ion of even nominal m/z; N also drives positive-mode response.", norm="integer"),
    _s("cs_f_n_o", "formula", "Number of oxygen atoms.", "Q3G -> 12",
       "Oxygen count bounds water, CO and CO2 losses and tracks negative-mode response.", norm="integer"),
    _s("cs_f_n_s", "formula", "Number of sulfur atoms.", "Q3G -> 0; methionine -> 1",
       "Sulfur adds 4.5% to M+2 per atom and a negative mass defect; F4 checks it against the measured isotope pattern.", norm="integer"),
    _s("cs_f_rdbe", "formula", "Rings plus double bonds from the formula: C + Si - (H + halogens)/2 + (N + P + B)/2 + 1 (chem.rdbe).",
       "Q3G: 21 - 20/2 + 1 = 12", "Unsaturation level decides how much of the spectrum is ring cleavage versus simple loss; "
       "aromatic polycycles (high RDBE/C) fragment little at 20 eV.", norm="float, half-integers possible for charged formulas"),
    _s("cs_f_h_per_c", "formula", "H/C atom ratio; NaN when the candidate has no carbon.", "Q3G: 20/21 = 0.952",
       "Saturation normalised for size; lipids near 2, polyphenols near 1, the regions fragment differently. "
       "Golden rule 4 expects 0.2 to 3.1.", source=_KF, norm="ratio, typically 0.2-3.1"),
    _s("cs_f_o_per_c", "formula", "O/C atom ratio; NaN when the candidate has no carbon.", "Q3G: 12/21 = 0.571",
       "Oxygenation level: sugars near 1, terpenoids near 0.1. High O/C candidates should show repeated water losses.",
       source=_KF, norm="ratio, typically 0-1.2"),
    _s("cs_f_rel_mass_defect", "formula", "Relative mass defect in ppm: 1e6 * (monoisotopic mass - nominal mass) / monoisotopic mass, "
       "nominal mass summed from integer mass numbers of the most abundant isotopes.", "Q3G: 1e6 * (464.0955 - 464) / 464.0955 = 205.8",
       "A compound-class signature (hydrogen-rich lipids high, oxygen- or halogen-rich low) that fragments inherit; "
       "F2 measures the fragments' defects.", norm="ppm, about -500 to 1000"),
    _s("cs_f_iso_m1", "formula", "Theoretical (M+1)/M intensity ratio of the neutral formula from chem.isotope_ratios.",
       "Q3G: 21*0.010816 + 20*0.000115 + 12*0.000381 = 0.2340", "The candidate side of F4's comparison with the measured M+1 ratio (qc_iso_m1_ratio).",
       source="features/common/chem.py isotope_ratios", norm="ratio, about 0.05-0.8"),
    _s("cs_f_iso_m2", "formula", "Theoretical (M+2)/M intensity ratio of the neutral formula from chem.isotope_ratios "
       "(34S, 37Cl, 81Br, 18O and pairs of M+1 isotopes).", "Q3G: 12*0.002055 + (0.2340^2 - 0.002459)/2 = 0.0508",
       "Sulfur, chlorine and bromine dominate M+2; the candidate side of F4's M+2 check.",
       source="features/common/chem.py isotope_ratios", norm="ratio, 0.005 to about 2"),
    _s("cs_f_golden_viol", "formula", "Number of violated formula plausibility checks out of four: SENIOR/LEWIS valence sum (even, and "
       ">= 2*(atoms-1)); H/C in [0.2, 3.1]; heteroatom ratios N/C <= 1.3, O/C <= 1.2, P/C <= 0.3, S/C <= 0.8, F/C <= 1.5, "
       "Cl/C <= 0.8, Br/C <= 0.8; multi-element limits (N,O,P,S all > 1: N < 10, O < 20, P < 4, S < 3; N,O,P all > 3: "
       "N < 11, O < 22, P < 6; O,P,S all > 1: O < 14, P < 3, S < 3; P,S,N all > 1: P < 3, S < 3, N < 4; "
       "N,O,S all > 6: N < 19, O < 14, S < 8).", "Q3G -> 0 violations",
       "Generated or database-noise candidates with implausible formulas fail these; real natural products almost never do.",
       source=_KF, norm="integer 0-4"),
]

_SKELETON = [
    _s("cs_sk_n_rings", "skeleton", "Number of rings in the smallest set of smallest rings (RDKit RingInfo.NumRings).", "Q3G -> 4",
       "Each ring needs two bond cuts to yield a fragment, so ring count sets how sparse low-energy spectra are.", norm="integer"),
    _s("cs_sk_n_arom_rings", "skeleton", "Number of aromatic rings (rdMolDescriptors.CalcNumAromaticRings).", "Q3G -> 3",
       "Aromatic rings survive collision; their count predicts intact-core ions and a high precursor survival at 20 eV.", norm="integer"),
    _s("cs_sk_n_ring_systems", "skeleton", "Number of ring systems: connected components of the graph formed by ring bonds only "
       "(fused, bridged and spiro rings join one system).", "Q3G: chromone, B ring, glucose -> 3",
       "Bonds between ring systems are the single cuts that give the main fragments; n systems predicts n-1 inter-system cleavages.", norm="integer"),
    _s("cs_sk_largest_ring_system", "skeleton", "Heavy atoms in the largest ring system (ring atoms only, substituents excluded); 0 for acyclic.",
       "Q3G: chromone core -> 10", "Size of the largest unit that cannot be split by one cut; bounds the largest low-energy neutral loss.", norm="integer"),
    _s("cs_sk_n_spiro", "skeleton", "Number of spiro atoms (rdMolDescriptors.CalcNumSpiroAtoms).", "Q3G -> 0; spiro[4.5]decane -> 1",
       "Spiro centres are a natural-product signature and block retro-Diels-Alder paths that fused isomers have.", norm="integer"),
    _s("cs_sk_n_bridgehead", "skeleton", "Number of bridgehead atoms (rdMolDescriptors.CalcNumBridgeheadAtoms).", "Q3G -> 0; camphor -> 2",
       "Bridged polycycles (terpenoids, alkaloids) need several cuts per fragment; flags candidates whose spectra should be core-dominated.", norm="integer"),
    _s("cs_sk_fsp3", "skeleton", "Fraction of carbons that are sp3 (rdMolDescriptors.CalcFractionCSP3); NaN without carbon.", "Q3G: 6/21 = 0.286",
       "Saturated skeletons fragment by charge-remote and water-loss routes, flat aromatic ones by ring cleavage and radical losses.", norm="[0, 1]"),
    _s("cs_sk_n_rot", "skeleton", "Rotatable bonds, RDKit strict definition (rdMolDescriptors.CalcNumRotatableBonds).", "Q3G -> 4",
       "Counts flexible acyclic bonds, i.e. the candidate single-cut sites between non-terminal groups.", norm="integer"),
    _s("cs_sk_n_stereo", "skeleton", "Potential tetrahedral stereocentres on the stereo-stripped molecule "
       "(Chem.FindMolChiralCenters, includeUnassigned=True, useLegacyImplementation=False). Identity-safe: does not read stored stereo marks.",
       "Q3G: the five sugar ring carbons -> 5", "Stereocentre density separates natural-product-like candidates from flat synthetic ones without using any database prior.", norm="integer"),
    _s("cs_sk_scaffold_frac", "skeleton", "Heavy atoms in the Bemis-Murcko scaffold divided by all heavy atoms; 0 for acyclic molecules.",
       "Q3G: 24 scaffold atoms of 33 -> 0.727", "Share of the molecule that is ring framework; the rest is side chains that leave as small neutral losses.",
       source="Bemis and Murcko 1996, J. Med. Chem. 39:2887; RDKit MurckoScaffold", norm="[0, 1]"),
    _s("cs_sk_max_ring_size", "skeleton", "Size of the largest ring in the smallest set of smallest rings; 0 for acyclic.", "Q3G -> 6; erythromycin -> 14",
       "Macrocycles (ring >= 12) open at one bond without losing mass, giving spectra unlike small-ring isomers.", norm="integer"),
    _s("cs_sk_n_cc_double", "skeleton", "Number of non-aromatic C=C double bonds.", "Q3G -> 0; limonene -> 2",
       "Isolated alkenes direct allylic cleavage and retro-Diels-Alder; with RDBE and ring counts it locates the unsaturation.", norm="integer"),
]

_HL = ("site classes in the textbook order of gas-phase basicity; Hunter and Lias 1998, J. Phys. Chem. Ref. Data "
       "27(3):413-656 is the standard table (a NIST evaluation; cited from memory, not opened, and no value from it "
       "is used)")
_ION = [
    _s("cs_ion_n_basic_n", "ionisation", "Number of strongly basic nitrogens: non-aromatic sp3 amine N with only C/H neighbours and no "
       "adjacent C=O, C=S, C=N, S, P, N, O or aromatic atom, plus one per amidine or guanidine carbon. Quaternary N is not counted.",
       "Q3G -> 0; nicotine (pyrrolidine N) -> 1", "A strongly basic N fixes the proton: [M+H]+ dominates, [M+Na]+ is weak and nearly every "
       "fragment ion keeps that N. F4 compares it with the observed adduct set.", source="own; " + _HL, norm="integer"),
    _s("cs_ion_pa_class", "ionisation", "Ordinal class of the most basic site: 0 none (C, H, halogen only); 1 hydroxyl or ether O; "
       "2 carbonyl O (ketone, aldehyde, acid, ester); 3 amide, nitrile, pyrrole-type N, aryl amine, sulfoxide; 4 pyridine-type aromatic N or imine; "
       "5 aliphatic amine; 6 amidine or guanidine.", "Q3G: best site is a carbonyl O -> 2; nicotine -> 5",
       "Proton affinity of the best site predicts whether a protonated molecule forms at all or sodium and ammonium adducts take over.",
       source="own; " + _HL, norm="integer 0-6"),
    _s("cs_ion_acid_class", "ionisation", "Ordinal class of the most acidic site: 0 none; 1 aliphatic OH, amide or amine N-H; "
       "2 phenol, enol, thiol, imide or azole N-H; 3 carboxylic acid; 4 sulfate, sulfonic or phosphoric acid.",
       "Q3G: phenols -> 2; citric acid -> 3", "Decides whether [M-H]- forms easily and whether formate or chloride adducts appear instead "
       "(they need a molecule that does not deprotonate).", norm="integer 0-4"),
    _s("cs_ion_n_perm_pos", "ionisation", "Number of permanently charged cationic atoms: N+, P+, S+ or O+ with formal charge +1, no hydrogen, "
       "and no directly bonded negatively charged atom (so nitro groups and N-oxides are not counted).",
       "Q3G -> 0; choline -> 1; berberine -> 1", "A fixed cation is seen as [M]+ and cannot be [M+H]+; the precursor mass algebra differs by one proton.", norm="integer"),
    _s("cs_ion_zwitterion", "ionisation", "1 when the molecule has a cationic site (cs_ion_n_basic_n > 0 or cs_ion_n_perm_pos > 0) and an "
       "acid of class >= 3; else 0. Independent of whether the SMILES is drawn charged.", "Q3G -> 0; phenylalanine -> 1",
       "Amino-acid-like zwitterions ionise in both polarities and lose H2O + CO together (46.0055).", norm="0/1"),
    _s("cs_ion_n_chelate", "ionisation", "Number of distinct oxygen pairs O...O separated by exactly two carbons (path O-C-C-O, any bond orders; "
       "vicinal diols, polyethers, alpha-alkoxy carbonyls).", "Q3G -> 9; ethylene glycol -> 1",
       "Two oxygens three bonds apart chelate Na+ and K+; many such pairs predict strong [M+Na]+ / [M+K]+ and sodium retained on fragments.",
       norm="integer"),
    _s("cs_ion_n_hbd", "ionisation", "Number of O-H, N-H and S-H hydrogens (exchangeable hydrogens; every H on N, O or S).", "Q3G: 4 phenolic + 4 sugar OH -> 8",
       "Mobile protons enable low-energy rearrangement losses (H2O, NH3); a molecule without any gives radical and charge-remote fragments.", norm="integer"),
]

_LAB = [
    _s("cs_lab_n_glycosidic", "lability", "Number of exocyclic acetal C-O bonds: an sp3 ring carbon bonded in-ring to a ring oxygen and, "
       "outside the ring, to an oxygen that carries a carbon and no hydrogen. Counted as distinct (C, O) pairs.",
       "Q3G: glucose C1-O -> 1", "Glycosidic and other acetal bonds are the first to break in CID; each predicts a Y/B fragment pair at low energy.", norm="integer"),
    _s("cs_lab_n_activated", "lability", "Number of acyclic single bonds from a benzylic or allylic sp3 carbon (bonded to an aromatic atom or "
       "to a C=C carbon) to a further non-hydrogen atom that is not that aromatic or alkene atom.", "Q3G -> 0; phenethylamine (CH2-CH2 bond) -> 1",
       "Benzylic and allylic cleavages give resonance-stabilised cations (tropylium 91.054 and analogues); position isomers differ in how many they have.", norm="integer"),
    _s("cs_lab_n_hetero_cut", "lability", "Number of acyclic single bonds between a carbon and an O, N or S where both sides keep at least "
       "two heavy atoms after the cut.", "Q3G: aglycone C3-O and O-C1' of the sugar (the CH2-OH oxygen is terminal) -> 2",
       "Carbon-heteroatom single bonds outside rings are the cheapest cuts (MAGMa cost 1); their count is the number of easy two-piece fragmentations.",
       source="own; bond classes from MAGMa (NLeSC/MAGMa pars.py, Apache-2.0, read 2026-10-09: bonds to a heteroatom "
              "cost half of carbon-carbon bonds; paper Ridder et al. 2012, Rapid Commun. Mass Spectrom. 26:2461, abstract only)", norm="integer"),
    _s("cs_lab_rigid_frac", "lability", "Heavy atoms in the largest piece left after deleting every acyclic single bond between two "
       "non-terminal heavy atoms, divided by all heavy atoms.", "Q3G: chromone core with its carbonyl O and two OH, 13 of 33 heavy atoms -> 0.394",
       "The largest rigid block is the fragment most likely to survive; a small value means the spectrum should be rich in single-cut ions.", norm="(0, 1]"),
    _s("cs_lab_cut_balance", "lability", "Largest value, over acyclic single bonds, of (mass of the lighter side) / (molecular mass); 0 when no acyclic bond exists.",
       "Q3G: cutting aglycone C3-O frees O-glucosyl C6H11O6 (179.056 of 464.095) -> 0.386", "Says whether one cut can split the molecule into two comparable halves "
       "(both seen as ions) or only shave off small groups.", norm="[0, 0.5]"),
]

_SCORE = [
    _s("cs_sc_np_like", "score", "Natural-product-likeness score: sum of fragment (Morgan atom-environment) log-odds between natural products "
       "and synthetic molecules, size-normalised (RDKit Contrib NP_Score, npscorer.scoreMol).", "Q3G -> 2.16; the sample median is -1.30",
       "The hosts describe the hidden molecules as nature-like; decoys drawn from drug-like screening sets score lower. "
       "Structure-only, so it does not punish novel natural products the way a database frequency would.",
       source="Ertl, Roggo and Schuffenhauer 2008, J. Chem. Inf. Model. 48:68; RDKit Contrib NP_Score (BSD-3-Clause)", norm="about -5 to 5"),
    _s("cs_sc_sa", "score", "Synthetic accessibility score (RDKit Contrib SA_Score, sascorer.calculateScore): fragment commonness minus "
       "complexity penalties, scaled 1 (easy) to 10 (hard).", "Q3G -> 4.01; the sample median is 2.74",
       "Separates stereo-rich, fused natural skeletons from simple synthetic ones; complements NP-likeness with a size and ring-complexity term.",
       source="Ertl and Schuffenhauer 2009, J. Cheminform. 1:8; RDKit Contrib SA_Score (BSD-3-Clause)", norm="1-10"),
    _s("cs_sc_tpsa", "score", "Topological polar surface area in A^2 (rdMolDescriptors.CalcTPSA, N and O contributions).", "Q3G -> 210.5",
       "Polar surface tracks ionisation efficiency in both polarities and the tendency to form sodium and formate adducts.",
       source="Ertl, Rohde and Selzer 2000, J. Med. Chem. 43:3714; RDKit", norm="A^2, 0 to about 400"),
    _s("cs_sc_logp", "score", "Crippen logP (Crippen.MolLogP).", "Q3G -> -0.54",
       "Lipophilicity predicts adduct preference: apolar molecules without basic sites favour ammonium and sodium adducts.",
       source="Wildman and Crippen 1999, J. Chem. Inf. Comput. Sci. 39:868; RDKit", norm="about -5 to 12"),
]

_PR = dict(prior=True, needs_library=True, leakage="oof", inputs=("smiles", "training structures (SMILES, stored key, formula)"))
_PR_MISS = "NaN when the SMILES does not parse or no training-structure table is passed"
_PRIOR = [
    _s("cs_prior_scaffold_logn", "prior", "log(1 + n), n = number of OTHER training structures with the same Bemis-Murcko scaffold "
       "(canonical SMILES of the stereo-stripped scaffold). The candidate's own training entry (same InChIKey first block) is not counted. "
       "NaN for acyclic candidates.", "Q3G: 35 other training structures share its flavone-glycoside scaffold -> log(36) = 3.58",
       "Common scaffolds are more often the answer among training-like molecules. A prior: it scores a novel scaffold at 0 whatever the spectrum says.",
       missing=_PR_MISS + ", or the candidate is acyclic", norm="log count, 0 to about 9", **_PR),
    _s("cs_prior_ringsys_logn", "prior", "log(1 + n) for the candidate's RAREST ring system, n = number of other training structures "
       "containing a ring system with the same canonical SMILES (ring atoms and ring bonds only). NaN for acyclic candidates.",
       "Q3G: its rarest ring system (chromone or glucopyranose ring) occurs in 2,446 other structures -> 7.80", "One never-seen ring system marks an unusual skeleton even when the rest is common; softer than the scaffold prior "
       "because substituent pattern and linkers are ignored.", missing=_PR_MISS + ", or the candidate is acyclic", norm="log count, 0 to about 12", **_PR),
    _s("cs_prior_formula_logn", "prior", "log(1 + n), n = number of other training structures with the same molecular formula.",
       "Q3G: 12 other training structures are C21H20O12 -> log(13) = 2.56", "Formulas with many known isomers are the crowded cases where isomer ranking decides the score; "
       "also a weak popularity prior on the formula itself.", missing=_PR_MISS, norm="log count, 0 to about 6", **_PR),
    _s("cs_prior_max_tanimoto", "prior", "Largest Tanimoto similarity (Morgan radius 2, 1024 bits, stereo-stripped) between the candidate and any "
       "OTHER training structure.", "Q3G -> 0.98 (another quercetin hexoside; its own row is excluded)", "Distance of the candidate from known chemistry: near 1 means a close analog was measured, "
       "low means the candidate is off the training manifold, where learned scores are least reliable.", missing=_PR_MISS, norm="[0, 1]",
       cost="med", **_PR),
]

SPECS = ([_sub_spec(i) for i in SEED_IDS + ADDED_IDS]
         + _FORMULA + _SKELETON + _ION + _LAB + _SCORE + _PRIOR)


# --------------------------------------------------------------------------
# final statuses, from the sample diagnostics in measured.py (see REPORT.md)
# --------------------------------------------------------------------------
from dataclasses import replace  # noqa: E402

try:
    from features.f3_cs.measured import MEASURED  # noqa: E402
except ImportError:                      # measured.py is generated; the rows still load without it
    MEASURED = {}
try:  # carriers among all 275,810 training structures (features.tools.build_carriers, stage census)
    from features.f3_cs.measured_census import CENSUS  # noqa: E402
except ImportError:
    CENSUS = {}

# What reading real matches showed (2026-10-09; random training structures per id, seed 7, and the
# structures on which a looser yardstick pattern and the SMARTS disagree; validation_census.csv has
# the counts). None of the 37 ids read contradicted its definition.
READ_ON_REAL_MATCHES = {
    "sulfate": "6 matches read: C-O-SO3H esters and glucosinolate N-O-SO3, as defined; the 4 structures a looser "
               "pattern adds are adenosine phosphosulfates and cyclic sulfate diesters.",
    "hexnac": "6 read: peptidoglycan muropeptides and tunicamycin-type GlcNAc, as defined; 1,6-anhydro sugars are "
              "left out. Most carriers lie above the hidden test's mass range.",
    "malonyl_ester": "6 read: malonyl half-esters of glycosides and one macrolide; diesters and malonic acid are left out.",
    "feruloyl_ester": "6 read: feruloyl and isoferuloyl esters. Amides, the free acid and 3,4-dimethoxycinnamoyl esters "
                      "(what a looser pattern adds) are left out, which fits the loss: qc_nl_feruloyl fired for 28% of "
                      "these esters and 6% of the extra members.",
    "caffeoyl_ester": "5 read: caffeoyl esters of phenylethanoid glycosides and one triterpene; amides, chalcones and the "
                      "aldehyde are left out.",
    "coumaroyl_ester": "5 read: p-coumaroyl esters of iridoid and flavonoid glycosides.",
    "galloyl_ester": "5 read: galloyl esters; gallic acid itself and the biaryl units of ellagitannins are left out.",
    "phosphocholine": "6 read: phosphatidylcholines and sphingomyelins.",
    "tigloyl_ester": "6 read: tiglate / angelate and senecioate esters; tiglic acid itself is left out.",
    "glucuronide": "5 read: O-glucuronides. N-glucuronides, UDP-glucuronate and the free acid are left out by "
                   "definition (N-glucuronides still count in cs_n_sugar_any).",
    "hexoside_c": "5 read: flavone, xanthone and bergenin-type C-glycosides. The anchor must be aromatic, which leaves "
                  "out 14 training structures (aloin-type anthrones, alkynes); the 6 of them with spectra showed the "
                  "120 Da loss less often (2 of 6 against 69%), so the definition was kept.",
    "pentoside": "5 read: xylosides, arabinofuranosides and apiosides.",
    "quinic_acid": "5 read: caffeoyl-, feruloyl-, coumaroyl- and galloylquinic acids and one methyl quinate.",
    "tropane": "5 read: N-methyl tropane esters and amides. Nortropanes and N-acyl or N-alkyl nortropanes are left out "
               "by definition, and the C8H14N+ ion confirms it: 82% of these carriers fire on timsTOF against 36% "
               "of the wider group.",
    "prenyl": "5 read: C-, N- and O-prenyl groups; the terminal isopropylidene of geranyl and citronellyl chains also "
              "matches, as the definition says. S-prenyl (5 structures) does not.",
    "n_trimethyl": "5 read: betaine lipids, phosphatidylcholines and sphingomyelins; trimethylamine N-oxide is left out.",
    "phosphate": "5 read: phospholipids and sugar phosphates; inorganic phosphate and pyrophosphate are left out.",
}
for _sid in ("n_quaternary", "nitro", "aldehyde", "thiol", "iodo", "pentoside_n", "guanine", "adenine", "flav_a57", "thiq",
             "methylenedioxy", "benzoyl", "hydroxybenzyl", "methoxybenzyl", "acetyl_ester", "guanidine", "s_methyl",
             "n_dimethyl", "catechol"):
    READ_ON_REAL_MATCHES[_sid] = "4 random matches read: as defined."


def _census_note(sid: str) -> str:
    c = CENSUS.get(sid)
    if not c:
        return ""
    note = (f" All training structures: {c['n']:,} carriers, {c['tims']:,} with timsTOF spectra of a test adduct "
            f"({c['np']} of them natural-product examples) and {c['hr']:,} on other high-resolution instruments.")
    if sid in READ_ON_REAL_MATCHES:
        note += " Real matches, 2026-10-09: " + READ_ON_REAL_MATCHES[sid]
    return note

# A substructure count is a ranker feature when it is non-zero in at least 2% of sample candidates or 4% of
# the 400 sample truths, and is not a plain subset of another ranker count. Everything else is 'interface'.
SUBSET_OF = {"methyl_ester": "cs_n_ester family (every methyl ester is an ester)",
             "n_acetyl": "cs_n_amide (every N-acetyl is an amide)"}
DROPPED = {
    "cs_f_golden_viol": "Dropped: constant 0 on all 10,134 sample candidates (database structures pass every check), so "
                        "nothing about it could be verified. Its limits were written from memory; re-read against the "
                        "paper on 2026-10-09 they are right (Si/C <= 0.5 is not coded, and of Senior's three conditions "
                        "the second, sum of valences >= twice the largest valence, is missing). Worth revisiting only "
                        "for generated (de novo) candidates.",
    "cs_f_iso_m1": "Dropped: absolute Spearman 0.980 with cs_f_n_c on the sample. F4 gets the theoretical M+1 ratio "
                   "directly from chem.isotope_ratios.",
    "cs_f_rel_mass_defect": "Dropped by the orchestrator's cross-family audit, 2026-10-09: absolute Spearman 1.000 with "
                            "F1's qa_prec_rmd_ppm on the pair grid. Candidates sit within 10 ppm of the precursor mass, so "
                            "the candidate's value repeats the molecule's; what differs inside a molecule is the mass "
                            "error, which F4's pm_mass_ columns carry.",
}
INTERFACE_OTHER = {
    "cs_ion_n_perm_pos": "Interface for F4's adduct algebra (a fixed cation is [M]+, not [M+H]+); non-zero in 0.2% of "
                         "sample candidates, so not proposed as a ranker feature.",
}


def _is_ranker_substructure(sid: str) -> bool:
    m = MEASURED.get(f"cs_n_{sid}")
    if m is None or sid in SUBSET_OF:
        return False
    return m["nz_cand"] >= 0.02 or m["nz_truth"] >= 0.04


def _final(spec: FeatureSpec) -> FeatureSpec:
    m = MEASURED.get(spec.name)
    if m is None:
        return spec
    facts = (f"Sample: non-zero in {100 * m['nz_cand']:.1f}% of candidates and {100 * m['nz_truth']:.1f}% of truths "
             f"({100 * m['nz_truth_np']:.1f}% of natural-product truths); within-molecule AUC {m['auc_all']:.3f} "
             f"against all decoys, {m['auc_isomer']:.3f} against same-formula decoys.")
    if m["taut"] == m["taut"] and m["taut"] > 0:
        facts += (f" Tautomer-sensitive: differs between the stored form and the canonical tautomer for "
                  f"{100 * m['taut']:.2f}% of molecules.")
    elif not spec.prior:
        facts += " Tautomer-stable on the 1,200 molecules tested."
    if spec.prior:
        facts += " Prior: ablate separately. Tautomer effect not measured (needs both forms in the table)."
    if spec.name in DROPPED:
        return replace(spec, status="dropped", notes=DROPPED[spec.name] + " " + facts)
    if spec.name in INTERFACE_OTHER:
        return replace(spec, status="interface", notes=INTERFACE_OTHER[spec.name] + " " + facts)
    if spec.group == "substructure":
        sid = spec.name[len("cs_n_"):]
        facts += _census_note(sid)
        if _is_ranker_substructure(sid):
            return replace(spec, status="verified_local", notes="Ranker feature and F4 interface column. " + facts)
        why = (f"subset of {SUBSET_OF[sid]}" if sid in SUBSET_OF else "below 2% of candidates and 4% of truths on the sample")
        return replace(spec, status="interface", notes=f"Interface column for F4 only ({why}). " + facts)
    return replace(spec, status="verified_local", notes=(spec.notes + " " if spec.notes else "") + facts)


SPECS = [_final(s) for s in SPECS]
