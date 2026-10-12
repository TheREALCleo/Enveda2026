"""F2 ledger rows: chemical reading of fragment m/z (prefix qc_, molecule level).

Pure data. Imports only the shared vocabulary and mass arithmetic, so it loads
without RDKit. Measured numbers (coverage, lift against truth groups on the
400-molecule sample and on a 6,000-structure library check) come from
features/f2_qc/measured.py, which features.f2_qc.validate writes. Numbers on real
carriers of the chemistries the sample lacks (a case-control set drawn from all
275,810 training structures, timsTOF and other high-resolution instruments apart)
come from features/f2_qc/measured_carriers.py, which features.f2_qc.validate_carriers
writes; validation_carriers.csv beside it holds the full table.

Status. A dictionary column (qc_nl_<id>, qc_ion_<id>) is 'verified_local', a
ranker feature, only when it stands on its own: it fires in at least 2% of
the sample molecules and its lift is real (rule in _stands_alone; where the sample
and the library check hold too few carriers to judge, the carrier set decides).
Otherwise
it is 'interface': still computed, tested, returned and read by F4, but not
proposed to the ranker. Features that were built and rejected stay in the
ledger as 'dropped' with the reason in their notes.

Vocabulary used in the definitions
----------------------------------
detector view   peaks of one spectrum after clean_peaks(..., 'f01') (>= 1% of
                base peak, <= precursor + 2 Da), an absolute floor of 200 raw
                counts (relative intensity x base_peak_intensity, skipped when
                that column is null), removal of peaks above precursor + 0.5 Da
                and of 13C satellites (a peak 1.00335 Da above another one with
                at most (0.00135 x m/z + 0.02) of its intensity).
window(m)       MassTol.fragment_window(m) = max(fragment_abs, m x fragment_ppm
                x 1e-6); 3 mDa below m/z 300 at the defaults.
anchor          precursor_mz, plus the (de)protonated molecule for the labile
                adducts: [M+NH4]+ -> precursor - NH3, [M+CH2O2-H]- -> precursor
                - CH2O2, [M+Cl]- -> precursor - HCl.
strength        sqrt of a base-peak-relative intensity: 1% -> 0.10, 10% -> 0.32,
                base peak -> 1.0. Pooled over a molecule's spectra with max.
independent     a merged spectrum (several collision energies) is skipped by
spectra         mean-pooled features when single-energy spectra of the same
                adduct cover all of its energies (F1 showed it is their sum).
"""
from __future__ import annotations

from features.common import chem, vocab
from features.common.spec import FeatureSpec

FAMILY = "f2_qc"
_PEAKS = ("ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "ionization_mode",
          "base_peak_intensity")
_PEAKS_CE = _PEAKS + ("collision_energy_ev",)

try:  # written by features.f2_qc.validate; optional
    from features.f2_qc.measured import MEASURED
except Exception:  # pragma: no cover - absent before the first validation run
    MEASURED = {}
try:  # written by features.f2_qc.validate_carriers; optional
    from features.f2_qc.measured_carriers import CARRIERS
except Exception:  # pragma: no cover - absent before the first carrier validation
    CARRIERS = {}

SRC_SIRIUS = ("Boecker & Duehrkop, Fragmentation trees reloaded, J Cheminform 2016, 8:5 "
              "(CC BY 4.0), Table 3 (common losses, formulas only; the group each loss indicates is "
              "textbook chemistry); https://pmc.ncbi.nlm.nih.gov/articles/PMC4736045/ re-read 2026-10-09: "
              "the formula is in that table")
SRC_FLAV = ("Cuyckens & Claeys, J Mass Spectrom 2004, 39(1):1-15 (doi 10.1002/jms.585; paywalled, abstract "
            "only, so the ion assignments are NOT verified at the source): glycoside Y/Z/X nomenclature "
            "(Domon & Costello, Glycoconj J 1988, 5:397) and flavonoid retro-Diels-Alder ions; masses "
            "recomputed here")
SRC_CGLY = ("Du et al., Fragmentation patterns of phenolic C-glycosides, Molecules 2024, 29(13):2953, "
            "PMC11243344 (CC BY 4.0), re-read 2026-10-09: positive-mode losses of 120 and 90 Da from the "
            "C-linked sugar (its Table 2; it also reports 150 Da). The paper gives neither formulas nor the "
            "0,2X / 0,3X labels; those are Domon-Costello nomenclature and the masses are computed here")
SRC_TEXT = "textbook ESI-MS/MS fragmentation chemistry; masses computed from features.common.chem"
SRC_CARRIER = ("own: acyl ion analogous to the caffeoyl pair, added 2026-10-09 after validation on real "
               "carriers from all training structures (features/f2_qc/validation_carriers.csv); masses "
               "computed from features.common.chem")

# ---------------------------------------------------------------------------------------------
# Neutral losses: id -> (group it indicates and mechanism, source)
# ---------------------------------------------------------------------------------------------
LOSS_INFO = {
    "h2o": ("aliphatic hydroxyl or carboxylic acid; dehydration", SRC_SIRIUS),
    "nh3": ("primary amine or primary amide; deamination of the protonated molecule", SRC_SIRIUS),
    "co": ("phenol, lactone, quinone or cyclic ketone; ring contraction with CO expulsion", SRC_SIRIUS),
    "co2": ("carboxylic acid (decarboxylation, mainly [M-H]-), lactone or carbamate", SRC_SIRIUS),
    "ch3_rad": ("aryl methyl ether; homolytic O-CH3 cleavage, an odd-electron product from an "
                "even-electron precursor", SRC_SIRIUS),
    "ch4": ("aryl methyl ether next to another substituent, or a gem-dimethyl group", SRC_SIRIUS),
    "ch2o": ("primary alcohol CH2OH, methylenedioxy bridge or methoxy group; formaldehyde loss", SRC_TEXT),
    "ch4o": ("methyl ester or alkyl methyl ether; methanol loss", SRC_SIRIUS),
    "ch2o2": ("carboxylic acid in positive mode (H2O + CO) or a formate ester", SRC_TEXT),
    "c2h2o": ("O- or N-acetyl; ketene loss", SRC_SIRIUS),
    "c2h4o2": ("O-acetyl ester; acetic acid loss", SRC_TEXT),
    "c2h4": ("ethyl ester, ethyl ether or N-ethyl; ethene loss by hydrogen rearrangement", SRC_SIRIUS),
    "c3h6": ("isopropyl or n-propyl on O or N; propene loss", SRC_SIRIUS),
    "c4h8": ("tert-butyl, or a prenyl chain (C4H8 from the dimethylallyl end)", SRC_TEXT),
    "c5h8": ("O- or C-prenyl; isoprene loss", SRC_TEXT),
    "hcn": ("N-heteroaromatic ring, nitrile or aromatic amine", SRC_SIRIUS),
    "ch5n": ("N-methyl amine; methylamine loss", SRC_TEXT),
    "c2h7n": ("N,N-dimethylamine or N-ethylamine; dimethylamine loss", SRC_TEXT),
    "c3h9n": ("trimethylammonium (choline, betaines); trimethylamine loss", SRC_TEXT),
    "h2s": ("thiol or thioether", SRC_TEXT),
    "ch4s": ("S-methyl (methionine-like, methylthio); methanethiol loss", SRC_TEXT),
    "so2": ("sulfonyl, sulfonamide or sulfonate; SO2 extrusion", SRC_TEXT),
    "so3": ("sulfate ester or sulfonate; SO3 loss", SRC_TEXT),
    "h2so4": ("alkyl sulfate ester; sulfuric acid loss", SRC_TEXT),
    "hpo3": ("phosphate ester; metaphosphoric acid loss", SRC_SIRIUS),
    "h3po4": ("phosphate ester; phosphoric acid loss", SRC_TEXT),
    "hcl": ("C-Cl; hydrogen chloride loss", SRC_SIRIUS),
    "hbr": ("C-Br; hydrogen bromide loss", SRC_SIRIUS),
    "hf": ("C-F, especially CF3 and alkyl fluoride; hydrogen fluoride loss", SRC_SIRIUS),
    "hexose": ("O-linked hexose; Y-type glycosidic cleavage leaves the aglycone", SRC_FLAV),
    "hexose_h2o": ("O-linked hexose or hexosyl ester; Z-type cleavage (sugar leaves with the "
                   "glycosidic oxygen)", SRC_FLAV),
    "deoxyhexose": ("O-linked deoxyhexose (rhamnose, fucose); Y-type cleavage", SRC_FLAV),
    "pentose": ("O-linked pentose (xylose, arabinose, apiose); Y-type cleavage", SRC_FLAV),
    "hexuronic": ("O-glucuronide; Y-type cleavage", SRC_FLAV),
    "hexnac": ("N-acetylhexosamine glycoside; Y-type cleavage", SRC_TEXT),
    "malonyl": ("malonyl ester (malonylated glycosides)", SRC_FLAV),
    "caffeoyl": ("caffeoyl ester; loss of the acyl group as a ketene", SRC_TEXT),
    "coumaroyl": ("p-coumaroyl ester; loss of the acyl group as a ketene", SRC_TEXT),
    "feruloyl": ("feruloyl ester; loss of the acyl group as a ketene", SRC_TEXT),
    "galloyl": ("galloyl ester; loss of the acyl group as a ketene", SRC_TEXT),
    "c2h6o": ("ethyl ester or ethyl ether; ethanol loss", SRC_TEXT),
    "ch3no": ("primary carboxamide; NH3 followed by CO (formamide composition)", SRC_TEXT),
    "c4h8o4": ("C-linked hexose; 0,2X cross-ring cleavage of the sugar (120.0423), which a "
               "C-C glycosidic bond forces because the sugar cannot leave whole", SRC_CGLY),
    "c3h6o3": ("C-linked hexose; 0,3X cross-ring cleavage (90.0317)", SRC_CGLY),
    "dihexose": ("two hexoses on one position (sophoroside, gentiobioside) leaving together", SRC_FLAV),
    "hex_dhex": ("hexose + deoxyhexose on one position (rutinoside, neohesperidoside) leaving "
                 "together", SRC_FLAV),
    "c5h8o2": ("tigloyl, angeloyl or senecioyl ester; loss of the C5 unsaturated acid", SRC_TEXT),
}

# ---------------------------------------------------------------------------------------------
# Diagnostic ions: id -> (group it indicates and mechanism, source)
# ---------------------------------------------------------------------------------------------
ION_INFO = {
    "hex_oxonium": ("hexose residue; oxonium ion formed when the charge stays on the sugar", SRC_FLAV),
    "hex_oxonium_2h2o": ("hexose residue; oxonium ion after two water losses", SRC_FLAV),
    "sugar_c4h5o2": ("hexose or pentose residue; furylium-type ring fragment (also the "
                     "acylcarnitine reporter)", SRC_TEXT),
    "dhex_oxonium": ("deoxyhexose residue; oxonium ion", SRC_FLAV),
    "dhex_oxonium_h2o": ("deoxyhexose residue; oxonium ion after one water loss", SRC_FLAV),
    "pent_oxonium": ("pentose residue; oxonium ion", SRC_FLAV),
    "hexnac_oxonium": ("N-acetylhexosamine residue; oxonium ion", SRC_TEXT),
    "phosphocholine": ("phosphocholine head group", SRC_TEXT),
    "hydroxybenzyl": ("p-hydroxybenzyl (tyrosine-derived units, hydroxyphenyl-alkyl); "
                      "hydroxytropylium ion", SRC_TEXT),
    "methoxybenzyl": ("methoxybenzyl or hydroxyphenethyl unit; methoxytropylium ion", SRC_TEXT),
    "flav_13a_pos": ("5,7-dihydroxy A ring of a flavonoid (1,3A+ retro-Diels-Alder ion); the "
                     "same formula is the galloyl acylium ion", SRC_FLAV),
    "caffeoyl_acylium": ("caffeoyl ester or amide; acylium ion", SRC_TEXT),
    "indole_c10h10n": ("3-(2-aminoethyl)indole (tryptamine) unit; vinyl-indolium ion", SRC_TEXT),
    "indole_c9h8n": ("3-alkylindole; 3-methyleneindolium (quinolinium) ion", SRC_TEXT),
    "piperidine_c5h10n": ("piperidine or N-methylpyrrolidine ring; cyclic iminium ion", SRC_TEXT),
    "tropane_c8h14n": ("tropane skeleton; tropylium-like N-methyl bicyclic iminium ion", SRC_TEXT),
    "isoquinoline_c11h14no2": ("N-methyl tetrahydroisoquinoline carrying one OH and one OCH3 "
                               "(benzylisoquinoline upper half)", SRC_TEXT),
    "adenine": ("adenine base (nucleosides, cytokinins); protonated nucleobase", SRC_TEXT),
    "guanine": ("guanine base; protonated nucleobase", SRC_TEXT),
    "hso4": ("sulfate ester; hydrogensulfate anion", SRC_TEXT),
    "so3_rad": ("sulfate ester or sulfonate; SO3 radical anion", SRC_TEXT),
    "po3": ("phosphate ester; metaphosphate anion", SRC_TEXT),
    "h2po4": ("phosphate ester; dihydrogenphosphate anion", SRC_TEXT),
    "bromide": ("C-Br; bromide anion", SRC_TEXT),
    "iodide": ("C-I; iodide anion", SRC_TEXT),
    "quinate": ("quinic acid ester (chlorogenic acids); quinate anion", SRC_TEXT),
    "quinate_h2o": ("quinic acid ester acylated at C4 (dehydrated quinate dominates for 4-acyl "
                    "isomers); positional evidence", SRC_TEXT),
    "caffeate": ("caffeic acid ester; caffeate anion", SRC_TEXT),
    "gallate": ("gallic acid ester; gallate anion", SRC_TEXT),
    "flav_13a_neg": ("5,7-dihydroxy A ring of a flavonoid (1,3A- retro-Diels-Alder ion)", SRC_FLAV),
    "hex_c6h9o5": ("hexose residue; dehydrated hexose anion", SRC_TEXT),
    "sugar_c5h5o3": ("hexose or hexuronic acid residue; ring fragment anion", SRC_TEXT),
    "glucuronate_c6h7o6": ("glucuronide; dehydrated glucuronate anion", SRC_TEXT),
    "phenoxide": ("unsubstituted hydroxyphenyl; phenoxide anion", SRC_TEXT),
    "benzoyl_c7h5o": ("unsubstituted benzoyl on O, N or C (benzoate esters, benzamides, phenyl "
                      "ketones); benzoyl cation", SRC_TEXT),
    "feruloyl_acylium": ("feruloyl or isoferuloyl ester (also amide); acylium ion, the feruloyl "
                         "counterpart of the caffeoyl acylium ion", SRC_CARRIER),
    "coumaroyl_acylium": ("p-coumaroyl ester (also amide); acylium ion. The same composition is "
                          "protonated coumarin, so coumarins give it too", SRC_CARRIER),
    "ferulate": ("ferulic acid ester; ferulate anion", SRC_CARRIER),
    "coumarate": ("p-coumaric acid ester; p-coumarate anion", SRC_CARRIER),
}

# ---------------------------------------------------------------------------------------------
# Status. Kept apart from the definitions so it is easy to keep current.
# ---------------------------------------------------------------------------------------------
# Non-dictionary features that were built, measured on the sample and dropped; the reason is the note.
DROPPED = {
    "qc_iso_m1_n": "Dropped: a support count, not chemistry. No association with any truth group "
                   "(AUC 0.50-0.52) and F1 already reports precursor survival.",
    "qc_iso_c_est": "Dropped: the transmission correction from fragment satellites made the carbon "
                    "estimate worse (median relative error 0.45 against 0.20 for the plain ratio on the "
                    "same molecules) and covers 10-30% of molecules.",
    "qc_chain_sugar_n": "Dropped as redundant: absolute Spearman 0.9997 with qc_chain_sugar_mass, which "
                        "carries the residue identities as well as their number.",
    "qc_chain_sugar_rad_ratio": "Dropped: the positional claim could not be supported. Flavonol "
                                "3-O-glycosides did not show a higher ratio than other flavonoid "
                                "glycosides (3 sample and 8 library molecules; library means 0.05 "
                                "against 0.16), and only 7-11% of molecules have a value.",
    "qc_ev_peptide": "Dropped: residue-mass differences are common between fragments of any amide. At "
                     ">= 2 residues it fires for 68 sample molecules of which 2 are peptides (library "
                     "check: about 1,400 fires for 37 peptides, precision under 0.02).",
    "qc_ev_aromatic": "Dropped: weak (AUC 0.65 for an aromatic ring whose base rate is already 0.67); "
                      "the single ions C7H7+ and C6H5+ have lift 1.0-1.2.",
    "qc_md_rmd_low_minus_high": "Dropped: no association found (AUC 0.41-0.58 against sugar, steroid, "
                                "aromatic ring, alkyl chain, nitrogen; |Spearman| < 0.14 with H/C, O/C).",
    "qc_sf_explained_share": "Dropped: does not find halogens (AUC 0.50 for Cl/Br, 0.34 for F); CHNOPS "
                             "formulas explain almost every peak at a 3 mDa window.",
    "qc_sf_min_c": "Dropped: a carbon floor from a fragment is implied by the fragment's mass and adds "
                   "nothing a candidate filter needs (never violated, Spearman 0.41 with the C count).",
    "qc_add_counterion": "Dropped: no convincing association (best AUC 0.62, with carboxylic acids, on "
                         "101 molecules).",
    "qc_ce_first_loss_ev": "Dropped: no association with any group tested (AUC 0.44-0.52 on 172 "
                           "molecules); F1 owns the generic breakdown curve.",
}
# Hand-written notes that the measured numbers do not make obvious.
NOTES = {
    "qc_nl_hexnac": "No N-acetylhexosamine in the sample or the library check, so every fire there is a "
                    "coincidence; all of training holds 43 carriers with usable spectra, none on timsTOF.",
    "qc_nl_malonyl": "No carrier in the sample, 2 in the library check (neither fired). Malonyl "
                     "half-esters lose CO2 first as often as the whole C3H2O3 unit.",
    "qc_nl_feruloyl": "No feruloyl ester in the sample; library 3 of 6 carriers at precision 0.03. "
                      "qc_ion_feruloyl_acylium finds three times as many carriers.",
    "qc_nl_so3": "No sulfate ester or sulfonic acid in the sample; never fires there. On real sulfate "
                 "esters a strength of 0.3 or more was reached by 70 carriers and by no control.",
    "qc_nl_h2so4": "No sulfate ester in the sample or the library check; never fires on the sample.",
    "qc_nl_c3h9n": "No sample fire and one library fire carries a trimethylammonium group. With real "
                   "carriers it works at high strength only: 34 carriers against 2 controls at 0.3 or more.",
    "qc_nl_c5h8": "No sample fire is prenylated (6 carriers); library check 7 of 17 at precision 0.08. "
                  "The sample was too small to judge: see the carrier numbers.",
    "qc_nl_pentose": "Low precision on the sample: C5H8O4 is a frequent coincidental difference (one "
                     "sample fire is a pentoside). True fires are strong (median strength 1.0 against "
                     "0.28 for coincidences on the carrier set).",
    "qc_nl_c4h8o4": "Fires for many oxygen-rich molecules on its own; use qc_ev_c_glycoside (both "
                    "cross-ring losses) for C-glycosides.",
    "qc_nl_c3h6o3": "Fires for many oxygen-rich molecules on its own; use qc_ev_c_glycoside.",
    "qc_nl_c5h8o2": "Second batch. No carrier in the sample; added on the library check alone "
                    "(4 of 4 tigloyl-type esters).",
    "qc_ion_benzoyl_c7h5o": "Second batch, added on the library check (it finds 9 in 10 "
                            "unsubstituted benzoyl carriers); fires for 8% of all structures.",
    "qc_ion_hso4": "Resolved 2026-10-09. The fires on sulfur-free structures are background bisulfate in "
                   "non-timsTOF library records, not fragments: among sulfur-free pseudo-molecules with a "
                   "negative spectrum it fired for 75 of 185 from 'ESI-QFT' records (MoNA, RIKEN; a peak at "
                   "m/z 96.9588-96.9590 whatever the compound, up to base-peak intensity, with SO3.- "
                   "beside it), 20 of 934 Orbitrap, 10 of 186 LC-ESI-QTOF and 0 of 693 timsTOF. No "
                   "sulfate ester in the sample, where it never fires.",
    "qc_ion_so3_rad": "No sulfate ester in the sample; never fires there. Shares the bisulfate background "
                      "of qc_ion_hso4 in non-timsTOF records (73 of 185 sulfur-free 'ESI-QFT' "
                      "pseudo-molecules, 0 of 693 timsTOF).",
    "qc_ion_hexnac_oxonium": "No N-acetylhexosamine in the sample or the library check.",
    "qc_ion_glucuronate_c6h7o6": "One glucuronide in the sample and one in the library check, neither fired.",
    "qc_ion_feruloyl_acylium": "Third batch. No feruloyl ester in the sample: its sample fires are coincidences.",
    "qc_ion_coumaroyl_acylium": "Third batch. C9H7O2+ is also protonated coumarin, hence the sample fire rate.",
    "qc_ion_ferulate": "Third batch. No feruloyl ester in the sample.",
    "qc_ion_coumarate": "Third batch.",
    "qc_ion_hydroxybenzyl": "Weak: C7H7O+ is a common fragment of many aromatic ethers and phenols "
                            "(library lift 1.9).",
    "qc_ion_indole_c9h8n": "Weak: C9H8N+ also arises from quinolines and other N-aromatics.",
    "qc_ion_phosphocholine": "C12H10NO+ (184.0757) lies 2.4 mDa away and passes the window; one "
                             "carrier in the sample.",
    "qc_ion_quinate_h2o": "Spearman 1.0 with qc_ion_quinate on the sample is two shared molecules; "
                          "the two ions separate 5- from 4-acyl quinic acids.",
    "qc_chain_h2o_n": "Spearman 0.98 with qc_nl_h2o comes from the shared zeros; among the 122 sample "
                      "molecules with a water loss it separates 86 single from 36 repeated losses.",
    "qc_iso_m1_ratio": "Sample: Spearman 0.60 with the theoretical ratio of the label formula; "
                       "measured/theoretical 0.88 median (quartiles 0.70, 1.07); carbon count from "
                       "ratio/0.0108 has median relative error 0.21. The participant figure of 41% "
                       "usable molecules is 90% here.",
    "qc_sf_min_n": "The floor exceeded the true N count in 10 of 390 sample molecules (7 of them "
                   "contain F, Cl or Br, which the enumeration does not include).",
    "qc_sf_min_o": "The floor exceeded the true O count in 4 of 390 sample molecules.",
    "qc_md_rmd_wmean": "Sample: Spearman +0.64 with the H/C ratio of the label formula; AUC 0.83 for "
                       "steroids.",
    "qc_add_deadduct": "Sample (69 molecules): AUC 0.66 for nitrogen, 0.37 for glycosides (they "
                       "rarely give the protonated molecule).",
    "qc_add_na_retained": "Sample (56 molecules): Spearman +0.31 with O/C; AUC 0.72 for glycosides "
                          "(5 carriers).",
    "qc_ce_h2o_low_minus_high": "Sample (199 molecules): AUC 0.67 for an aliphatic hydroxyl, 0.74 for "
                                "steroids; Spearman +0.24 with the hydroxyl count.",
    "qc_pair_dict_share": "Sample: AUC 0.80 for glycosides and 0.24 for nitrogen (N-heteroaromatics "
                          "link up least); Spearman +0.36 with O/C.",
    "qc_pair_n_losses": "Sample: Spearman +0.35 with the number of O-functional groups; Spearman 0.41 "
                        "with qc_pair_dict_share.",
}
RANKER_MIN_RATE, RANKER_MIN_FIRE = 0.02, 6
# Carrier-set clause of the rule (added 2026-10-09). timsTOF carriers decide when there are at
# least CARRIER_MIN_N_TIMS of them; otherwise the other high-resolution instruments decide, at a
# higher lift because cross-instrument evidence is weaker.
# Caveat, measured 2026-10-10 (validation_sample_sources.csv, python -m features.f2_qc.validate_carriers
# --sample-sources): the lifts are against random training structures, which on timsTOF are almost all
# Enveda-180 compounds. On the 200 natural-product sample molecules the 11 detectors this clause promotes
# fire for 2.8% to 12.1% of the molecules WITHOUT the group (0.0% to 2.5% on the Enveda-180 half), so
# against natural products their likelihood ratio is 5 to 31 (carrier-set recall over that rate), not the
# 16 to 57 of the carrier table. Still above the rule's lift of 3; stated so that nobody reads the carrier
# lifts as precision on the hidden test.
CARRIER_MIN_TP, CARRIER_MIN_N_TIMS = 10, 20
CARRIER_MIN_LIFT = {"tims": 3.0, "hr": 10.0}
# Orchestrator decision, 2026-10-11: the clause is measured and recorded but does not promote. The 11
# detectors it would promote fire for 8 to 27 sample molecules each with 0 to 2 true positives there,
# their carrier evidence is from other instruments, and the candidate counts they would need to interact
# with (cs_n_malonyl_ester and the like) are interface columns, so a ranker could not use them directly.
# They keep working through F4's agreement scores. Set this to True to restore the promotion.
CARRIER_CLAUSE_PROMOTES = False
# Columns added after the first pass. A new column becomes a ranker feature only on signal of its own on
# the sample (the original rule); the carrier set alone keeps it an interface column for F4. On the
# sample the third batch has none: no feruloyl ester there, and coumaroyl ions 2 and 1 true positives.
NEEDS_SAMPLE_SIGNAL = ("qc_ion_feruloyl_acylium", "qc_ion_coumaroyl_acylium", "qc_ion_ferulate", "qc_ion_coumarate")


def _real(n_tp: int, prec: float, base: float, lift: float, min_tp: int) -> bool:
    """Lift of at least 2, or (for a common group, where lift cannot reach 2) precision 0.25 above base."""
    return n_tp >= min_tp and (lift >= 2.0 or prec - base >= 0.25)


def _carrier_strong(c: dict) -> bool:
    """At least 10 true positives among real carriers at a real lift (see CARRIER_MIN_LIFT)."""
    tims, hr = (c or {}).get("tims"), (c or {}).get("hr")
    if tims and tims.get("n_car", 0) >= CARRIER_MIN_N_TIMS:
        return tims.get("n_tp", 0) >= CARRIER_MIN_TP and (tims.get("lift") or 0.0) >= CARRIER_MIN_LIFT["tims"]
    return bool(hr) and hr.get("n_tp", 0) >= CARRIER_MIN_TP and (hr.get("lift") or 0.0) >= CARRIER_MIN_LIFT["hr"]


def _stands_alone(m: dict, carriers: dict | None = None) -> bool:
    """Charter rule for a dictionary column: it fires often enough and its validation lift is real.

    Often enough: in at least 2% of the sample molecules that could show it (n_fire / n_obs), and
    at least 6 molecules. Real: at least 3 true positives on the sample with lift >= 2 (or
    precision 0.25 above the base rate). Where the library check has at least 20 carriers it must
    agree (lift >= 2 or the same precision margin), and it can carry a detector whose sample
    carriers are too few when it has at least 10 true positives at lift >= 3.

    Where the library check also has fewer than 20 carriers (the chemistries the sample lacks), the
    carrier set drawn from all training structures can carry the detector: at least 10 true
    positives at lift >= 3 on timsTOF when timsTOF has 20 or more carriers, else at lift >= 10 on
    the other high-resolution instruments. It never overrides a library check that could judge.
    """
    if not m or m.get("n_fire", 0) < max(RANKER_MIN_FIRE, RANKER_MIN_RATE * m.get("n_obs", 0)):
        return False
    sample_ok = _real(m.get("n_tp", 0), m.get("prec", 0.0), m.get("base", 0.0), m.get("lift", 0.0), 3)
    if m.get("lib_n_pos", 0) >= 20:
        lib_ok = _real(m.get("lib_n_tp", 0), m.get("lib_prec", 0.0), m.get("lib_base", 0.0),
                       m.get("lib_lift", 0.0), 3)
        strong = m.get("lib_n_tp", 0) >= 10 and m.get("lib_lift", 0.0) >= 3.0
        return (sample_ok and lib_ok) or strong
    return sample_ok or (CARRIER_CLAUSE_PROMOTES and _carrier_strong(carriers))


def _status(name: str, dictionary: bool) -> str:
    if name in DROPPED:
        return "dropped"
    if name not in MEASURED:
        return "implemented"          # no validation run on disk yet
    carriers = None if name in NEEDS_SAMPLE_SIGNAL else CARRIERS.get(name)
    if dictionary and not _stands_alone(MEASURED[name], carriers):
        return "interface"
    return "verified_local"


def _carrier_note(name: str) -> str:
    """One sentence per instrument class from the carrier set; empty when the detector is not in it."""
    c = CARRIERS.get(name)
    if not c:
        return ""
    label = {"tims": "timsTOF", "hr": "other high-resolution instruments"}
    parts = []
    for cls in ("tims", "hr"):
        d = c.get(cls)
        if not d:
            continue
        controls = f"{d['n_fp']} of {d['n_ctl']} non-carrier controls fire"
        if d["n_car"] == 0:
            parts.append(f"{label[cls]}: no carrier with usable spectra in all of training; {controls}")
        elif d["n_car"] < 10:
            parts.append(f"{label[cls]}: {d['n_car']} carriers with usable spectra in all of training, "
                         f"{d['n_tp']} fire (too few to judge); {controls}")
        else:
            text = f"{label[cls]}: {d['n_tp']} of {d['n_car']} carriers fire, {controls}"
            if d.get("prec") is not None and d.get("lift") is not None:
                text += f"; precision {d['prec']:.3f} at the class base rate {100 * d['base']:.2g}% (lift {d['lift']:.1f})"
            parts.append(text)
    group = (c.get("hr") or c.get("tims"))["group"]
    return (f"Real carriers of {group} from all training structures (case-control, seed 20261010): "
            + ". ".join(parts) + ".")


def _measured_note(name: str) -> str:
    m = MEASURED.get(name)
    if not m:
        return ""
    parts = [f"Sample: coverage {m['coverage']:.2f}, fires in {m['n_fire']} of {m['n_obs']}"]
    if m.get("group"):
        parts[0] += (f"; P({m['group']}|fire) {m['prec']:.2f} against base {m['base']:.3f} (lift "
                     f"{m['lift']:.1f}, {m['n_tp']} of {m['n_pos']} carriers, AUC {m['auc']:.2f})")
        if "lib_n_fire" in m:
            parts.append(f"Library check: {m['lib_n_tp']} true of {m['lib_n_fire']} fires, "
                         f"{m['lib_n_pos']} carriers, precision {m['lib_prec']:.2f}, lift {m['lib_lift']:.1f}")
    return ". ".join(parts) + "."


def _spec(name, group, definition, example, rationale, source, missing, norm, *, inputs=_PEAKS,
          preset="f01", cost="low", dictionary=False) -> FeatureSpec:
    notes = " ".join(x for x in (DROPPED.get(name, ""), NOTES.get(name, ""), _measured_note(name),
                                 _carrier_note(name) if dictionary else "") if x)
    return FeatureSpec(name=name, family=FAMILY, group=group, definition=definition, example=example,
                       rationale=rationale, source=source, inputs=inputs, missing=missing, norm=norm,
                       preset=preset, cost=cost, status=_status(name, dictionary), notes=notes)


def _loss_spec(lid: str) -> FeatureSpec:
    formula = vocab.NEUTRAL_LOSSES[lid]
    mass = chem.formula_mass(formula)
    what, src = LOSS_INFO[lid]
    return _spec(
        f"qc_nl_{lid}", "neutral_loss",
        f"Strength that the neutral loss {formula} ({mass:.4f} Da) is observed from an anchor. Per "
        f"spectrum: the largest base-peak-relative intensity in the detector view within window(t) of "
        f"t = anchor - {mass:.4f}, maximised over anchors; the adduct's own leaving group is not "
        f"counted from the precursor anchor. Pooled: sqrt of the maximum over the molecule's spectra.",
        f"[M+H]+ precursor 465.1028; a peak at {465.1028 - mass:.4f} with relative intensity 0.40 "
        f"gives sqrt(0.40) = 0.63; no peak there gives 0.",
        f"Indicates: {what}. F4 scores it against the matching substructure counts of a candidate, "
        f"which separates isomers that differ in that group.",
        src, "NaN when anchor - loss is below m/z 40 for every spectrum (the loss cannot be shown) "
        "or the molecule has no usable spectrum; 0 means looked and absent.",
        "[0, 1], sqrt of relative intensity", dictionary=True)


def _ion_spec(iid: str) -> FeatureSpec:
    formula, pol = vocab.DIAGNOSTIC_IONS[iid]
    sign = 1 if pol == "+" else -1
    mz = chem.formula_mass(formula) - sign * chem.ELECTRON
    what, src = ION_INFO[iid]
    mode = "positive" if sign > 0 else "negative"
    return _spec(
        f"qc_ion_{iid}", "diagnostic_ion",
        f"Strength of the diagnostic ion {formula}{pol} (m/z {mz:.4f}). Per {mode}-mode spectrum: the "
        f"largest base-peak-relative intensity in the detector view within window({mz:.4f}); only "
        f"spectra whose precursor is at least 1.5 Da above the ion count. Pooled: sqrt of the maximum "
        f"over those spectra.",
        f"A {mode}-mode spectrum with a peak at {mz + 0.0006:.4f} of relative intensity 0.09 gives "
        f"sqrt(0.09) = 0.30.",
        f"Indicates: {what}. F4 scores it against the matching substructure of a candidate.",
        src, f"NaN when the molecule has no {mode}-mode spectrum with precursor m/z above "
        f"{mz + 1.5:.1f}; 0 means looked and absent.",
        "[0, 1], sqrt of relative intensity", dictionary=True)


_SF_COMMON = ("the 8 most intense detector-view fragments between 50 and min(300, precursor - 1.5) Da, "
              "each decomposed into ion formulas C0-25 H N0-6 O0-12 P0-1 S0-2 within window (one Na or K "
              "allowed in [M+Na]+ / [M+K]+ spectra; H <= 2C+N+P+2+charge, -0.5 <= RDBE <= 0.75C+N+2.5, "
              "N <= 1.3C+2, O <= 1.2C+2+4(S+P))")

_OTHER = [
    # ---- isotope ---------------------------------------------------------------------------
    _spec("qc_iso_m1_ratio", "isotope",
          "Measured (M+1)/M intensity ratio at the precursor ion. Per spectrum, in the 'raw' preset: M "
          "is the most intense peak within window(precursor_mz) of precursor_mz and must reach 2% of "
          "the base peak and 500 raw counts; M+1 is the most intense peak within max(window, 4 mDa) of "
          "M + 1.00335; ratio = I(M+1)/I(M), 0 when no M+1 peak. A ratio above 1.5 x 0.0009 x m/z + "
          "0.05 is discarded as interference. Pooled: maximum over the molecule's usable spectra of "
          "any adduct (isolation can only remove M+1).",
          "Precursor 449.1078 at 0.60, peak at 450.1112 at 0.12: ratio 0.20 (theory for C21H20O11 "
          "is 0.234; the quadrupole passed 85% of M+1).",
          "(M+1)/M is about 1.08% per carbon, so it bounds the carbon count and separates formulas "
          "of equal mass. Quadrupole isolation transmits M+1 only partly, so the measured ratio is the "
          "natural one scaled by a factor that is mostly below 1.",
          "own; isotope abundances from features.common.chem",
          "NaN when no spectrum has a usable monoisotopic precursor peak.", "ratio, >= 0",
          preset="raw"),
    _spec("qc_iso_m2_ratio", "isotope",
          "Measured heavy-isotope (M+2)/M ratio at the precursor ion. Same M as qc_iso_m1_ratio; M+2 "
          "is the most intense 'raw' peak between M + 1.9958 - window and M + 1.9980 + window (34S "
          "+1.99580, 37Cl +1.99705, 81Br +1.99795). Only positive-mode spectra other than [M+K]+ "
          "count: negative-mode isolation never passed M+2, and 41K sits in the window. Peaks above "
          "precursor + 2.0 Da do not survive the organizers' cleaning, so 13C2 (+2.00671) and 18O "
          "(+2.00425) are excluded by construction. Pooled: maximum over the eligible spectra.",
          "[M+H]+ 285.0790 at 1.0 and a peak at 287.0762 at 0.21: ratio 0.21 (one chlorine is 0.32 "
          "before isolation losses).",
          "Chlorine (0.320 per atom) and bromine (0.973) give an M+2 peak 1.997 Da above M that "
          "carbon cannot produce; sulfur adds 0.045. Compare with 0.320 nCl + 0.973 nBr + 0.045 nS "
          "of a candidate. A value >= 0.15 all but proves Cl or Br; 0 is weak evidence against, "
          "because only about 30% of positive spectra transmit M+2.",
          "own; isotope abundances from features.common.chem",
          "NaN when no positive-mode spectrum (excluding [M+K]+) has a usable monoisotopic precursor "
          "peak: the M+2 position could not have been transmitted.", "ratio, >= 0", preset="raw"),
    _spec("qc_iso_m1_n", "isotope",
          "Number of the molecule's spectra in which qc_iso_m1_ratio was measurable (usable M peak).",
          "Five spectra, precursor visible above the floors in two: 2.",
          "States how well supported the isotope ratios are.",
          "own", "0 when none.", "count, 0..16", preset="raw"),
    _spec("qc_iso_c_est", "isotope",
          "Transmission-corrected carbon count. T = median over fragment peaks with a unique CHNOPS "
          "sub-formula (m/z <= 200, >= 10% of base peak) of [I(f+1.00335)/I(f)] / [theoretical M+1 "
          "ratio of that formula]; estimate = (M+1)/M at the precursor / (0.010816 x T), median over "
          "spectra where both are measurable.",
          "Fragment C7H7O+ at 107.0491 shows a satellite ratio 0.060 against 0.0765 expected: T = "
          "0.78; precursor ratio 0.20 gives 0.20 / (0.010816 x 0.78) = 23.7 carbons.",
          "The fragment satellites see the same isolation transmission as the precursor, so their "
          "known formulas could calibrate it.",
          "own", "NaN when T or the precursor ratio cannot be measured.", "carbon atoms, clipped 0..100",
          preset="raw", cost="med"),
    _spec("qc_iso_frag_m2", "isotope",
          "Fragment-level A+2 doublets. Per spectrum: among detector-view fragments >= 10% of base "
          "peak (at most 8, below precursor - 1.5 Da), the intensity-weighted share that have a 'raw' "
          "partner between +1.9958 - window and +1.9980 + window with ratio partner/fragment >= 0.15 "
          "(above what two sulfurs give, below one chlorine); a partner is not counted as a fragment "
          "of its own. Pooled: maximum over spectra.",
          "Fragments 139.0058 (1.0, partner 141.0029 at 0.25) and 111.0440 (0.5, no partner): share "
          "1.0 / 1.5 = 0.67.",
          "A chlorine or bromine retained on a fragment repeats the A+2 doublet there; carbon-only "
          "fragments cannot. Works when the precursor did not survive, and the share says how much "
          "of the fragment intensity keeps the halogen.",
          "own", "NaN when no spectrum has a fragment >= 10% below the precursor.", "[0, 1]",
          preset="f01 + raw"),
    # ---- chains ----------------------------------------------------------------------------
    _spec("qc_chain_h2o_n", "chain",
          "Number of consecutive water losses. Per spectrum and anchor: the largest k such that a "
          "detector-view peak exists within window of anchor - j x 18.0106 for every j = 1..k "
          "(k <= 6). Pooled: maximum over spectra and anchors.",
          "Precursor 391.2843 with peaks at 373.2737, 355.2632 and 337.2526: 3.",
          "Each aliphatic hydroxyl can leave as water; polyols and steroids show runs of two or "
          "more, phenols and acids at most one.",
          SRC_SIRIUS, "NaN when no usable spectrum.", "count, 0..6"),
    _spec("qc_chain_co_n", "chain",
          "Longest run of successive CO losses. Per spectrum: starting from each anchor and each of "
          "the six strongest detector-view fragments (>= 10% of base peak), the largest k such that "
          "peaks exist at start - j x 27.9949 for every j = 1..k (k <= 4). Pooled: maximum.",
          "Fragment 153.0182 with peaks at 125.0233 and 97.0284: 2.",
          "Phenols, chromones, coumarins and other oxygenated aromatic rings expel CO repeatedly; "
          "aliphatic skeletons do not.",
          SRC_TEXT, "NaN when no usable spectrum.", "count, 0..4"),
    _spec("qc_chain_sugar_n", "chain",
          "Number of sugar residues in the chain measured by qc_chain_sugar_mass.",
          "[M+H]+ 611.1607 with 465.1028 (-146.0579) and 303.0499 (-146.0579-162.0528): 2.",
          "Counts the glycosidic units the spectrum shows leaving one after another.",
          SRC_FLAV, "NaN when no usable spectrum; 0 when no residue loss is seen.", "count, 0..4"),
    _spec("qc_chain_sugar_mass", "chain",
          "Total mass in Da of the sugar residues lost in sequence from an anchor. Residues: hexose "
          "162.0528, deoxyhexose 146.0579, pentose 132.0423, hexuronic acid 176.0321. Depth-first "
          "search to depth 4 in the detector view; a step is accepted when its product reaches 3% of "
          "the base peak within window; the deepest chain wins (ties: the more intense final "
          "product); a one-residue chain counts only if its product reaches 10%. Pooled: the chain of "
          "the spectrum with the deepest chain.",
          "[M+H]+ 611.1607 with 465.1028 (-146.0579, 20%) and 303.0499 (-162.0528 more, 100%): "
          "146.0579 + 162.0528 = 308.11.",
          "States how much glycan the spectrum shows leaving and which residues (146 + 162 against "
          "162 + 162); the aglycone ion is the anchor minus this value. A candidate must carry that "
          "glycan, which separates isomers with different sugar loads on the same aglycone formula.",
          SRC_FLAV, "NaN when no usable spectrum; 0 when no chain is found.", "Da, 0..710"),
    _spec("qc_chain_sugar_rad_ratio", "chain",
          "Radical-aglycone ratio of the first sugar loss: I(Y - H radical) / (I(Y - H radical) + "
          "I(Y)) for the first product Y of the chain above, peaks read before 13C removal.",
          "[M-H]- 463.0882: Y0- 301.0354 at 0.50 and the radical 300.0276 at 1.0: 0.67.",
          "Literature: flavonoid 3-O-glycosides give a strong radical aglycone ion in negative mode.",
          SRC_FLAV, "NaN when no sugar residue loss is seen.", "[0, 1]"),
    _spec("qc_chain_ch2_ladder", "chain",
          "Longest CH2 ladder. Per spectrum: the largest number of detector-view peaks forming a run "
          "with consecutive spacing 14.0157 within window (capped at 12). Pooled: maximum.",
          "Peaks 57.0699, 71.0855, 85.1012, 99.1168: 4.",
          "Homologous hydrocarbon fragment series. Planned as a marker of linear alkyl chains, but on "
          "the data it marks polycyclic terpenoid and steroid skeletons (AUC 0.95 sample, 0.82 "
          "library) and not alkyl chains (AUC 0.50 for eight CH2 in a row, 66 library structures); "
          "kept under the meaning the data support. Spearman with qc_ev_terpenoid 0.58 on the sample, "
          "0.35 in the library check.",
          SRC_TEXT, "NaN when no usable spectrum.", "count, 1..12"),
    # ---- element and class evidence ----------------------------------------------------------
    _spec("qc_ev_nitrogen", "evidence",
          "Bounded nitrogen evidence = 1 - (1 - a)(1 - b)(1 - c)(1 - d): a = largest strength among "
          "the N-containing losses (nh3, ch5n, c2h7n, c3h9n, hcn, ch3no); b = largest strength among "
          "the N-containing ions (hexnac_oxonium, phosphocholine, indole_c10h10n, indole_c9h8n, "
          "piperidine_c5h10n, tropane_c8h14n, isoquinoline_c11h14no2, adenine, guanine); c = "
          "qc_md_even_share; d = qc_sf_need_n_share (NaN terms count as 0).",
          "NH3 loss at strength 0.5, no N ion, even-m/z share 0.4, N-requiring share 0.3: "
          "1 - 0.5 x 1 x 0.6 x 0.7 = 0.79.",
          "Four independent readings of nitrogen: amine-type losses, N-heterocycle reporter ions, "
          "the nitrogen rule on fragments and exact-mass formulas that cannot do without N.",
          "own", "NaN when no usable spectrum.", "[0, 1]", cost="med"),
    _spec("qc_ev_sulfur", "evidence",
          "Bounded sulfur evidence = largest strength among the S-containing losses (h2s, ch4s, so2, "
          "so3, h2so4) and S-containing ions (hso4, so3_rad).",
          "SO2 loss at strength 0.45 and nothing else: 0.45.",
          "Sulfur leaves as a small number of characteristic neutrals and anions; any one of them "
          "establishes sulfur. High precision, low recall: ring sulfur (thiophene, thiazole) gives "
          "none of them.",
          "own", "NaN when every component is NaN.", "[0, 1]"),
    _spec("qc_ev_phosphorus", "evidence",
          "Bounded phosphorus evidence = largest strength among hpo3, h3po4 losses and po3, h2po4, "
          "phosphocholine ions.",
          "H2PO4- at relative intensity 0.25: 0.50.",
          "Phosphate esters fragment to a few reporter ions and neutrals.",
          "own", "NaN when every component is NaN.", "[0, 1]"),
    _spec("qc_ev_halogen", "evidence",
          "Bounded Cl/Br/I evidence = max(strength of hcl, hbr losses; strength of bromide, iodide "
          "ions; clip((qc_iso_m2_ratio - 0.10) / 0.15, 0, 1); qc_iso_frag_m2). The isotope term is 0 "
          "up to a ratio of 0.10 (two sulfurs reach 0.09) and 1 from 0.25. HF is left out (fluorine "
          "has no isotope signature; see qc_nl_hf).",
          "Precursor M+2 ratio 0.21 and no halide ion: (0.21 - 0.10) / 0.15 = 0.73.",
          "Chlorine and bromine are the only common elements with a strong A+2 isotope, and they "
          "leave as HX or X-; combining the readings covers negative mode (halide ion) and spectra "
          "where the precursor did not survive (fragment doublets).",
          "own", "NaN when every component is NaN.", "[0, 1]", preset="f01 + raw"),
    _spec("qc_ev_glycoside", "evidence",
          "Bounded O-glycoside evidence = 1 - (1 - L)(1 - 0.7 I): L = largest strength among the "
          "glycosidic losses (hexose, hexose_h2o, deoxyhexose, pentose, hexuronic, hexnac, dihexose, "
          "hex_dhex); I = largest strength among the sugar ions (hex_oxonium, hex_oxonium_2h2o, "
          "sugar_c4h5o2, dhex_oxonium, dhex_oxonium_h2o, pent_oxonium, hexnac_oxonium, hex_c6h9o5, "
          "sugar_c5h5o3, glucuronate_c6h7o6).",
          "Hexose loss at 0.6 and 85.0284 at 0.3: 1 - 0.4 x 0.79 = 0.68.",
          "A sugar shows either as a neutral leaving the aglycone or as its own oxonium ion, "
          "depending on where the charge stays; either reading alone misses part of the glycosides.",
          "own", "NaN when no usable spectrum.", "[0, 1]"),
    _spec("qc_ev_c_glycoside", "evidence",
          "C-glycoside evidence = min(qc_nl_c4h8o4, qc_nl_c3h6o3): both cross-ring losses of a hexose "
          "(120.0423 and 90.0317) must be present from an anchor.",
          "Losses of 120.0423 at 0.5 and 90.0317 at 0.3: 0.3.",
          "A C-C glycosidic bond does not break, so the sugar ring is cut instead; requiring both "
          "cross-ring losses removes most coincidental single matches. Separates C-glycosides from "
          "their O-glycoside isomers.",
          SRC_CGLY, "NaN when either component is NaN.", "[0, 1]"),
    _spec("qc_ev_acyl", "evidence",
          "Bounded acyl evidence = largest strength among the acyl losses (c2h2o, c2h4o2, malonyl, "
          "caffeoyl, coumaroyl, feruloyl, galloyl) and acyl ions (caffeoyl_acylium, caffeate, gallate).",
          "Acetic acid loss at 0.55, ketene loss at 0.2: 0.55.",
          "Ester-bound acyl groups leave as the acid or the ketene, or keep the charge as an acylium "
          "or carboxylate ion.",
          "own", "NaN when every component is NaN.", "[0, 1]"),
    _spec("qc_ev_peptide", "evidence",
          "Peptide-like evidence = min(1, n / 3), n = number of distinct amino-acid residue masses "
          "found as a difference between two of the ten strongest detector-view peaks (anchors "
          "included) within window, in any spectrum.",
          "Differences of 113.0841, 97.0528 and 147.0684 between strong peaks: 1.",
          "Backbone cleavage of amide-linked residues spaces fragments by residue masses.",
          SRC_TEXT, "NaN when no usable spectrum.", "[0, 1]"),
    _spec("qc_ev_terpenoid", "evidence",
          "Hydrocarbon-series share. Per positive-mode spectrum: summed detector-view intensity of the "
          "ions C4H7 55.0542, C5H7 67.0542, C5H9 69.0699, C6H9 81.0699, C7H9 93.0699, C7H11 95.0855, "
          "C8H11 107.0855, C8H13 109.1012, C9H13 121.1012, C9H15 123.1168, C10H15 135.1168 (each "
          "within window), divided by the summed intensity of all fragments below 140 Da. Pooled: "
          "mean over independent positive spectra with at least three fragments below 140 Da.",
          "Fragments below 140 Da sum to 2.4, of which the series holds 1.5: 0.63.",
          "Alicyclic terpenoid and steroid skeletons break down to unsaturated hydrocarbon cations "
          "without heteroatoms; aromatic and heteroatom-rich molecules give other low-mass ions.",
          SRC_TEXT, "NaN when no positive-mode spectrum qualifies.", "[0, 1]"),
    _spec("qc_ev_aromatic", "evidence",
          "Aromatic low-mass series share: as qc_ev_terpenoid but for C5H5 65.0386, C6H5 77.0386, "
          "C7H7 91.0542, C8H7 103.0542, C9H7 115.0542 and C10H8 128.0621.",
          "Fragments below 140 Da sum to 1.8, of which the series holds 0.9: 0.50.",
          "Phenyl, benzyl and fused aromatic systems end in this hydrocarbon cation series.",
          SRC_TEXT, "NaN when no positive-mode spectrum qualifies.", "[0, 1]"),
    # ---- mass defect -------------------------------------------------------------------------
    _spec("qc_md_rmd_wmean", "mass_defect",
          "Intensity-weighted mean relative mass defect of fragments: (m/z - round(m/z)) / m/z x 1e6 "
          "over detector-view peaks between 50 Da and the lowest anchor - 1.5 Da, weights = relative "
          "intensity; mean over independent spectra.",
          "Peaks 163.0601 (1.0) and 85.0284 (0.5): (369 x 1.0 + 334 x 0.5) / 1.5 = 357 ppm.",
          "Hydrogen raises the mass defect (+7.8 mDa each), oxygen and halogens lower it; alkyl-rich "
          "fragments sit near 800-1000 ppm, oxygenated aromatics near 100-300 ppm.",
          "own; relative mass defect as used in mass-defect filtering",
          "NaN when no spectrum has such peaks.", "ppm, about -500..1200"),
    _spec("qc_md_rmd_low_minus_high", "mass_defect",
          "Weighted mean relative mass defect of fragments below half the precursor m/z minus that of "
          "fragments above it; mean over independent spectra where both halves hold a peak.",
          "Low half 369 ppm, high half 192 ppm: +177 ppm.",
          "Whether the small fragments are richer in hydrogen than the large ones.",
          "own", "NaN when no spectrum has peaks in both halves.", "ppm"),
    _spec("qc_md_neg_share", "mass_defect",
          "Intensity share of detector-view fragments (50 Da to min(400, lowest anchor - 1.5)) whose "
          "mass defect m/z - round(m/z) is below -0.002; mean over independent spectra.",
          "Peaks 96.9601 (0.8) and 150.0500 (1.2): 0.8 / 2.0 = 0.40.",
          "A CHNO ion of that size has a positive defect unless it is very oxygen-rich; a negative "
          "defect points to S, P, Cl, Br or I.",
          "own", "NaN when no spectrum has such peaks.", "[0, 1]"),
    _spec("qc_md_even_share", "mass_defect",
          "Intensity share of detector-view fragments (50 Da to min(800, lowest anchor - 1.5)) at even "
          "nominal m/z, nominal = round(m/z x (1 - 0.00055)); mean over independent spectra.",
          "Fragments 144.0808 (1.0), 130.0651 (0.6), 115.0542 (0.4): 1.6 / 2.0 = 0.80.",
          "Nitrogen rule on fragments: a closed-shell CHNO ion has even nominal m/z exactly when it "
          "holds an odd number of nitrogens; radical ions are the exception.",
          "own", "NaN when no spectrum has such peaks.", "[0, 1]"),
    # ---- candidate-free sub-formula decomposition ----------------------------------------------
    _spec("qc_sf_explained_share", "subformula",
          f"Intensity share of the strongest fragments with at least one formula. Per spectrum: "
          f"{_SF_COMMON}; mean over independent spectra.",
          "Eight peaks, the unexplained one holding 10% of their intensity: 0.90.",
          "A strong fragment with no CHNOPS explanation would need another element.",
          "own; element-ratio limits after Kind & Fiehn, Seven Golden Rules, BMC Bioinformatics 2007 "
          "(CC BY 2.0)", "NaN when no spectrum has such peaks.", "[0, 1]", cost="med"),
    _spec("qc_sf_cho_share", "subformula",
          f"Intensity share of the strongest fragments that have a C, H, O-only explanation. Per "
          f"spectrum: {_SF_COMMON}; a radical (odd-electron) formula counts only with RDBE >= 4. "
          f"Mean over independent spectra.",
          "Peaks 163.0601 (C6H11O5+ fits) and 144.0808 (only C10H10N+ fits), equal intensity: 0.50.",
          "If every strong fragment has a CHO explanation the spectrum does not require nitrogen, "
          "sulfur or phosphorus; a low share shows how much of the intensity does. A fact about the "
          "formula established before any candidate is seen.",
          "own; element-ratio limits after Kind & Fiehn, Seven Golden Rules, BMC Bioinformatics 2007 "
          "(CC BY 2.0); bottom-up idea as in msbuddy (Apache-2.0), no code copied",
          "NaN when no spectrum has such peaks.", "[0, 1]", cost="med"),
    _spec("qc_sf_need_n_share", "subformula",
          f"Intensity share of the strongest fragments whose explanations all contain nitrogen. Per "
          f"spectrum: {_SF_COMMON}; a radical formula counts only with RDBE >= 4. Mean over "
          f"independent spectra.",
          "Peak 144.0808 (only C10H10N+ fits) holds 60% of the intensity: 0.60.",
          "Direct statement that the spectrum requires nitrogen, from exact mass alone.",
          "own; limits as for qc_sf_cho_share", "NaN when no spectrum has such peaks.", "[0, 1]",
          cost="med"),
    _spec("qc_sf_need_sp_share", "subformula",
          f"Intensity share of the strongest fragments whose explanations all contain sulfur or "
          f"phosphorus. Per spectrum: {_SF_COMMON}; a radical formula counts only with RDBE >= 4. "
          f"Mean over independent spectra.",
          "Peak 96.9601 (only HSO4- fits) holds 30% of the intensity: 0.30.",
          "States that the spectrum requires sulfur or phosphorus; reaches ring sulfur, which the "
          "loss-based qc_ev_sulfur misses.",
          "own; limits as for qc_sf_cho_share", "NaN when no spectrum has such peaks.", "[0, 1]",
          cost="med"),
    _spec("qc_sf_min_n", "subformula",
          f"Floor on the nitrogen count. Per spectrum: {_SF_COMMON}, every radical formula admitted "
          f"(the conservative choice); over fragments >= 10% of base peak and >= 3,000 raw counts, the "
          f"largest value of (smallest N count among that fragment's formulas). Pooled: maximum.",
          "84.0808 fits only C5H10N+ : floor 1.",
          "A fragment cannot hold more nitrogens than the molecule, so candidates with fewer are "
          "excluded by the spectrum itself.",
          "own; limits as for qc_sf_cho_share",
          "NaN when no spectrum has an explained fragment >= 10% and >= 3,000 counts.", "count, 0..6",
          cost="med"),
    _spec("qc_sf_min_o", "subformula",
          "Floor on the oxygen count, built like qc_sf_min_n with the smallest O count.",
          "96.9601 fits only HSO4-: floor 4.",
          "Floor on the number of oxygens in the molecule.",
          "own; limits as for qc_sf_cho_share",
          "NaN when no spectrum has an explained fragment >= 10% and >= 3,000 counts.", "count, 0..12",
          cost="med"),
    _spec("qc_sf_min_c", "subformula",
          "Floor on the carbon count, built like qc_sf_min_n with the smallest C count.",
          "84.0808 fits only C5H10N+: floor 5.",
          "Floor on the number of carbons in the molecule.",
          "own", "NaN when no spectrum has an explained fragment >= 10% and >= 3,000 counts.",
          "count, 0..25", cost="med"),
    # ---- adduct chemistry ----------------------------------------------------------------------
    _spec("qc_add_deadduct", "adduct",
          "Strength of the (de)protonated molecule in spectra of labile adducts: the detector-view "
          "peak at precursor - NH3 for [M+NH4]+, precursor - CH2O2 for [M+CH2O2-H]-, precursor - HCl "
          "for [M+Cl]-, within window; sqrt of the maximum over those spectra.",
          "[M+NH4]+ 482.1293 with 465.1028 at relative intensity 0.81: 0.90.",
          "Whether the adduct hands its proton over (or takes one) says how basic or acidic the "
          "molecule is: an ammonium adduct of a molecule without a basic site often fragments "
          "without ever showing [M+H]+.",
          "own", "NaN when the molecule has no spectrum of those three adducts.", "[0, 1]"),
    _spec("qc_add_counterion", "adduct",
          "Strength of the bare counter-ion in spectra of its adduct: Na+ 22.9892 in [M+Na]+, K+ "
          "38.9632 in [M+K]+, Cl- 34.9694 in [M+Cl]-, HCOO- 44.9982 in [M+CH2O2-H]-.",
          "[M+K]+ spectrum whose base peak is 38.9632: 1.0.",
          "A cation that leaves bare was weakly bound.",
          "own", "NaN when the molecule has no spectrum of those adducts.", "[0, 1]"),
    _spec("qc_add_na_retained", "adduct",
          "Sodium (potassium) retained on fragments. For each [M+Na]+ ([M+K]+) spectrum paired with "
          "each [M+H]+ spectrum of the same molecule: intensity share of the cation spectrum's "
          "detector-view fragments (60 Da to precursor - 1.5) that have a partner in the protonated "
          "spectrum at m/z - 21.98194 (- 37.95588) within window. Pooled: maximum over pairs.",
          "Sodiated fragments 325.0318 (1.0) and 185.0420 (0.5); the protonated spectrum has "
          "303.0499 only: 1.0 / 1.5 = 0.67.",
          "Reads two spectra of one molecule jointly: fragments that keep the cation contain the "
          "site that binds it, typically a sugar or polyether region.",
          "own", "NaN unless the molecule has both a cation-adduct and an [M+H]+ spectrum.", "[0, 1]"),
    # ---- energy behaviour ------------------------------------------------------------------------
    _spec("qc_ce_h2o_low_minus_high", "energy",
          "Energy behaviour of the water loss: sqrt intensity of the H2O loss from an anchor (as "
          "qc_nl_h2o, per spectrum) averaged over single-energy spectra at <= 25 eV minus its average "
          "over single-energy spectra at >= 50 eV.",
          "20 eV: 0.70; 60 eV: 0.10: +0.60.",
          "A hydroxyl that leaves at low energy is labile (tertiary, allylic, benzylic, or next to a "
          "charge site); water loss that appears only at high energy follows other bond breaks.",
          "own", "NaN unless the molecule has single-energy spectra in both ranges.", "[-1, 1]",
          inputs=_PEAKS_CE),
    _spec("qc_ce_first_loss_ev", "energy",
          "Lowest single collision energy (eV) at which any vocabulary neutral loss from an anchor "
          "reaches 5% of the base peak.",
          "Losses appear at 3% in the 20 eV spectrum and 30% in the 40 eV one: 40.",
          "Onset energy of the first recognisable loss.",
          "own", "NaN when the molecule has no single-energy spectrum or no loss reaches 5%.", "eV",
          inputs=_PEAKS_CE),
    # ---- pairwise differences ----------------------------------------------------------------------
    _spec("qc_pair_dict_share", "pair_difference",
          "Share of strong fragments connected by vocabulary losses. Per spectrum: among the ten most "
          "intense detector-view fragments below the lowest anchor - 1.5, the intensity share of those "
          "lying a vocabulary neutral-loss mass (within window) below an anchor or below a more "
          "massive fragment of the ten; mean over independent spectra.",
          "Fragments at precursor - 18.0106 (1.0), - 46.0055 (0.5) and one unrelated (0.5): 0.75.",
          "Spectra built from successive small-molecule eliminations (oxygen-functional-group rich) "
          "link up through common losses; N-heteroaromatic skeletons that break by ring cleavage do "
          "not.",
          SRC_SIRIUS, "NaN when no spectrum has a fragment below the anchors.", "[0, 1]"),
    _spec("qc_pair_n_losses", "pair_difference",
          "Number of distinct vocabulary neutral losses with pooled strength >= 0.2 (a product peak "
          ">= 4% of base peak from an anchor).",
          "H2O at 0.6, CO2 at 0.3, CH3 radical at 0.1: 2.",
          "Counts the different leaving groups the molecule offers; a candidate-free proxy for "
          "functional-group diversity.",
          "own", "NaN when no usable spectrum.", "count, 0..47"),
]

SPECS = ([_loss_spec(i) for i in vocab.NEUTRAL_LOSSES]
         + [_ion_spec(i) for i in vocab.DIAGNOSTIC_IONS]
         + _OTHER)
