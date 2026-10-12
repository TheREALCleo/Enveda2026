"""Shared vocabularies that cross family boundaries.

Two families describe the same chemistry from opposite sides: F2 detects
evidence in spectra (a 162.0528 loss), F3 counts substructures in candidates
(an O-hexoside), and F4 scores their agreement. These IDs are the contract
between them.

Ownership: F2 owns NEUTRAL_LOSSES and DIAGNOSTIC_IONS, F3 owns SUBSTRUCTURES,
F4 owns EVIDENCE_TO_SUBSTRUCTURE. An owner may append entries. Nobody renames
or removes an ID once another family reads it; log the change in CLAIMS.md.

The entries below are the orchestrator's seed list, not a finished set.
"""
from __future__ import annotations

# id -> neutral formula of the loss (mass comes from chem.formula_mass)
NEUTRAL_LOSSES = {
    "h2o": "H2O", "nh3": "H3N", "co": "CO", "co2": "CO2", "ch3_rad": "CH3",
    "ch4": "CH4", "ch2o": "CH2O", "ch4o": "CH4O", "ch2o2": "CH2O2",
    "c2h2o": "C2H2O", "c2h4o2": "C2H4O2", "c2h4": "C2H4", "c3h6": "C3H6",
    "c4h8": "C4H8", "c5h8": "C5H8", "hcn": "CHN", "ch5n": "CH5N",
    "c2h7n": "C2H7N", "c3h9n": "C3H9N", "h2s": "H2S", "ch4s": "CH4S",
    "so2": "O2S", "so3": "O3S", "h2so4": "H2O4S", "hpo3": "HO3P",
    "h3po4": "H3O4P", "hcl": "HCl", "hbr": "HBr", "hf": "HF",
    "hexose": "C6H10O5", "hexose_h2o": "C6H12O6", "deoxyhexose": "C6H10O4",
    "pentose": "C5H8O4", "hexuronic": "C6H8O6", "hexnac": "C8H13NO5",
    "malonyl": "C3H2O3", "caffeoyl": "C9H6O3", "coumaroyl": "C9H6O2",
    "feruloyl": "C10H8O3", "galloyl": "C7H4O4",
    # appended by F2, 2026-10-09 (see features/f2_qc/REPORT.md for the evidence)
    "c2h6o": "C2H6O",            # ethanol: ethyl esters / ethers
    "ch3no": "CH3NO",            # NH3 + CO: primary carboxamide
    "c4h8o4": "C4H8O4",          # 0,2X cross-ring cleavage of a hexose: C-hexosides
    "c3h6o3": "C3H6O3",          # 0,3X cross-ring cleavage of a hexose: C-hexosides
    "dihexose": "C12H20O10",     # two hexose residues leaving together
    "hex_dhex": "C12H20O9",      # hexose + deoxyhexose (rutinoside / neohesperidoside)
    "c5h8o2": "C5H8O2",          # tiglic / angelic / senecioic acid: C5 unsaturated acyl esters (second batch)
}

# id -> (ion formula, polarity '+'/'-'); F2 extends
DIAGNOSTIC_IONS: dict[str, tuple[str, str]] = {
    # appended by F2, 2026-10-09. The formula is the ION's composition; its m/z is
    # formula mass minus (+) or plus (-) one electron.
    # positive mode
    "hex_oxonium": ("C6H11O5", "+"),            # 163.0601 hexose oxonium
    "hex_oxonium_2h2o": ("C6H7O3", "+"),        # 127.0390 hexose oxonium - 2 H2O
    "sugar_c4h5o2": ("C4H5O2", "+"),            # 85.0284 sugar ring fragment
    "dhex_oxonium": ("C6H11O4", "+"),           # 147.0652 deoxyhexose oxonium
    "dhex_oxonium_h2o": ("C6H9O3", "+"),        # 129.0546 deoxyhexose oxonium - H2O
    "pent_oxonium": ("C5H9O4", "+"),            # 133.0495 pentose oxonium
    "hexnac_oxonium": ("C8H14NO5", "+"),        # 204.0867 N-acetylhexosamine oxonium
    "phosphocholine": ("C5H15NO4P", "+"),       # 184.0733
    "hydroxybenzyl": ("C7H7O", "+"),            # 107.0491
    "methoxybenzyl": ("C8H9O", "+"),            # 121.0648
    "flav_13a_pos": ("C7H5O4", "+"),            # 153.0182 1,3A+ of a 5,7-dihydroxy flavonoid; also galloyl acylium
    "caffeoyl_acylium": ("C9H7O3", "+"),        # 163.0390
    "indole_c10h10n": ("C10H10N", "+"),         # 144.0808 3-(2-aminoethyl)indole core
    "indole_c9h8n": ("C9H8N", "+"),             # 130.0651 3-methyleneindolium
    "piperidine_c5h10n": ("C5H10N", "+"),       # 84.0808 tetrahydropyridinium / N-methylpyrrolinium
    "tropane_c8h14n": ("C8H14N", "+"),          # 124.1121
    "isoquinoline_c11h14no2": ("C11H14NO2", "+"),  # 192.1019 N-methyl hydroxy-methoxy dihydroisoquinolinium
    "adenine": ("C5H6N5", "+"),                 # 136.0618
    "guanine": ("C5H6N5O", "+"),                # 152.0567
    # negative mode
    "hso4": ("HO4S", "-"),                      # 96.9601 sulfate ester
    "so3_rad": ("O3S", "-"),                    # 79.9574 sulfate / sulfonate
    "po3": ("O3P", "-"),                        # 78.9591 phosphate
    "h2po4": ("H2O4P", "-"),                    # 96.9696 phosphate
    "bromide": ("Br", "-"),                     # 78.9189
    "iodide": ("I", "-"),                       # 126.9050
    "quinate": ("C7H11O6", "-"),                # 191.0561 quinic acid
    "quinate_h2o": ("C7H9O5", "-"),             # 173.0455 dehydrated quinate (4-acyl quinic acids)
    "caffeate": ("C9H7O4", "-"),                # 179.0350
    "gallate": ("C7H5O5", "-"),                 # 169.0142
    "flav_13a_neg": ("C7H3O4", "-"),            # 151.0037 1,3A- of a 5,7-dihydroxy flavonoid
    "hex_c6h9o5": ("C6H9O5", "-"),              # 161.0455 dehydrated hexose anion
    "sugar_c5h5o3": ("C5H5O3", "-"),            # 113.0244 hexose / hexuronic acid ring fragment
    "glucuronate_c6h7o6": ("C6H7O6", "-"),      # 175.0248 dehydrated glucuronate
    "phenoxide": ("C6H5O", "-"),                # 93.0346
    "benzoyl_c7h5o": ("C7H5O", "+"),            # 105.0335 benzoyl cation (second batch; unsubstituted benzoyl on O, N or C)
    # appended 2026-10-09 (third batch) after validation on carriers drawn from all training structures
    # (features/f2_qc/validation_carriers.csv): the hydroxycinnamoyl ions that the caffeoyl pair already had
    "feruloyl_acylium": ("C10H9O3", "+"),       # 177.0546 feruloyl / isoferuloyl acylium ion
    "coumaroyl_acylium": ("C9H7O2", "+"),       # 147.0441 p-coumaroyl acylium ion (also protonated coumarin)
    "ferulate": ("C10H9O4", "-"),               # 193.0506 ferulate anion
    "coumarate": ("C9H7O3", "-"),               # 163.0401 p-coumarate anion
}

# id -> short description; F3 defines the SMARTS in its own module and extends
SUBSTRUCTURES = {
    "oh_aliphatic": "aliphatic hydroxyl", "oh_phenol": "phenolic hydroxyl",
    "cooh": "carboxylic acid", "ester": "carboxylic ester", "lactone": "cyclic ester",
    "methyl_ester": "methyl ester", "methoxy_aryl": "aryl methyl ether",
    "methoxy_alkyl": "alkyl methyl ether", "acetyl_ester": "O-acetyl",
    "n_acetyl": "N-acetyl", "amide": "amide", "amine_primary": "primary amine",
    "amine_secondary": "secondary amine", "amine_tertiary": "tertiary amine",
    "n_methyl": "N-methyl", "n_quaternary": "quaternary ammonium",
    "nitrile": "nitrile", "nitro": "nitro", "ketone": "ketone", "aldehyde": "aldehyde",
    "sulfate": "sulfate ester", "sulfonyl": "sulfonyl / sulfonamide",
    "thioether": "thioether", "thiol": "thiol", "phosphate": "phosphate ester",
    "chloro": "C-Cl", "bromo": "C-Br", "fluoro": "C-F", "iodo": "C-I",
    "hexoside_o": "O-linked hexose", "hexoside_c": "C-linked hexose",
    "deoxyhexoside": "O-linked deoxyhexose", "pentoside": "O-linked pentose",
    "glucuronide": "O-linked hexuronic acid", "hexnac": "N-acetylhexosamine",
    "malonyl_ester": "malonyl ester", "caffeoyl_ester": "caffeoyl ester",
    "coumaroyl_ester": "coumaroyl ester", "feruloyl_ester": "feruloyl ester",
    "galloyl_ester": "galloyl ester", "prenyl": "prenyl / isopentenyl",
    "tert_butyl": "tert-butyl", "isopropyl": "isopropyl",
    # appended by F3 on 2026-10-09; exact definitions in features/f3_cs/smarts.py
    "amide_primary": "primary carboxamide", "methylenedioxy": "methylenedioxy on arene",
    "n_dimethyl": "N,N-dimethylamino", "n_trimethyl": "trimethylammonium",
    "s_methyl": "S-methyl", "ethoxy": "O-ethyl (ether or ester)", "guanidine": "guanidine",
    "n_arom": "aromatic ring nitrogen", "indole": "indole nucleus",
    "catechol": "ortho-dihydroxy arene pair", "pentoside_n": "N-linked pentofuranose (nucleoside)",
    "sugar_any": "any sugar-like ring",
    # appended by F3 on 2026-10-09 to answer F2's diagnostic ions
    "phosphocholine": "phosphocholine head group", "hydroxybenzyl": "hydroxybenzyl (one free OH)",
    "methoxybenzyl": "methoxybenzyl (one OMe)", "flav_a57": "5,7-dihydroxy flavonoid A ring",
    "piperidine": "piperidine or N-methylpyrrolidine ring", "tropane": "tropane nucleus",
    "thiq": "tetrahydroisoquinoline nucleus", "adenine": "adenine nucleus",
    "guanine": "guanine nucleus", "quinic_acid": "quinic acid core",
    # appended by F3 on 2026-10-09 for F2's benzoyl_c7h5o ion and c5h8o2 loss
    "benzoyl": "unsubstituted benzoyl", "tigloyl_ester": "tigloyl / angeloyl / senecioyl ester",
}

# evidence id -> substructure ids that can produce it; F4 fills this in
EVIDENCE_TO_SUBSTRUCTURE: dict[str, tuple[str, ...]] = {
    # key = qc column suffix ('nl_<loss id>' -> qc_nl_<id>, 'ion_<ion id>' -> qc_ion_<id>);
    # value = every cs_n_<id> that can produce it. Weights, the split into expected and
    # secondary producers, and count conditions live in features/f4_pm/evmap.py.
    # Revised 2026-10-09 on real carriers (membership record in the evmap.py docstring).
    "nl_hexose": ("hexoside_o", "sugar_any",),
    "nl_hexose_h2o": ("hexoside_o", "sugar_any",),
    "nl_dihexose": ("hexoside_o", "sugar_any",),
    "nl_hex_dhex": ("hexoside_o", "deoxyhexoside", "sugar_any",),
    "nl_deoxyhexose": ("deoxyhexoside",),
    "nl_pentose": ("pentoside", "pentoside_n", "sugar_any",),
    "nl_hexuronic": ("glucuronide", "sugar_any",),
    "nl_hexnac": ("hexnac", "sugar_any",),
    "nl_c4h8o4": ("hexoside_c", "hexoside_o",),
    "nl_c3h6o3": ("hexoside_c", "hexoside_o", "sugar_any",),
    "ion_hex_oxonium": ("hexoside_o", "hexoside_c",),
    "ion_hex_oxonium_2h2o": ("sugar_any",),
    "ion_hex_c6h9o5": ("hexoside_o", "hexoside_c",),
    "ion_dhex_oxonium": ("deoxyhexoside",),
    "ion_dhex_oxonium_h2o": ("deoxyhexoside",),
    "ion_pent_oxonium": ("pentoside", "pentoside_n",),
    "ion_hexnac_oxonium": ("hexnac", "sugar_any",),
    "ion_glucuronate_c6h7o6": ("glucuronide", "sugar_any",),
    "ion_sugar_c4h5o2": ("sugar_any",),
    "ion_sugar_c5h5o3": ("sugar_any",),
    "nl_malonyl": ("malonyl_ester",),
    "nl_caffeoyl": ("caffeoyl_ester",),
    "nl_coumaroyl": ("coumaroyl_ester",),
    "nl_feruloyl": ("feruloyl_ester",),
    "nl_galloyl": ("galloyl_ester",),
    "ion_caffeoyl_acylium": ("caffeoyl_ester", "catechol",),
    "ion_caffeate": ("caffeoyl_ester", "catechol",),
    "ion_gallate": ("galloyl_ester", "catechol",),
    "nl_c5h8o2": ("tigloyl_ester",),
    "ion_benzoyl_c7h5o": ("benzoyl",),
    "ion_feruloyl_acylium": ("feruloyl_ester", "methoxy_aryl",),
    "ion_coumaroyl_acylium": ("coumaroyl_ester", "oh_phenol", "lactone",),
    "ion_ferulate": ("feruloyl_ester", "methoxy_aryl",),
    "ion_coumarate": ("coumaroyl_ester", "oh_phenol",),
    "nl_so3": ("sulfate", "sulfonyl",),
    "nl_h2so4": ("sulfate",),
    "ion_hso4": ("sulfate",),
    "ion_so3_rad": ("sulfate", "sulfonyl",),
    "nl_so2": ("sulfonyl", "sulfate",),
    "nl_hpo3": ("phosphate",),
    "nl_h3po4": ("phosphate",),
    "ion_po3": ("phosphate",),
    "ion_h2po4": ("phosphate",),
    "ion_phosphocholine": ("phosphocholine",),
    "nl_co2": ("cooh", "lactone", "glucuronide", "malonyl_ester",),
    "nl_ch2o2": ("cooh", "lactone", "glucuronide", "aldehyde", "ketone",),
    "nl_co": ("ketone", "aldehyde", "lactone", "oh_phenol", "cooh", "amide",),
    "nl_ch3_rad": ("methoxy_aryl", "methyl_ester", "n_methyl", "s_methyl", "isopropyl",),
    "nl_ch4o": ("methoxy_alkyl", "methyl_ester", "methoxy_aryl",),
    "nl_ch2o": ("methoxy_aryl", "methylenedioxy", "methoxy_alkyl", "oh_aliphatic", "sugar_any",),
    "nl_c2h4": ("ethoxy",),
    "nl_c2h6o": ("ethoxy",),
    "nl_c2h2o": ("acetyl_ester", "n_acetyl", "oh_phenol", "ketone", "catechol",),
    "nl_c2h4o2": ("acetyl_ester", "methyl_ester", "hexoside_c", "cooh",),
    "nl_nh3": ("amine_primary", "amide_primary", "guanidine",),
    "nl_ch3no": ("amide_primary",),
    "nl_ch5n": ("n_methyl",),
    "nl_c2h7n": ("n_dimethyl", "amine_secondary", "amine_primary",),
    "nl_c3h9n": ("n_trimethyl", "n_dimethyl", "isopropyl", "amine_secondary", "amine_primary",),
    "nl_hcn": ("n_arom", "nitrile",),
    "ion_adenine": ("adenine",),
    "ion_guanine": ("guanine",),
    "ion_indole_c10h10n": ("indole",),
    "ion_indole_c9h8n": ("indole",),
    "ion_piperidine_c5h10n": ("piperidine", "amine_tertiary", "amine_secondary",),
    "ion_tropane_c8h14n": ("tropane", "amine_tertiary",),
    "ion_isoquinoline_c11h14no2": ("thiq",),
    "nl_c4h8": ("prenyl", "tert_butyl", "isopropyl",),
    "nl_c5h8": ("prenyl",),
    "nl_h2o": ("oh_aliphatic", "cooh", "sugar_any", "aldehyde", "ketone",),
    "nl_hcl": ("chloro",),
    "nl_hbr": ("bromo",),
    "nl_hf": ("fluoro",),
    "ion_bromide": ("bromo",),
    "ion_iodide": ("iodo",),
    "nl_h2s": ("thiol", "thioether",),
    "nl_ch4s": ("s_methyl", "thioether",),
    "ion_hydroxybenzyl": ("hydroxybenzyl", "oh_phenol", "methoxy_aryl",),
    "ion_methoxybenzyl": ("methoxybenzyl", "methoxy_aryl", "oh_phenol", "ethoxy",),
    "ion_phenoxide": ("oh_phenol", "methoxy_aryl",),
    "ion_flav_13a_pos": ("flav_a57", "oh_phenol",),
    "ion_flav_13a_neg": ("flav_a57", "oh_phenol",),
    "ion_quinate": ("quinic_acid",),
    "ion_quinate_h2o": ("quinic_acid",),
}
