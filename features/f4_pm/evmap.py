"""Evidence-to-substructure map and the chemistries built on it. Pure data.

An *entry* ties one F2 detector (``qc_<key>``, key = ``nl_<loss id>`` or
``ion_<ion id>``) to F3 substructure ids (``cs_n_<id>``):

  producers   groups that are the expected source. If the candidate has them
              (sum of counts >= min_count, or every one >= min_count when
              mode == "all") the evidence AGREES with the candidate.
  also        further groups that can give the same signal less specifically.
              If only these are present (sum >= also_min) the entry is NEUTRAL:
              neither agreement nor conflict.
  neither     the evidence CONFLICTS with the candidate.

``vocab.EVIDENCE_TO_SUBSTRUCTURE[key]`` is producers + also, i.e. everything
that can produce the evidence; ``tests/test_evmap.py`` checks the two agree.

Weights. ``w_agree`` says how far an agreement should be trusted as support,
``w_conflict`` how far a conflict should be trusted as a contradiction. The
numbers written in ``DEFAULT_ENTRIES`` are the hand-set defaults of the first
pass. Since 2026-10-09 they are replaced at import by weights measured on real
carriers (``measured_weights.py``, written by ``features.f4_pm.fit_weights``
from a case-control set drawn from all 275,810 training structures):

    w_agree    = ln(P(fires | has producers) / P(fires | has not)) / ln(100)
    w_conflict = ln(P(fires | has producers or secondary) / P(fires | has neither)) / ln(100)

clipped to [0.05, 1]: a detector that fires 100 times more often with the group
than without has weight 1, one that fires no more often has the floor. An entry
with fewer than 20 carriers of its producers in both instrument classes keeps
its default. ``USE_MEASURED_WEIGHTS`` switches back to the defaults.

Membership was revised on the same evidence (``validation_map_groups.csv``: fire
rate of each detector for carriers of each listed group taken alone, against
molecules with none of the entry's groups). A secondary producer was removed
when it fired no more than 1.5 times as often as molecules with none of the
groups in every instrument class with 15 or more such carriers (or never, in 50
or more): ester and amide for CO2, ester for HCOOH, ester, methoxy_aryl and
methylenedioxy for CO, methoxy_alkyl and tert_butyl for CH3, oh_phenol for H2O,
amide for NH3, amine_primary and guanidine for HCN, amine_primary for C5H10N+,
methoxy_aryl for C11H14NO2+, ester for C6H5O-, sugar_any (and with it
hexoside_o, which is a subset of it) for the C2H4O2 loss, and sugar_any for the
deoxyhexose, pentose-oxonium, hexose-oxonium, C6H9O5- and C4H8O4 signals.
The test was applied once, to the first-pass map. Taking sugar_any out left four
secondary producers with carriers of their own that the same test would now
remove (other high-resolution instruments; fires with the group alone against
fires with none of the entry's groups): hexoside_o for C4H8O4 (33 of 726
against 36 of 1,147), hexoside_c for the hexose oxonium ion (1 of 101 against
16 of 1,028), for C6H9O5- (0 of 88 against 6 of 444) and for C2H4O2 (6 of 127
against 29 of 837). They are still in the map, because the sample check below
was run with them; a second pass is left for the next revision.
Two secondary producers became producers because they give the signal as often
as the listed ones: methyl_ester for the C2H4O2 loss (methyl formate has the
formula of acetic acid; 46% of timsTOF carriers against 2%) and guanidine for
NH3 (56% against 3%). On the 400-molecule sample the three bounded summaries
were no worse with the revised map and measured weights than with the first
map (auc_isomer: agree_share 0.665 -> 0.676, agree_total 0.648 -> 0.648,
conflict_total 0.391 -> 0.365, lower is better; fit_weights.py --compare).

Detectors without an entry (CH4, C3H6) have no producer that
the shared vocabulary can name: no entry, no claim.

References for the chemistry of the first pass (rules, not code). They were cited from memory.
On 2026-10-09 each was confirmed to exist with the data below (Europe PMC / Crossref records);
all are paywalled, so only abstracts were read and no rule is verified at the source. The map
now rests on the measurements described above, not on these texts:
Niessen and Correa, "Interpretation of MS-MS Mass Spectra of Drugs and Pesticides" (Wiley 2017,
doi 10.1002/9781119294269); Demarque et al. 2016, Nat. Prod. Rep. 33(3):432-455; Levsen et al.
2007, J. Mass Spectrom. 42(8):1024-1044; Domon and Costello 1988, Glycoconj. J. 5(4):397-409;
Cuyckens and Claeys 2004, J. Mass Spectrom. 39(1):1-15; Clifford et al. 2003, J. Agric. Food
Chem. 51(10):2900-2911; Fabre et al. 2001, J. Am. Soc. Mass Spectrom. 12(6):707-715.
"""
from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Entry:
    producers: tuple
    w_agree: float
    w_conflict: float
    also: tuple = ()
    min_count: int = 1
    also_min: int = 1
    mode: str = "any"          # "any": sum of producer counts; "all": every producer


_SUG = ("sugar_any",)

DEFAULT_ENTRIES: dict[str, Entry] = {
    # ---- sugars: losses
    "nl_hexose": Entry(("hexoside_o",), 0.9, 0.7, _SUG),
    "nl_hexose_h2o": Entry(("hexoside_o",), 0.8, 0.6, _SUG),
    "nl_dihexose": Entry(("hexoside_o",), 0.9, 0.7, _SUG, min_count=2, also_min=2),
    "nl_hex_dhex": Entry(("hexoside_o", "deoxyhexoside"), 0.9, 0.7, _SUG, also_min=2, mode="all"),
    "nl_deoxyhexose": Entry(("deoxyhexoside",), 0.9, 0.7),
    "nl_pentose": Entry(("pentoside", "pentoside_n"), 0.9, 0.7, _SUG),
    "nl_hexuronic": Entry(("glucuronide",), 0.9, 0.7, _SUG),
    "nl_hexnac": Entry(("hexnac",), 0.9, 0.7, _SUG),
    "nl_c4h8o4": Entry(("hexoside_c",), 0.7, 0.4, ("hexoside_o",)),
    "nl_c3h6o3": Entry(("hexoside_c",), 0.5, 0.3, ("hexoside_o", "sugar_any")),
    # ---- sugars: ions
    "ion_hex_oxonium": Entry(("hexoside_o",), 0.8, 0.6, ("hexoside_c",)),
    "ion_hex_oxonium_2h2o": Entry(("sugar_any",), 0.5, 0.4),
    "ion_hex_c6h9o5": Entry(("hexoside_o",), 0.7, 0.5, ("hexoside_c",)),
    "ion_dhex_oxonium": Entry(("deoxyhexoside",), 0.8, 0.6),
    "ion_dhex_oxonium_h2o": Entry(("deoxyhexoside",), 0.6, 0.4),
    "ion_pent_oxonium": Entry(("pentoside", "pentoside_n"), 0.8, 0.6),
    "ion_hexnac_oxonium": Entry(("hexnac",), 0.9, 0.7, _SUG),
    "ion_glucuronate_c6h7o6": Entry(("glucuronide",), 0.8, 0.6, _SUG),
    "ion_sugar_c4h5o2": Entry(("sugar_any",), 0.4, 0.3),
    "ion_sugar_c5h5o3": Entry(("sugar_any",), 0.4, 0.3),
    # ---- acyl esters
    "nl_malonyl": Entry(("malonyl_ester",), 0.8, 0.5),
    "nl_caffeoyl": Entry(("caffeoyl_ester",), 0.9, 0.6),
    "nl_coumaroyl": Entry(("coumaroyl_ester",), 0.9, 0.6),
    "nl_feruloyl": Entry(("feruloyl_ester",), 0.9, 0.6),
    "nl_galloyl": Entry(("galloyl_ester",), 0.9, 0.6),
    "ion_caffeoyl_acylium": Entry(("caffeoyl_ester",), 0.8, 0.4, ("catechol",)),
    "ion_caffeate": Entry(("caffeoyl_ester",), 0.8, 0.4, ("catechol",)),
    "ion_gallate": Entry(("galloyl_ester",), 0.8, 0.4, ("catechol",)),
    "nl_c5h8o2": Entry(("tigloyl_ester",), 0.7, 0.3),
    "ion_benzoyl_c7h5o": Entry(("benzoyl",), 0.8, 0.4),
    # third vocabulary batch (2026-10-09): hydroxycinnamoyl ions; secondary producers chosen on the same carrier set
    "ion_feruloyl_acylium": Entry(("feruloyl_ester",), 0.8, 0.4, ("methoxy_aryl",)),
    "ion_coumaroyl_acylium": Entry(("coumaroyl_ester",), 0.8, 0.4, ("oh_phenol", "lactone")),
    "ion_ferulate": Entry(("feruloyl_ester",), 0.8, 0.4, ("methoxy_aryl",)),
    "ion_coumarate": Entry(("coumaroyl_ester",), 0.8, 0.4, ("oh_phenol",)),
    # ---- sulfur and phosphorus oxo groups
    "nl_so3": Entry(("sulfate",), 0.9, 0.8, ("sulfonyl",)),
    "nl_h2so4": Entry(("sulfate",), 0.9, 0.7),
    "ion_hso4": Entry(("sulfate",), 0.9, 0.8),
    "ion_so3_rad": Entry(("sulfate",), 0.8, 0.7, ("sulfonyl",)),
    "nl_so2": Entry(("sulfonyl",), 0.8, 0.6, ("sulfate",)),
    "nl_hpo3": Entry(("phosphate",), 0.9, 0.8),
    "nl_h3po4": Entry(("phosphate",), 0.9, 0.8),
    "ion_po3": Entry(("phosphate",), 0.9, 0.8),
    "ion_h2po4": Entry(("phosphate",), 0.9, 0.8),
    "ion_phosphocholine": Entry(("phosphocholine",), 0.9, 0.8),
    # ---- carboxyl and carbonyl
    "nl_co2": Entry(("cooh", "lactone", "glucuronide", "malonyl_ester"), 0.6, 0.5),
    "nl_ch2o2": Entry(("cooh",), 0.4, 0.3, ("lactone", "glucuronide", "aldehyde", "ketone")),
    "nl_co": Entry(("ketone", "aldehyde", "lactone", "oh_phenol"), 0.3, 0.3, ("cooh", "amide")),
    # ---- methyl and ethyl on oxygen
    "nl_ch3_rad": Entry(("methoxy_aryl",), 0.7, 0.4, ("methyl_ester", "n_methyl", "s_methyl", "isopropyl")),
    "nl_ch4o": Entry(("methoxy_alkyl", "methyl_ester"), 0.6, 0.5, ("methoxy_aryl",)),
    "nl_ch2o": Entry(("methoxy_aryl", "methylenedioxy"), 0.4, 0.3,
                     ("methoxy_alkyl", "oh_aliphatic", "sugar_any")),
    "nl_c2h4": Entry(("ethoxy",), 0.5, 0.15),
    "nl_c2h6o": Entry(("ethoxy",), 0.7, 0.5),
    # ---- acetyl
    "nl_c2h2o": Entry(("acetyl_ester", "n_acetyl"), 0.5, 0.3, ("oh_phenol", "ketone", "catechol")),
    "nl_c2h4o2": Entry(("acetyl_ester", "methyl_ester"), 0.6, 0.4, ("hexoside_c", "cooh")),
    # ---- nitrogen
    "nl_nh3": Entry(("amine_primary", "amide_primary", "guanidine"), 0.6, 0.4),
    "nl_ch3no": Entry(("amide_primary",), 0.7, 0.5),
    "nl_ch5n": Entry(("n_methyl",), 0.6, 0.5),
    "nl_c2h7n": Entry(("n_dimethyl",), 0.7, 0.3, ("amine_secondary", "amine_primary")),
    "nl_c3h9n": Entry(("n_trimethyl",), 0.7, 0.3, ("n_dimethyl", "isopropyl", "amine_secondary",
                                                    "amine_primary")),
    "nl_hcn": Entry(("n_arom", "nitrile"), 0.4, 0.3),
    "ion_adenine": Entry(("adenine",), 0.8, 0.6),
    "ion_guanine": Entry(("guanine",), 0.8, 0.6),
    "ion_indole_c10h10n": Entry(("indole",), 0.8, 0.6),
    "ion_indole_c9h8n": Entry(("indole",), 0.8, 0.6),
    "ion_piperidine_c5h10n": Entry(("piperidine",), 0.5, 0.3, ("amine_tertiary", "amine_secondary")),
    "ion_tropane_c8h14n": Entry(("tropane",), 0.7, 0.4, ("amine_tertiary",)),
    "ion_isoquinoline_c11h14no2": Entry(("thiq",), 0.7, 0.4),
    # ---- alkenes from branched alkyl groups
    "nl_c4h8": Entry(("prenyl", "tert_butyl"), 0.7, 0.3, ("isopropyl",)),
    "nl_c5h8": Entry(("prenyl",), 0.6, 0.2),
    # ---- water
    "nl_h2o": Entry(("oh_aliphatic", "cooh"), 0.3, 0.3, ("sugar_any", "aldehyde", "ketone")),
    # ---- halogens
    "nl_hcl": Entry(("chloro",), 0.8, 0.7),
    "nl_hbr": Entry(("bromo",), 0.8, 0.7),
    "nl_hf": Entry(("fluoro",), 0.7, 0.6),
    "ion_bromide": Entry(("bromo",), 0.9, 0.8),
    "ion_iodide": Entry(("iodo",), 0.9, 0.8),
    # ---- reduced sulfur
    "nl_h2s": Entry(("thiol", "thioether"), 0.6, 0.3),
    "nl_ch4s": Entry(("s_methyl",), 0.8, 0.5, ("thioether",)),
    # ---- oxygenated aryl ions
    "ion_hydroxybenzyl": Entry(("hydroxybenzyl",), 0.5, 0.3, ("oh_phenol", "methoxy_aryl")),
    "ion_methoxybenzyl": Entry(("methoxybenzyl",), 0.5, 0.3, ("methoxy_aryl", "oh_phenol", "ethoxy")),
    "ion_phenoxide": Entry(("oh_phenol",), 0.4, 0.2, ("methoxy_aryl",)),
    "ion_flav_13a_pos": Entry(("flav_a57",), 0.6, 0.4, ("oh_phenol",)),
    "ion_flav_13a_neg": Entry(("flav_a57",), 0.6, 0.4, ("oh_phenol",)),
    # ---- quinic acid
    "ion_quinate": Entry(("quinic_acid",), 0.8, 0.5),
    "ion_quinate_h2o": Entry(("quinic_acid",), 0.7, 0.4),
}


# Measured weights (features/f4_pm/measured_weights.py, generated by features.f4_pm.fit_weights from
# real carriers drawn from all training structures) replace the hand-set defaults above when
# USE_MEASURED_WEIGHTS is True. Kept True because the bounded summaries were no worse on the sample
# (module docstring); the differences are small (within 0.003 for the weights alone), so this is
# "measured instead of assumed", not a gain.
USE_MEASURED_WEIGHTS = True


def _apply_measured(entries: dict) -> dict:
    try:
        from features.f4_pm.measured_weights import WEIGHTS
    except Exception:           # the generated file is optional
        return dict(entries)
    out = {}
    for key, ent in entries.items():
        if key in WEIGHTS:
            w_agree, w_conflict = WEIGHTS[key][:2]
            ent = replace(ent, w_agree=float(w_agree), w_conflict=float(w_conflict))
        out[key] = ent
    return out


ENTRIES: dict[str, Entry] = _apply_measured(DEFAULT_ENTRIES) if USE_MEASURED_WEIGHTS else dict(DEFAULT_ENTRIES)


@dataclass(frozen=True)
class Chemistry:
    name: str                 # feature stem: pm_ev_<name>_net / _miss
    keys: tuple               # entries pooled into this chemistry
    what: str                 # short description for the ledger
    net_col: bool = True      # emit pm_ev_<name>_net
    miss_col: bool = False    # emit pm_ev_<name>_miss (group present, evidence absent)
    w_miss: float = 0.0       # weight of the miss in pm_ev_miss_total (0: not counted)


# Every entry belongs to exactly one chemistry. A chemistry with net_col=False fires on too
# few sample molecules to stand as a column of its own; it still feeds the bounded summaries
# (agree_total, conflict_total, conflict_max, n_agree, n_conflict, agree_share, miss_total).
CHEMISTRIES: tuple[Chemistry, ...] = (
    Chemistry("hexose", ("nl_hexose", "nl_hexose_h2o", "nl_dihexose", "ion_hex_oxonium", "ion_hex_c6h9o5"),
              "hexose losses (C6H10O5 162.0528, C6H12O6 180.0634, two hexoses 324.1056) and hexose "
              "ions (C6H11O5+ 163.0601, C6H9O5- 161.0455) against O-linked hexose",
              miss_col=True, w_miss=0.7),
    Chemistry("sugar_other", ("nl_deoxyhexose", "nl_hex_dhex", "ion_dhex_oxonium", "ion_dhex_oxonium_h2o",
                              "nl_pentose", "ion_pent_oxonium", "nl_hexuronic", "ion_glucuronate_c6h7o6",
                              "nl_hexnac", "ion_hexnac_oxonium", "nl_c4h8o4", "nl_c3h6o3",
                              "ion_sugar_c4h5o2", "ion_sugar_c5h5o3", "ion_hex_oxonium_2h2o"),
              "the other sugar signals, each against its own sugar type: deoxyhexose (146.0579), pentose "
              "(132.0423), hexuronic acid (176.0321), HexNAc (203.0794), C-hexoside cross-ring losses "
              "(120.0423, 90.0317), their oxonium ions, and generic sugar-ring ions against any sugar",
              miss_col=True, w_miss=0.7),
    Chemistry("acyl", ("nl_caffeoyl", "nl_coumaroyl", "nl_feruloyl", "nl_galloyl", "nl_malonyl",
                       "nl_c5h8o2", "ion_caffeoyl_acylium", "ion_caffeate", "ion_gallate", "ion_quinate",
                       "ion_quinate_h2o", "ion_benzoyl_c7h5o", "ion_feruloyl_acylium",
                       "ion_coumaroyl_acylium", "ion_ferulate", "ion_coumarate"),
              "acyl signals, each against its own acyl type: caffeoyl (162.0317), coumaroyl "
              "(146.0368), feruloyl (176.0473), galloyl (152.0110), malonyl (86.0004), tigloyl / angeloyl "
              "(100.0524) losses, their acylium / carboxylate ions (caffeoyl 163.0390 / 179.0350, "
              "feruloyl 177.0546 / 193.0506, coumaroyl 147.0441 / 163.0401, gallate 169.0142), benzoyl "
              "C7H5O+ (105.0335) and the quinate anion (191.0561) against quinic acid",
              w_miss=0.5),
    Chemistry("sp_oxo", ("nl_so3", "nl_h2so4", "ion_hso4", "ion_so3_rad", "nl_so2",
                         "nl_hpo3", "nl_h3po4", "ion_po3", "ion_h2po4", "ion_phosphocholine"),
              "sulfur and phosphorus oxo-group signals, each against its own group: SO3 (79.9568), "
              "H2SO4 (97.9674), HSO4- against sulfate; SO2 (63.9619) against sulfonyl; HPO3 (79.9663), "
              "H3PO4 (97.9769), PO3-, H2PO4- against phosphate; m/z 184.0733 against phosphocholine",
              w_miss=0.5),
    Chemistry("carboxyl", ("nl_co2", "nl_ch2o2"),
              "CO2 (43.9898) or HCOOH (46.0055) loss against a carboxylic acid, lactone, glucuronide "
              "or malonyl ester", w_miss=0.3),
    Chemistry("carbonyl", ("nl_co",),
              "CO loss (27.9949) against a ketone, aldehyde, lactone or phenol"),
    Chemistry("aryl_methoxy", ("nl_ch3_rad", "nl_ch2o"),
              "methyl radical (15.0235) or CH2O (30.0106) loss against an aryl methyl ether or "
              "methylenedioxy group"),
    Chemistry("methanol", ("nl_ch4o",),
              "methanol loss (32.0262) against an alkyl methyl ether or methyl ester"),
    Chemistry("ethyl", ("nl_c2h4", "nl_c2h6o"),
              "ethylene (28.0313) or ethanol (46.0419) loss against an O-ethyl group"),
    Chemistry("acetyl", ("nl_c2h2o", "nl_c2h4o2"),
              "ketene (42.0106) loss against an O- or N-acetyl group; C2H4O2 (60.0211) loss against an "
              "O-acetyl group (acetic acid) or a methyl ester (methyl formate, the same formula)",
              miss_col=True, w_miss=0.4),
    Chemistry("ammonia", ("nl_nh3", "nl_ch3no"),
              "NH3 (17.0265) loss against a primary amine, primary amide or guanidine; NH3+CO (45.0215) "
              "loss against a primary amide"),
    Chemistry("alkylamine", ("nl_ch5n", "nl_c2h7n", "nl_c3h9n"),
              "methylamine, dimethylamine or trimethylamine loss against N-methyl, N,N-dimethyl or "
              "trimethylammonium groups"),
    Chemistry("indole", ("ion_indole_c10h10n", "ion_indole_c9h8n"),
              "indole ions C10H10N+ (144.0808) and C9H8N+ (130.0651) against an indole nucleus"),
    Chemistry("amine_ion", ("ion_piperidine_c5h10n", "ion_tropane_c8h14n", "ion_isoquinoline_c11h14no2"),
              "alkaloid ring ions C5H10N+ (84.0808), C8H14N+ (124.1121), C11H14NO2+ (192.1019) against "
              "piperidine, tropane and tetrahydroisoquinoline rings"),
    Chemistry("prenyl", ("nl_c4h8", "nl_c5h8"),
              "C4H8 (56.0626) or C5H8 (68.0626) loss against a prenyl or tert-butyl group"),
    Chemistry("water", ("nl_h2o",),
              "H2O loss (18.0106) against a hydroxyl or carboxyl group"),
    Chemistry("aryl_oxy", ("ion_hydroxybenzyl", "ion_methoxybenzyl", "ion_phenoxide",
                           "ion_flav_13a_pos", "ion_flav_13a_neg"),
              "oxygenated aryl ions C7H7O+ (107.0491), C8H9O+ (121.0648), C6H5O- (93.0346) and the "
              "flavonoid 1,3A ions (153.0182 / 151.0037) against hydroxybenzyl, methoxybenzyl, phenol "
              "and 5,7-dihydroxyflavonoid groups"),
    # summaries only
    Chemistry("n_arom", ("nl_hcn", "ion_adenine", "ion_guanine"),
              "HCN loss and nucleobase ions against aromatic nitrogen, nitrile, adenine or guanine",
              net_col=False),
    Chemistry("halogen", ("nl_hcl", "nl_hbr", "nl_hf", "ion_bromide", "ion_iodide"),
              "hydrogen halide losses and halide ions against the same halogen on carbon",
              net_col=False),
    Chemistry("thio", ("nl_h2s", "nl_ch4s"),
              "H2S or CH3SH loss against a thiol, thioether or S-methyl group", net_col=False),
)

# Ledger rows that were planned and then folded or cut: name -> reason. No column is computed.
RETIRED = {
    "pm_ev_deoxyhexose_net": "Folded into pm_ev_sugar_other_net: varied over truth and isomer decoys in 4 of 400 sample molecules.",
    "pm_ev_deoxyhexose_miss": "Folded into pm_ev_sugar_other_miss (7 varying molecules).",
    "pm_ev_pentose_net": "Folded into pm_ev_sugar_other_net (3 varying molecules).",
    "pm_ev_pentose_miss": "Folded into pm_ev_sugar_other_miss (6 varying molecules).",
    "pm_ev_hexuronic_net": "Folded into pm_ev_sugar_other_net (5 varying molecules).",
    "pm_ev_hexuronic_miss": "Folded into pm_ev_sugar_other_miss (3 varying molecules).",
    "pm_ev_hexnac_net": "Folded into pm_ev_sugar_other_net: no varying molecule on the sample.",
    "pm_ev_c_glycoside_net": "Folded into pm_ev_sugar_other_net (5 varying molecules).",
    "pm_ev_c_glycoside_miss": "Folded into pm_ev_sugar_other_miss (7 varying molecules).",
    "pm_ev_sugar_ion_net": "Folded into pm_ev_sugar_other_net (4 varying molecules).",
    "pm_ev_acyl_miss": "Cut as a column (7 varying molecules); its weight stays in pm_ev_miss_total.",
    "pm_ev_malonyl_net": "Folded into pm_ev_acyl_net: no varying molecule on the sample.",
    "pm_ev_sulfate_net": "Folded into pm_ev_sp_oxo_net: constant on the sample (no sulfate ester among truths or evidence).",
    "pm_ev_sulfate_miss": "Cut: constant on the sample; its weight stays in pm_ev_miss_total through sp_oxo.",
    "pm_ev_so2_net": "Folded into pm_ev_sp_oxo_net (4 varying molecules).",
    "pm_ev_so2_miss": "Cut: no signal (auc_var_iso 0.517 over 43 molecules); sulfonyl groups often do not lose SO2.",
    "pm_ev_phosphate_net": "Folded into pm_ev_sp_oxo_net: no varying molecule on the sample.",
    "pm_ev_phosphate_miss": "Cut: no varying molecule on the sample; its weight stays in pm_ev_miss_total through sp_oxo.",
    "pm_ev_carboxyl_miss": "Cut as a column: auc_var_iso 0.478 over 195 molecules, too weak to stand alone; its weight stays in pm_ev_miss_total.",
    "pm_ev_methyl_rad_net": "Merged with CH2O loss into pm_ev_aryl_methoxy_net (both test an aryl methyl ether).",
    "pm_ev_methyl_rad_miss": "Cut: no signal (auc_var_iso 0.497 over 208 molecules); an aryl methyl ether often keeps its methyl.",
    "pm_ev_formaldehyde_net": "Merged with methyl radical loss into pm_ev_aryl_methoxy_net.",
    "pm_ev_n_arom_net": "Cut as a column: auc_var_iso 0.504 over 5 molecules; the entries stay in the summaries.",
    "pm_ev_indole_miss": "Cut: no signal (auc_var_iso 0.500 over 62 molecules).",
    "pm_ev_halogen_net": "Cut as a column: halogens are in the formula, so it cannot vary among isomers, and pm_ev_loss_formula_conflict and the isotope features carry the formula-level part; the entries stay in the summaries.",
    "pm_ev_thio_net": "Cut as a column (4 varying molecules); the entries stay in the summaries.",
}

# Sugar types for pm_ev_sugar_type_gap: type -> (evidence keys, producer ids).
SUGAR_TYPES = {
    "hexose": (("nl_hexose", "nl_hexose_h2o", "ion_hex_oxonium", "ion_hex_c6h9o5"), ("hexoside_o",)),
    "deoxyhexose": (("nl_deoxyhexose", "ion_dhex_oxonium"), ("deoxyhexoside",)),
    "pentose": (("nl_pentose", "ion_pent_oxonium"), ("pentoside", "pentoside_n")),
    "hexuronic": (("nl_hexuronic", "ion_glucuronate_c6h7o6"), ("glucuronide",)),
    "hexnac": (("nl_hexnac", "ion_hexnac_oxonium"), ("hexnac",)),
}


def as_vocab_map() -> dict[str, tuple[str, ...]]:
    """key -> producers + also, the shape of vocab.EVIDENCE_TO_SUBSTRUCTURE."""
    return {k: tuple(e.producers) + tuple(e.also) for k, e in ENTRIES.items()}
