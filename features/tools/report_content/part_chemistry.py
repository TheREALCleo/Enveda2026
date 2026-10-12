"""Part 9: chemistry validation on real carriers."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import charts
from .mdhtml import plain
from .nodes import C, D, DECISION, Fig, H, LIMIT, MD, NOTE, P, Raw, Section, Table, UL
from .data import num
from .part_families import MDBlock


def register(R):
    g, F = R.grab, R.F
    t = R.inp.text("loose_md")

    def m(name, pat, cast=str, grp=1, doc="loose_md"):
        g(name, doc, pat, group=grp, cast=cast)
    m("chem_n_pm", r"\(([\d,]+) pseudo-molecules, [\d,]+ spectra, seed \d+\)", int)
    m("chem_n_spec", r"\([\d,]+ pseudo-molecules, ([\d,]+) spectra, seed \d+\)", int)
    m("chem_seed", r"\([\d,]+ pseudo-molecules, [\d,]+ spectra, seed (\d+)\)")
    m("chem_lift_lo", r"\(lift ([\d.]+) to \d+\)", float)
    m("chem_lift_hi", r"\(lift [\d.]+ to (\d+)\)", int)
    m("chem_promoted_w", r"(\w+) F2 detectors moved from interface to ranker")
    F.add("chem_promoted", {"Eleven": 11}[F["chem_promoted_w"]], "features/LOOSE_ENDS.md: summary, number word converted")
    m("census_n", r"run on all ([\d,]+) training structures", int)
    m("tims_n", r"timsTOF \(([\d,]+), of which [\d,]+ enveda-180", int)
    m("tims_e180", r"timsTOF \([\d,]+, of which ([\d,]+) enveda-180", int)
    m("tims_np", r"of which [\d,]+ enveda-180 and ([\d,]+) enveda-np-examples\)", int)
    m("hr_n", r"another high-resolution instrument \(([\d,]+), from", int)
    m("ctl_n", r"Each class has ([\d,]+) random controls", int)
    m("car_n", r"random controls and up to (\d+) carriers per named group", int)
    m("sugar_a", r"\((\d+) of the \d+ O-hexosides", int)
    m("sugar_b", r"\(\d+ of the (\d+) O-hexosides", int)
    m("dhex_a", r"O-hexosides, (\d+) of the \d+ deoxyhexosides\)", int)
    m("dhex_b", r"O-hexosides, \d+ of the (\d+) deoxyhexosides\)", int)
    m("pairs_n", r"In the (\d+) detector and group pairs with \d+ or more carriers", int)
    m("pairs_min", r"In the \d+ detector and group pairs with (\d+) or more carriers", int)
    m("tims_hi", r"timsTOF recall is higher in (\d+) and lower in \d+", int)
    m("tims_lo", r"timsTOF recall is higher in \d+ and lower in (\d+)", int)
    m("recall_t", r"lower in \d+ \(median ([\d.]+) against [\d.]+\)", float)
    m("recall_o", r"lower in \d+ \(median [\d.]+ against ([\d.]+)\)", float)
    m("ctl_less", r"Controls fire less often on timsTOF in (\d+) of \d+ pairs", int)
    m("ctl_pairs", r"Controls fire less often on timsTOF in \d+ of (\d+) pairs", int)
    m("ctl_more", r"Controls fire less often on timsTOF in \d+ of \d+ pairs and more often in (\d+)", int)
    m("np_rate", r"in ([\d.]+)% of molecule-detector pairs among the \d+ natural products", float)
    m("e180_rate", r"natural products and in ([\d.]+)% among the \d+ Enveda-180 molecules", float)
    m("lr_lo", r"likelihood ratios at ([\d.]+) to \d+ instead of the lifts of", float)
    m("lr_hi", r"likelihood ratios at [\d.]+ to (\d+) instead of the lifts of", int)
    m("lift_prom_lo", r"instead of the lifts of (\d+) to \d+ above", int)
    m("lift_prom_hi", r"instead of the lifts of \d+ to (\d+) above", int)
    m("hso4_a", r"it fires for (\d+) of \d+ 'ESI-QFT' records", int)
    m("hso4_b", r"it fires for \d+ of (\d+) 'ESI-QFT' records", int)
    m("hso4_t", r"and 0 of (\d+) timsTOF\.", int)
    m("hso4_real_a", r"On real sulfate esters `qc_ion_hso4` fires for (\d+) of \d+", int)
    m("hso4_real_b", r"On real sulfate esters `qc_ion_hso4` fires for \d+ of (\d+)", int)
    m("fire_lo", r"The 11 promoted detectors fire for (\d+) to \d+ sample molecules", int)
    m("fire_hi", r"The 11 promoted detectors fire for \d+ to (\d+) sample molecules", int)
    m("tp_lo", r"each with (\d+) to \d+ true positives there", int)
    m("tp_hi", r"each with \d+ to (\d+) true positives there", int)
    m("alt_ranker", r"Ranker features (\d+) \(was \d+; ceiling \d+\)", int)
    m("alt_interface", r"interface (\d+) \(\d+\), dropped", int)
    m("map_removed", r"removed members from (\d+) existing entries", int)
    m("auc_share_a", r"`pm_ev_agree_share` (0\.\d+) to 0\.\d+", float)
    m("auc_share_b", r"`pm_ev_agree_share` 0\.\d+ to (0\.\d+)", float)
    m("auc_conf_a", r"`pm_ev_conflict_total` (0\.\d+) to 0\.\d+", float)
    m("auc_conf_b", r"`pm_ev_conflict_total` 0\.\d+ to (0\.\d+)", float)
    m("np_base_rate", r"it fires for (\d+) of \d+ 'ESI-QFT'", int)


def build(R) -> Section:
    d, F = R.d, R.F
    t = d.chemistry_table()
    vc = d.val_carriers
    items = []
    grp = ""
    for r in t["rows"]:
        det = plain(r[3])
        if plain(r[0]):
            grp = plain(r[0])
        if not det:
            continue
        lift_hr = num(r[9])
        want = {x.strip() for x in grp.replace("+", ",").split(",") if x.strip()}
        tr = vc[(vc.cls == "tims") & (vc.feature == det) & (vc.carriers_obs >= 10)]
        tr = tr[[{x.strip() for x in str(g_).split("+")} == want for g_ in tr.group]]
        lift_t = float(tr.lift.max()) if len(tr) and tr.lift.notna().any() else float("nan")
        items.append((det, lift_hr, lift_t))
    items.sort(key=lambda x: -(x[1] if not np.isnan(x[1]) else 0))
    fig = charts.chart_lift(items, "Lift of the named detectors", "Dot plot on a log axis, one row per detector.")
    n_det = len(items)
    R.fact("chem_n_det", n_det, "features/LOOSE_ENDS.md: rows of the chemistry table with a detector")
    mrows = [[MD(c) for c in r] for r in t["rows"]]
    judged = re.search(r"(Judged on the carrier set and not added:.*)", R.inp.text("loose_md"))
    judged = judged.group(1).strip() if judged else ""
    kids = [
        P("The sample holds no timsTOF molecule with a sulfate ester, an N-acetylhexosamine or a malonyl ester. So the sample cannot test the detectors for these rare groups. "
          "One agent tested them on real carriers drawn from all of the training file."),
        H(3, "Method", "chem-method"),
        UL(["F3 ran its substructure patterns on all {census_n} training structures. The counts of carriers are in the file `features/f3_cs/validation_census.csv`.",
            "The agent drew a case-control set in one pass over the training file. It holds {chem_n_pm} pseudo-molecules and {chem_n_spec} spectra. The seed is {chem_seed}.",
            "A pseudo-molecule is one structure seen through one source library and one instrument class. The classes are timsTOF ({tims_n}, of which {tims_e180} from Enveda-180 and {tims_np} from the natural-product source) "
            "and other high-resolution instruments ({hr_n}).",
            "Each class has {ctl_n} random controls and up to {car_n} carriers for each named group.",
            "The table gives the carriers that fire and the controls that fire for each detector. It gives the base rate of the group, the precision at that base rate and the lift. Lift is precision divided by base rate."]),
        Table(["Group (F3 id)", "Carriers", "With timsTOF", "Detector", "Status", "timsTOF", "Other instruments", "Base", "Precision", "Lift"], mrows,
              caption="Detector validation on real carriers. Source: the chemistry table of features/LOOSE_ENDS.md. Status R means a ranker feature. Status R+ means a promoted detector. Status I means an interface column. Status I+ means a new interface column.",
              cls="md"),
        Fig(fig, "Every named detector beats chance on other instruments, with a lift from {chem_lift_lo} to {chem_lift_hi}",
            "Dot plot on a log axis with one row per detector. A circle marks the lift on other high-resolution instruments. A diamond marks the lift on timsTOF where at least ten carriers exist. "
            "All circles lie to the right of the line at one.",
            "Data: the carrier set of {chem_n_pm} pseudo-molecules (seed {chem_seed}), from the table of features/LOOSE_ENDS.md and from `features/f2_qc/validation_carriers.csv`. "
            "These are case-control diagnostics. They are not MRR@25.", id="fig-lift", minw=680),
        H(3, "What the numbers say", "chem-says"),
        UL(["Every named detector fires more often for carriers than for controls. The lift runs from {chem_lift_lo} to {chem_lift_hi}. The team demoted and dropped no detector.",
            "Training holds no timsTOF carrier of sulfate, N-acetylhexosamine, malonyl, feruloyl or tigloyl esters. For most other rare groups it holds only one to four.",
            "The timsTOF sugar carriers are mostly sample molecules: {sugar_a} of the {sugar_b} O-hexosides and {dhex_a} of the {dhex_b} deoxyhexosides.",
            "The detector `qc_ion_hso4` fires on sulfur-free structures in {hso4_a} of {hso4_b} records with the instrument string ESI-QFT, and in none of {hso4_t} timsTOF controls. "
            "It is bisulfate background in those records. On real sulfate esters it fires for {hso4_real_a} of {hso4_real_b}."]),
        H(3, "Three limits of the table", "chem-limits"),
        UL(["Other instruments are a stand-in for timsTOF. Where a check is possible, they are a cautious stand-in. {pairs_n} detector and group pairs have at least {pairs_min} carriers in both classes. "
            "In those pairs, the recall on timsTOF is higher in {tims_hi} and lower in {tims_lo}. The median is {recall_t} on timsTOF against {recall_o} on the other instruments. "
            "Controls fire less often on timsTOF in {ctl_less} of {ctl_pairs} pairs and more often in {ctl_more}. This is still not a measurement of the rare groups on timsTOF.",
            "Lift against random training structures is not precision on natural products. On the sample, molecules without the group fire a mapped detector in {np_rate} percent of the molecule-detector pairs among natural products. "
            "Among Enveda-180 molecules the rate is {e180_rate} percent. For the promoted detectors, the likelihood ratios fall to {lr_lo} through {lr_hi}, from lifts of {lift_prom_lo} through {lift_prom_hi}.",
            "Most timsTOF carriers of the sugar groups are sample molecules, so they do not give independent evidence. Independent timsTOF evidence exists for the tropane, prenyl and benzoyl groups."]),
        H(3, "What the numbers decided", "chem-decided"),
        P("The agent extended the status rule with a carrier clause. The clause promoted {chem_promoted} detectors from interface to ranker. "
          "The orchestrator switched the promotion off on 2026-10-11. The switch is `CARRIER_CLAUSE_PROMOTES = False` in `features/f2_qc/specs.py`."),
        UL(["On the sample, the {chem_promoted} detectors fire for {fire_lo} to {fire_hi} molecules each. Each has {tp_lo} to {tp_hi} true positives there.",
            "Their carrier evidence comes from other instruments. The candidate-side counts that they must cross are interface columns.",
            "They still reach the ranker through the F4 agreement scores. Those scores now use measured weights.",
            "With the promotion on, the ledger holds {alt_ranker} ranker features and {alt_interface} interface columns. With the promotion off, it holds {n_ranker} and {n_interface}."]),
        P("F4 revised its evidence map on the carrier set. It removed members from {map_removed} existing entries and it measured the weights as log-likelihood ratios. "
          "The AUC of `pm_ev_agree_share` against same-formula decoys moved from {auc_share_a} to {auc_share_b}. The AUC of `pm_ev_conflict_total` moved from {auc_conf_a} to {auc_conf_b}. Lower is better for the second."),
        P("The agent added four hydroxycinnamoyl ions as interface columns. They show no signal on the sample, because the sample holds no feruloyl ester and one coumaroyl ester. "
          "They rest on the carrier set alone. The agent judged some other detectors on the carrier set and did not add them."),
        MDBlock(judged, "Open the detectors that were judged and not added (source text)"),
        LIMIT("The carrier numbers describe other instruments. No timsTOF molecule in training carries the rarest groups. Nobody tested those detectors on timsTOF."),
    ]
    return Section("chemistry", "Chemistry validation on real carriers", kids)
