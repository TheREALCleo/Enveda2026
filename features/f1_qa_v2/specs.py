"""f1_qa_v2 ledger rows (prefix `ae_`, family f1_qa_v2, level pair). Pure data, import-safe without RDKit.

`features.common.spec.FAMILIES` has no f1_qa_v2 entry and only the main session edits shared files, so the
rows are plain dicts with the LEDGER.csv columns; `ledger_csv()` prints them in that header's order.
Shared definitions: compute.py (features), events.py (events and bond types), observe.py (conditions,
outcomes, survival), tables.py (learnt tables, shrinkage, hiding), fit_tables.py (what the tables are
fitted on).
"""
from __future__ import annotations

import csv
import io

HEADER = ["name", "family", "group", "level", "status", "definition", "example", "rationale", "source", "inputs",
          "preset", "missing", "norm", "needs_rdkit", "needs_library", "leakage", "cost", "prior", "notes"]

_COMMON = dict(family="f1_qa_v2", level="pair", status="prototype", preset="f01", needs_rdkit=True,
               needs_library=True, leakage="oof", cost="low", prior=False,
               source="own; event definition after F3-cf (MAGMa, Ridder et al. 2012, method only); "
                      "likelihood ratio of learnt outcome tables",
               inputs="ms2_mzs|ms2_normalized_intensities|precursor_mz|adduct|ionization_mode|collision_energy_ev|"
                      "candidate smiles|learnt tables (training spectra)")

_LLR_DEF = ("Per used spectrum (f01 peaks below precursor-0.5 Da; merged spectra covered by singles skipped) "
            "and per depth-1 event of the candidate (acyclic single-bond cut or two-bond ring opening, typed by "
            "the two atoms' element/aromaticity/ring/degree/H/heteroatom-neighbour/carbonyl): outcome o = 0 "
            "absent, 1 weak (<10% of base peak), 2 strong, from the better of the two pieces matched as "
            "m_piece + h*m_H + carrier - w*H2O within the fragment window (|h| <= bonds cut). "
            "LLR_e = log p_true(o | type, condition) - log p_decoy(o | type, condition), condition = energy band "
            "(<30, 30-50, >=50 eV, merged) x ion class (protonated, metal, negative); tables shrunk fine -> "
            "coarse type -> condition (20 pseudo-counts); the candidate itself and the group's true structure "
            "removed from the tables.")

ROWS = [
    dict(name="ae_llr", group="llr",
         definition="Mean over used spectra of sum_e LLR_e. " + _LLR_DEF,
         example="Q3G [M+H]+ 20 eV with the 303.050 aglycone ion at 100%: the glycosidic O-C(anomeric) event "
                 "is strong, its learnt p_true(strong)/p_decoy(strong) is high, so it adds a positive term; "
                 "a 7-O isomer explains 303 by the same bond type but its C-ring openings predict pieces "
                 "that are absent",
         rationale="Probability of the observed cleavage pattern if the candidate is right, against if it is "
                   "a wrong same-formula structure, at the acquired energy and ion type. Same-formula "
                   "isomers (every NP-45 miss) share masses but not which bonds break where.",
         missing="NaN when no spectrum is usable or the candidate cannot be parsed or has > 120 heavy atoms",
         norm="nats, unbounded; larger is better",
         notes="NP-45 within-pool AUC 0.868 all / 0.807 same-formula; np_dev 0.869 / 0.782 (prototype tables, 710k spectra); Spearman 0.56-0.60 with cf_exp_int_d1 / cf_sc_metfrag_d1; add-one with the other three ae_ columns +0.325 on NP-45 (smoke, CPU, seed 11); no visible increment next to the full model (+0.009, CI -0.046 to +0.064); 3.5-3.9 ms per pair"),
    dict(name="ae_llr_hit", group="llr",
         definition="Mean over used spectra of the sum of LLR_e over events seen (o > 0). " + _LLR_DEF,
         example="as ae_llr, seen events only",
         rationale="Evidence from pieces that are present, weighted by how specific a sighting of that bond "
                   "type is for the right structure",
         missing="as ae_llr", norm="nats; larger is better",
         notes="NP-45 0.839 / 0.787; np_dev 0.813 / 0.750; part of ae_llr (ae_llr = hit + miss)"),
    dict(name="ae_llr_miss", group="llr",
         definition="Mean over used spectra of the sum of LLR_e over events not seen (o = 0). " + _LLR_DEF,
         example="a candidate with a labile ester whose acyl ion and complementary piece are both absent at "
                 "40 eV gets a negative term",
         rationale="Predicted-but-absent: labile bonds of a wrong candidate should have shown up at this "
                   "energy and ion type",
         missing="as ae_llr", norm="nats; larger (closer to 0 or positive) is better",
         notes="NP-45 0.830 / 0.761; np_dev 0.813 / 0.736; least correlated with F3-cf (Spearman 0.36-0.39 on NP-45); truth above the full model's top competitor in 63% of the 15 NP-45 misses (52% of 72 np_dev misses)"),
    dict(name="ae_llr_min", group="llr", status="dropped",
         notes="Dropped on design data (np_dev, 2026-10-17): within-pool Spearman 0.93 with ae_llr and lower "
               "AUC (iso 0.765 against 0.772); computed as ae_x_llr_min with extra=True",
         definition="Minimum over used spectra of the per-spectrum sum_e LLR_e. " + _LLR_DEF,
         example="a candidate that explains the [M+H]+ 20 eV spectrum but not the [M-H]- 40 eV one takes the "
                 "[M-H]- value",
         rationale="Consistency across the molecule's energies, adducts and polarities: the right structure "
                   "should explain every spectrum",
         missing="as ae_llr", norm="nats; larger is better"),
    dict(name="ae_lab_top_int", group="labile",
         definition="Mean over used spectra of the intensity (relative to base peak, 0 if absent) of the best "
                    "matching piece of the candidate's most labile event at that spectrum's condition "
                    "(largest 1 - p_true(absent); ties averaged)",
         example="Q3G at 20 eV [M+H]+: the most labile event is the glycosidic bond, its aglycone piece is the "
                 "base peak: 1.0",
         rationale="A candidate's weakest bond at this energy and ion type should give a visible fragment",
         missing="as ae_llr", norm="[0, 1]; larger is better",
         notes="NP-45 0.843 / 0.793; np_dev 0.792 / 0.714; Spearman 0.55 with cf_cut_cheap_recall"),
    dict(name="ae_surv_absz", group="survival", status="dropped",
         notes="Dropped on design data (2026-10-17): within-pool AUC 0.476 all / 0.518 iso on np_dev, "
               "0.581 / 0.543 on 300 E180; survival carries signal only at low energy (fitted slope -1.6 per "
               "log1p lability for [M+H]+ < 30 eV, about 0 at >= 30 eV); computed as ae_x_surv_absz",
         definition="Mean over spectra with a defined survival of |z|, z = (logit(clip(survival, .01, .99)) - "
                    "a_k - b_k log1p(L) - c_k log(precursor/300)) / sd_k; survival = precursor-window intensity "
                    "over all intensity <= precursor + window (f01); L = sum_e (1 - p_true(absent)) the "
                    "candidate's expected number of observed cleavages at condition k; (a, b, c, sd) per "
                    "condition by least squares on training structures, run query structures excluded",
         example="a precursor surviving at 60% at 20 eV is unlikely for a candidate with three labile "
                 "glycosidic and ester bonds: large |z|",
         rationale="Precursor survival at the acquired energy against the candidate's predicted lability",
         missing="NaN when no spectrum has a defined survival or no survival model exists",
         norm=">= 0; smaller is better"),
]

for r in ROWS:
    for k, v in _COMMON.items():
        r.setdefault(k, v)
    r.setdefault("notes", "")


def ledger_csv() -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=HEADER, lineterminator="\n")
    w.writeheader()
    for r in ROWS:
        w.writerow({k: r.get(k, "") for k in HEADER})
    return buf.getvalue()


if __name__ == "__main__":
    print(ledger_csv(), end="")
