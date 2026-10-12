"""Hand-laid diagrams: the pipeline, the three levels with their interface columns, and the harness stages.

Counts in the boxes come from the data passed in, never from literals.
"""
from __future__ import annotations

import textwrap

from .svg import FAMILY_LABEL, Svg, esc, text_width


def wrap(s: str, n: int) -> list[str]:
    return textwrap.wrap(s, n, break_long_words=False) or [""]


def fam_box(s: Svg, x, y, w, h, fam_key, title, lines, cls_fill):
    """A box with a coloured left edge for the family and text lines inside."""
    s.rect(x, y, w, h, "box", rx=6)
    s.rect(x, y, 7, h, cls_fill, rx=3)
    s.text(x + 16, y + 20, title, "t-strong", 13, "start", bold=True)
    for i, ln in enumerate(lines):
        s.text(x + 16, y + 38 + i * 15, ln, "", 11.5, "start")


def diagram_pipeline(n: dict, counts: dict) -> str:
    """n: facts for text. counts: ranker features per family."""
    W, H = 960, 520
    s = Svg(W, H, "Pipeline from spectra to a ranked list",
            "Flow diagram in three horizontal lanes. Test spectra feed the molecule-level families F1 and F2. A candidate pool feeds "
            "the candidate-level family F3 cs. The pair-level families F3 cf, F4 and F5 read both. The ranker reads all ranker "
            "features and writes up to 25 ranked SMILES per molecule. The labelled library feeds F5 with the truth hidden.",
            minw=860, label="pipeline")
    lane_y = [50, 196, 342]
    lane_h = [118, 118, 130]
    names = ["Molecule level", "Candidate level", "Pair level"]
    subs = ["one value set per molecule", "one value set per candidate", "one value set per molecule and candidate"]
    for y, h, nm, sb in zip(lane_y, lane_h, names, subs):
        s.rect(10, y - 14, W - 20, h + 8, "", rx=8, extra='fill="none" stroke-dasharray="3 5" class="axis"')
        s.text(22, y + 2, nm, "t-strong", 12.5, "start", bold=True)
        s.text(22 + text_width(nm, 12.5, True) + 10, y + 2, sb, "t-muted", 11, "start")
    # lane 1
    y = lane_y[0] + 14
    s.title_box(30, y, 150, 80, ["Test spectra", "1 to %s per molecule" % n["spectra_max"], "pooled per molecule"], "box-acc", 12)
    fam_box(s, 250, y, 250, 82, "f1_qa", "F1  qa_", ["Acquisition, precursor mass,", "adduct set, shape, energy series"], "f-qa")
    s.text(266, y + 74, f"{counts['f1_qa']} ranker features", "t-strong", 11.5, "start", bold=True)
    fam_box(s, 540, y, 250, 82, "f2_qc", "F2  qc_", ["Fragment m/z read as chemistry:", "losses, ions, isotopes, formula bounds"], "f-qc")
    s.text(556, y + 74, f"{counts['f2_qc']} ranker features", "t-strong", 11.5, "start", bold=True)
    s.arrow(180, y + 30, 248, y + 30)
    s.add(f'<path d="M105,{y} L105,{y - 8} L665,{y - 8} L665,{y - 1}" class="arrow" fill="none"/>')
    s.add(f'<path d="M665,{y - 1} l-4,-8 l8,0 Z" class="arrowhead"/>')
    # lane 2
    y2 = lane_y[1] + 14
    s.title_box(30, y2, 150, 80, ["Candidate pool", "per molecule", "built by the harness"], "box-acc", 12)
    fam_box(s, 250, y2, 250, 82, "f3_cs", "F3  cs_", ["Formula and structure descriptors,", "independent of any spectrum"], "f-cs")
    s.text(266, y2 + 74, f"{counts['f3_cs']} ranker features", "t-strong", 11.5, "start", bold=True)
    s.title_box(540, y2, 250, 80, ["Labelled library", "training spectra with structures", "truth hidden by an exclusion map"], "box", 11.5)
    s.arrow(180, y2 + 40, 248, y2 + 40)
    # lane 3
    y3 = lane_y[2] + 14
    fam_box(s, 30, y3, 205, 96, "f3_cf", "F3  cf_", ["Bonds of the candidate that", "can produce each peak"], "f-cf")
    s.text(46, y3 + 88, f"{counts['f3_cf']} ranker features", "t-strong", 11.5, "start", bold=True)
    fam_box(s, 255, y3, 205, 96, "f4_pm", "F4  pm_", ["Mass, isotopes, formula-level", "explanation, evidence checks"], "f-pm")
    s.text(271, y3 + 88, f"{counts['f4_pm']} ranker features", "t-strong", 11.5, "start", bold=True)
    fam_box(s, 480, y3, 205, 96, "f5_pl", "F5  pl_", ["Similarity to labelled spectra,", "analogs, count tables"], "f-pl")
    s.text(496, y3 + 88, f"{counts['f5_pl']} ranker features", "t-strong", 11.5, "start", bold=True)
    s.title_box(715, y3, 110, 96, ["Ranker", "gradient-boosted", "trees (LambdaMART)"], "box-acc", 11.5)
    s.title_box(845, y3, 95, 96, ["Ranked list", "up to %s" % n["max_guesses"], "SMILES"], "box-acc", 11.5)
    s.arrow(825, y3 + 48, 843, y3 + 48)
    s.arrow(685, y3 + 48, 713, y3 + 48)
    # evidence arrows into lane 3
    s.arrow(375, lane_y[0] + 14 + 82, 375, lane_y[2] + 8)          # F1/F2 evidence goes down to pair lane
    s.text(382, lane_y[1] - 4, "molecule evidence", "t-muted", 10.5, "start")
    s.arrow(665, lane_y[0] + 14 + 82, 665, lane_y[2] - 2)
    s.arrow(375 + 60, lane_y[1] + 14 + 82, 435, lane_y[2] + 8)
    s.text(446, lane_y[2] - 4, "candidate columns", "t-muted", 10.5, "start")
    s.add(f'<path d="M665,{lane_y[1] + 14 + 80} L665,{lane_y[2] - 2}" class="dash"/>')
    s.arrow(665, lane_y[2] + 6, 600, y3)                              # library to F5 (dashed look via label)
    s.text(676, lane_y[2] - 8, "labelled rows (truth hidden)", "t-muted", 10.5, "start")
    s.text(W / 2, H - 12, f"Ledger counts. {n['n_ranker']} ranker features in all: {n['n_mol']} molecule, {n['n_cand']} candidate, {n['n_pair']} pair.",
           "t-muted", 11.5, "middle")
    return s.render()


def diagram_levels(n: dict) -> str:
    W, H = 960, 430
    s = Svg(W, H, "Three levels and the interface columns between families",
            "Diagram. F1 and F2 work at the molecule level. F3 cs works at the candidate level. F3 cf, F4 and F5 work on pairs. "
            "Arrows name the columns that one family hands to another: calibration and adduct columns from F1 to F4, loss and ion "
            "columns and isotope ratios from F2 to F4, substructure counts and site columns from F3 cs to F4.",
            minw=860, label="levels")
    s.title_box(20, 40, 250, 130, ["Molecule level", "constant across the candidates", "of one molecule"], "box", 12.5)
    fam_box(s, 36, 100, 218, 60, "f1_qa", "F1  qa_", [f"{n['qa']} ranker features"], "f-qa")
    fam_box(s, 36, 170, 218, 60, "f2_qc", "F2  qc_", [f"{n['qc']} ranker features"], "f-qc")
    s.rect(20, 40, 250, 200, "", rx=8, extra='fill="none" class="axis"')
    s.title_box(20, 262, 250, 38, ["Candidate level"], "box", 12.5)
    fam_box(s, 36, 308, 218, 60, "f3_cs", "F3  cs_", [f"{n['cs']} ranker features"], "f-cs")
    s.rect(20, 262, 250, 116, "", rx=8, extra='fill="none" class="axis"')
    # pair level
    s.rect(560, 40, 380, 338, "", rx=8, extra='fill="none" class="axis"')
    s.text(576, 60, "Pair level: one row per molecule and candidate", "t-strong", 12.5, "start", bold=True)
    fam_box(s, 576, 76, 348, 62, "f4_pm", "F4  pm_", [f"{n['pm']} ranker features. Reads columns from F1, F2 and F3 cs."], "f-pm")
    fam_box(s, 576, 156, 348, 62, "f3_cf", "F3  cf_", [f"{n['cf']} ranker features. Reads spectra and the candidate only."], "f-cf")
    fam_box(s, 576, 236, 348, 62, "f5_pl", "F5  pl_", [f"{n['pl']} ranker features. Reads labelled library rows."], "f-pl")
    s.text(576, 330, "Within-query views (z-score, percentile, gap to best)", "t-muted", 11, "start")
    s.text(576, 346, "are made later for any pair column. They are not ledger rows.", "t-muted", 11, "start")
    # arrows with labels
    s.arrow(254, 130, 574, 100)
    s.text(300, 108, "calibration.json, qa_cmp_has_*, qa_sig_*", "t-muted", 11, "start")
    s.arrow(254, 200, 574, 112)
    s.text(300, 176, "qc_nl_<id>, qc_ion_<id>,", "t-muted", 11, "start")
    s.text(300, 190, "qc_iso_m1_ratio, qc_iso_m2_ratio", "t-muted", 11, "start")
    s.arrow(254, 338, 574, 122)
    s.text(330, 292, "cs_n_<id>, cs_ion_* site columns", "t-muted", 11, "start")
    s.text(280, 412, "The producer family owns each interface column. The consumer family codes against the column name.", "t-muted", 11.5, "start")
    return s.render()


def diagram_harness(stages: list[dict]) -> str:
    """stages: [{name, note, time}] in run order. Two rows of boxes with arrows."""
    per_row = (len(stages) + 1) // 2
    W = 960
    bw, bh, gx = 136, 112, 20
    x0 = (W - (per_row * bw + (per_row - 1) * gx)) / 2
    H = 20 + 2 * (bh + 46) + 24
    s = Svg(W, H, "Stages of the experiment harness", "Flow diagram of the harness stages in run order, from the toy run to the final holdout. "
            "Each box names the stage and gives the estimated time on the training laptop.", minw=860, label="harness")
    for i, st in enumerate(stages):
        r, c = divmod(i, per_row)
        x = x0 + c * (bw + gx)
        y = 20 + r * (bh + 46)
        s.rect(x, y, bw, bh, "box-acc" if st.get("key") else "box", rx=6)
        s.text(x + 10, y + 20, f"{st['name']}", "t-strong", 13, "start", bold=True)
        for j, ln in enumerate(wrap(st["note"], 19)[:3]):
            s.text(x + 10, y + 38 + j * 14, ln, "", 11, "start")
        tm = st.get("time") or ""
        if tm:
            tm = ("About " + tm) if tm[:1].isdigit() else tm[:1].upper() + tm[1:]
            for j, ln in enumerate(wrap(tm, 19)[:2]):
                s.text(x + 10, y + bh - 22 + j * 13, ln, "t-muted", 10.5, "start")
        if c < per_row - 1:
            s.arrow(x + bw + 2, y + bh / 2, x + bw + gx - 2, y + bh / 2)
    y1 = 20 + bh
    xe = x0 + (per_row - 1) * (bw + gx) + bw / 2
    xs = x0 + bw / 2
    s.add(f'<path d="M{xe},{y1 + 2} L{xe},{y1 + 23} L{xs},{y1 + 23} L{xs},{y1 + 44}" class="arrow" fill="none"/>')
    s.add(f'<path d="M{xs},{y1 + 46} l-4,-8 l8,0 Z" class="arrowhead"/>')
    s.text(W - 14, H - 6, "All times are estimates for the training laptop.", "t-muted", 11, "end")
    return s.render()
