"""Part 5: the six families, one section each."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import charts, mdhtml
from .data import FAMS, PREFIX, find_table, num, table_rows
from .mdhtml import plain
from .nodes import C, D, Fig, H, LIMIT, MD, NOTE, P, Raw, Section, Table, UL, Node
from .svg import FAMILY_LABEL, LEVEL_OF

TITLES = {
    "f1_qa": "F1 `qa_`: acquisition, precursor, spectrum shape and energy series",
    "f2_qc": "F2 `qc_`: fragment masses as chemistry",
    "f3_cs": "F3 `cs_`: descriptors of each candidate",
    "f3_cf": "F3 `cf_`: in-silico fragmentation",
    "f4_pm": "F4 `pm_`: label-free consistency",
    "f5_pl": "F5 `pl_`: evidence from labelled training rows",
}
REPORT_KEY = {"f1_qa": "f1", "f2_qc": "f2", "f3_cs": "f3cs", "f3_cf": "f3cf", "f4_pm": "f4", "f5_pl": "f5"}

WHAT = {
    "f1_qa": "F1 describes how the instrument measured a molecule and what its spectra look like as a whole. It reads only the test columns. It never reads a fragment m/z as chemistry. "
             "It writes the file `calibration.json`, the precursor error per adduct, which F4 reads.",
    "f2_qc": "F2 reads fragment m/z values as chemistry. It looks up neutral losses and diagnostic ions in a dictionary. It reads isotope peak distances, sub-formulas and the differences between peaks. "
             "Its output is evidence about the molecule, and it does not depend on any candidate.",
    "f3_cs": "F3 `cs_` describes each candidate by its formula, its skeleton, its ionisable sites, its labile bonds and its substructure counts. It does not read a spectrum. "
             "Four columns are priors. Three of them count how common a scaffold, a ring system or a formula is among the training structures. The fourth gives the highest similarity to a training structure.",
    "f3_cf": "F3 `cf_` breaks the bonds of a candidate in silico. It asks which observed peaks the pieces can explain. "
             "It cuts one bond or opens one ring, and it cuts up to two such events. It adds hydrogen shifts and scores the explanation with weights from MetFrag and MAGMa.",
    "f4_pm": "F4 checks how well a candidate agrees with the spectra. It never reads a training label. It covers the precursor mass error per adduct, the isotope pattern and the explanation of peaks by sub-formulas. "
             "It covers evidence for and against substructures, the adduct against the ionisable sites and the context of the candidate pool.",
    "f5_pl": "F5 moves evidence from labelled training rows to a candidate. It compares the spectra with the reference spectra of the candidate and judges whether a library hit is real. "
             "It copies labels from spectral neighbours (analogs) and counts fragment bins against substructures.",
}
WHY = {
    "f1_qa": ["The adduct set shows which ionisable sites a molecule has. A molecule with an ammonium adduct rarely contains nitrogen, and a molecule with a deprotonated ion often has an acid group.",
              "The precursor mass gives a neutral mass estimate, a mass defect and a parity. The parity of the nominal mass equals the parity of the nitrogen count.",
              "Shape features count peaks and place the intensity. Breakdown features follow them across collision energies. They separate molecules that fragment easily from molecules that do not.",
              "Agreement features compare the spectra of one molecule with each other. The neutral-loss pattern of the two polarities is one example."],
    "f2_qc": ["A loss of a hexose from the precursor says that the molecule carries a sugar. A candidate without a sugar then loses support.",
              "Isotope peaks show chlorine, bromine and sulfur. Sub-formula bounds show the least number of nitrogen and oxygen atoms.",
              "Most dictionary columns are interface columns. They matter through F4, which scores each one against the groups that a candidate carries.",
              "F2 measured the fragment mass error and the isotope transmission of the instrument. The other families use both results."],
    "f3_cs": ["Substructure counts let F4 check an observed loss against the groups that a candidate carries.",
              "Ionisation columns give the strongest basic site and the strongest acidic site. They tell the ranker which adducts a candidate can form.",
              "Skeleton and formula columns give the size and the shape of a candidate. The candidates of one molecule differ in these columns.",
              "The prior columns carry popularity-like information. The owner must ablate them as one group with the other priors."],
    "f3_cf": ["Fragmentation is sensitive to connectivity. It is one of the few signals that separate isomers with the same formula.",
              "Participants report that fragmentation helped after formula-based signals stopped gaining, and that candidates with fewer cleavages scored better.",
              "The family offers three nested views of explained intensity. A narrow view separates isomers better, and a wide view covers more intensity.",
              "Each feature is cheap enough for a full pool of a few thousand candidates per molecule."],
    "f4_pm": ["Mass and formula features rank formulas. They have the same value for all isomers of one formula.",
              "The evidence map ranks isomers when the spectrum shows a group. A loss that shows a sugar supports a candidate with a sugar and counts against a candidate without one.",
              "The adduct columns compare the observed adducts with the sites of a candidate. The pool columns tell the ranker how crowded a formula is.",
              "The weights of the evidence map are constants that the team measured. The ranker can still learn its own weights from the per-chemistry columns."],
    "f5_pl": ["Library matching is the strongest signal when the truth has a reference spectrum.",
              "The hit columns decide whether a library hit is real. They use margins over other structures in the mass window. The public pipeline uses one threshold for this decision.",
              "The analog and count-table columns carry information from similar structures to a candidate that has no reference.",
              "Every feature that reads labelled rows leaves out the structure of the candidate itself. The harness must pass an exclusion map for every row."],
}
UNVERIFIED = {
    "f1_qa": ["The precursor calibration can differ in the hidden test. The processing of the hidden test is not public. In the public code, one calibrator moves precursors and fragments together.",
              "The survival estimate for merged spectra with two energies rests on few pairs.",
              "The public code does not state the collision gas, the isolation width or the way the instrument sets the energy. So the team built no centre-of-mass energy feature.",
              "Features of the rare adducts rest on few molecules.",
              "The energy sets of the hidden test are unknown. If most molecules have only one merged spectrum, the breakdown group is mostly missing."],
    "f2_qc": ["The hidden test can carry the electron-mass offset or not. Detectors are safe either way at the floor of the tolerance, but a likelihood on residuals needs the value.",
              "All isotope transmission numbers come from two Enveda sources. Another isolation width changes them.",
              "Sulfate esters, N-acetylhexosamines and malonyl esters have no timsTOF carrier in training. Their detectors rest on the literature and on other instruments.",
              "The truth groups used for validation are SMARTS patterns that F2 wrote. They are narrow in places.",
              "Several ion assignments come from papers that the agent read only as abstracts."],
    "f3_cs": ["Test molecules and a read of the matches verify the rare groups. No timsTOF spectra verify them.",
              "The prior columns were never tested on candidates outside training. On the sample every candidate is a training structure.",
              "The code computes descriptors on the SMILES as stored. A small share of molecules differ from the canonical tautomer of the metric.",
              "Three groups pass the sample rule only narrowly, and they put the family at its ceiling.",
              "The agent recorded three design limits and left them alone: C-glycosides need an aromatic anchor, glucuronides are O-linked only, and prenyl has no sulfur form."],
    "f3_cf": ["The natural-product numbers are the ones to trust. A pool with PubChem and COCONUT isomers as decoys gives more information than this sample.",
              "The agent tuned the matching settings on the same molecules that the tables report. The tables are tuning records.",
              "The two error features depend on the electron-mass switch. They are the columns most exposed to calibration.",
              "A candidate above the heavy-atom cap has no value. The hidden test is not expected to reach the cap.",
              "The rarity-weighted score depends on the pool. Recompute it when the candidate source changes."],
    "f4_pm": ["The evidence-map weights are constants that the team derived from labels of training structures. Nobody refitted them per fold, and the carriers come mostly from other instruments.",
              "Rare chemistries are not measured on timsTOF.",
              "Each per-chemistry AUC rests on few molecules, so none of them ranks one chemistry above another.",
              "The pool of the sample is not the hidden pool. Every absolute AUC changes with a PubChem pool.",
              "A wrong calibration at run time is the largest risk for the mass features.",
              "The M+2 gate follows F2 and was not checked for each spectrum."],
    "f5_pl": ["Nothing ran on the full training file. The tables, neighbourhoods, times and memory sizes at full size are extrapolations.",
              "Only one Enveda-180 truth has a reference from another library. So the class-1 numbers describe about two hundred common natural products.",
              "The error rate of the public rule was not reproduced. The report measures the F5 similarity.",
              "The code flags library hygiene problems and does not remove them. Mass-inconsistent rows, identical spectra and labels that conflict stay in the library.",
              "The code computes fingerprints on the SMILES as given, and not on the canonical tautomer.",
              "If no hidden molecule is in Enveda-180, a high similarity to a timsTOF reference is always a wrong hit."],
}
DROP_CLASSES = [("redundant", r"redundan|Spearman 0\.9[7-9]|Spearman 1\.0|near-copy|duplicate|constant multiple", "Redundant with a kept feature"),
                ("few", r"coverage|too few|fires for|few molecules|under 2%|rare|no carrier", "Too few molecules to validate"),
                ("constant", r"constant|dead", "Constant on the sample"),
                ("replaced", r"replaced|superseded|folded|merged with|cut as a column|cut as columns", "Replaced, merged or cut as a column"),
                ("nosignal", r"no signal|no association|nothing|no effect|weak|confounded", "No signal"),
                ("mechanism", r"mechanism|contradict|wrong direction|artefact|artifact|energy-driven|unstable|not measurable|unsupported|source artefact|processing check", "The mechanism did not hold, or the value follows the acquisition")]


def classify_drop(note: str) -> str:
    for key, rx, label in DROP_CLASSES:
        if re.search(rx, note, re.I):
            return label
    return "Other reason"


def section_text(R, key: str, heading: str) -> str:
    t = R.inp.text(key)
    m = re.search(r"^## " + re.escape(heading) + r"\n(.*?)(?=^## |\Z)", t, flags=re.S | re.M)
    return m.group(1).strip() if m else ""


def parse_convincing(body: str):
    """The numbered items under the most and least convincing headings of an F1 or F2 report."""
    strong, weak, cur = [], [], None
    for ln in body.split("\n"):
        low = ln.lower()
        if "least convincing" in low:
            cur = weak
        elif "most convincing" in low:
            cur = strong
        m = re.match(r"^\s*\d+\.\s+(.*)$", ln)
        if m and cur is not None:
            cur.append(m.group(1).strip())
    return strong, weak


class MDBlock(Node):
    """A block of source Markdown shown as it is, with a label."""

    def __init__(self, md: str, label: str):
        self.md, self.label = md, label

    def render(self, ctx):
        body, _ = mdhtml.convert(self.md, prefix="", heading_shift=3, link_map=mdhtml.ext_only)
        return (f'<details class="twin"><summary>{self.label}</summary><div class="srcbanner">Source text from the family report. It is not written to the standard.</div>'
                f'<div class="appendix-body">{body}</div></details>')


def top_bottom(R, fam: str):
    a = R.d.audit
    p = a[(a.family == fam)].copy()
    for reg in ("c2", "c1s"):
        p["sep_" + reg] = (p["auc_isomer_" + reg] - 0.5).abs()
    return p


def cs_table(R):
    """Parse the F3 cs report table of ranker features for the strongest and weakest descriptors."""
    t = find_table(R.inp.text("f3cs"), "Feature", "Group", "Cand %")
    rows = []
    for r in t["rows"]:
        iso = num(r[5])
        rows.append((plain(r[0]), plain(r[1]), num(r[2]), num(r[3]), num(r[4]), iso))
    return rows


def register(R):
    st = find_table(R.inp.text("ledger_md"), "Family", "Ranker features")
    for r in st["rows"]:
        fam = plain(r[0])
        if fam in PREFIX:
            R.fact(f"tests_{PREFIX[fam]}", int(num(r[4])), "features/LEDGER.md: state table, column Tests")
    R.fact("tests_features", sum(int(num(r[4])) for r in st["rows"] if plain(r[0]) in PREFIX), "features/LEDGER.md: sum of the column Tests")
    R.grab("tests_all", "exp_readme", r"(\d+) tests pass", cast=int)
    R.fact("tests_harness", R.F["tests_all"] - R.F["tests_features"], "computed: all tests minus the feature tests")
    cnt = [R.d.count(f, "verified_local") for f in FAMS]
    R.fact("n_fam_min", min(cnt), "features/LEDGER.csv: smallest ranker count of a family")
    R.fact("n_fam_max", max(cnt), "features/LEDGER.csv: largest ranker count of a family")


def family_section(R, fam: str):
    d = R.d
    led = d.led[d.led.family == fam]
    pref = PREFIX[fam]
    groups = led.groupby("group").status.value_counts().unstack(fill_value=0)
    for c in ("verified_local", "interface", "dropped"):
        if c not in groups:
            groups[c] = 0
    groups = groups.sort_values(["verified_local", "interface"], ascending=False)
    grow = [[D(g), int(r.verified_local), int(r.interface), int(r.dropped)] for g, r in groups.iterrows()]
    state = {plain(r["Family"]): r for r in d.charter_state}
    cost_cell = plain(state[fam]["Cost on the sample"]) if fam in state else ""
    kids = [H(3, TITLES[fam], f"fam-{fam}"), P(WHAT[fam]),
            P("The family has {n_" + pref + "_ranker} ranker features, {n_" + pref + "_interface} interface columns and {n_" + pref + "_dropped} dropped rows. "
              "It works at the " + LEVEL_OF[fam] + " level. The cost on the sample is " + "`" + cost_cell + "`" + ". {tests_" + pref + "} tests cover it."),
            P("Why the family helps:", cls="small"),
            UL(WHY[fam]),
            Table(["Group", "Ranker features", "Interface columns", "Dropped rows"], grow,
                  caption="Rows of the family by group and status. Source: features/LEDGER.csv.")]
    # evidence
    if fam in ("f1_qa", "f2_qc"):
        body = section_text(R, REPORT_KEY[fam], "Most and least convincing")
        strong, weak = parse_convincing(body)
        kids += [P("A decoy test cannot score molecule-level features. The family report judges them against structure properties. "
                   "The tables show the first three of its strongest and of its weakest features, with the evidence that the report gives.")]
        if strong:
            kids += [Table(["Rank", "Strongest feature and evidence (report text)"], [[i + 1, MD(x)] for i, x in enumerate(strong[:3])], caption="The three strongest features of the family, from the family report.")]
        if weak:
            kids += [Table(["Rank", "Weakest feature and evidence (report text)"], [[i + 1, MD(x)] for i, x in enumerate(weak[:3])], caption="The three weakest features of the family, from the family report.")]
        kids += [MDBlock(body, "Open the full lists of strongest and weakest features, with numbers (source text)")]
    elif fam == "f3_cs":
        rows = cs_table(R)
        strong = sorted(rows, key=lambda x: -abs(x[5] - 0.5))[:6]
        weak = sorted(rows, key=lambda x: abs(x[5] - 0.5))[:6]
        mk = lambda rs: [[C(r[0]), D(r[1]), D(f"{r[2]:.1f}"), D(f"{r[3]:.1f}"), D(f"{r[4]:.3f}"), D(f"{r[5]:.3f}")] for r in rs]
        kids += [P("A single candidate descriptor separates the truth from decoys only through what the spectrum says about the chemistry. So the descriptors are weak on their own. "
                   "Their value is in the crosses that F4 makes with observed losses."),
                 Table(["Feature", "Group", "Candidates with a value (%)", "Truths with a value (%)", "AUC, all decoys", "AUC, same-formula decoys"], mk(strong),
                       caption="The six descriptors that differ most from 0.5 against same-formula decoys. Source: the F3 cs report, from the sample."),
                 Table(["Feature", "Group", "Candidates with a value (%)", "Truths with a value (%)", "AUC, all decoys", "AUC, same-formula decoys"], mk(weak),
                       caption="The six descriptors closest to 0.5 against same-formula decoys. Source: the F3 cs report.")]
    else:
        p = top_bottom(R, fam)
        have = p.dropna(subset=["auc_isomer_c1s"])
        def row(r, reg):
            ai, aa, n = r[f"auc_isomer_{reg}"], r[f"auc_all_{reg}"], r[f"n_isomer_mol_{reg}"]
            return [C(r.feature), D(r.group), D(f"{r.coverage * 100:.0f}%"), D(f"{ai:.3f}"), D(f"{aa:.3f}"), D(f"{int(n)}")]
        hdr = ["Feature", "Group", "Coverage", "AUC, same-formula decoys", "AUC, all decoys", "Molecules"]
        s1 = have.sort_values("sep_c1s", ascending=False).head(6)
        kids += [Table(hdr, [row(r, "c1s") for _, r in s1.iterrows()], caption="Strongest features in the class-1 regime, by the distance of the AUC from 0.5.")]
        h2 = p.dropna(subset=["auc_isomer_c2"])
        if len(h2):
            s2 = h2.sort_values("sep_c2", ascending=False).head(6)
            kids += [Table(hdr, [row(r, "c2") for _, r in s2.iterrows()], caption="Strongest features in the class-2 regime, by the distance of the AUC from 0.5.")]
        weak = have[have.coverage >= 0.5].sort_values("sep_c1s").head(6)
        kids += [Table(hdr, [row(r, "c1s") for _, r in weak.iterrows()],
                       caption="Features closest to 0.5 in the class-1 regime, among those with a value in at least half of the rows.")]
        if fam == "f4_pm":
            kids += [P("Many F4 features sit at 0.5 against same-formula decoys by construction. Isomers share their value. The audit part counts them.")]
    # dropped
    dr = led[led.status == "dropped"].copy()
    if len(dr):
        dr["why"] = dr.notes.map(classify_drop)
        cnt = dr.why.value_counts()
        crow = [[D(k), int(v)] for k, v in cnt.items()]
        drows = [[C(r.name), D(r.notes if len(r.notes) <= 330 else r.notes[:327] + "...")] for r in dr.itertuples()]
        kids += [P("The family dropped {n_" + pref + "_dropped} rows after measurement. The table sorts the reasons by words in the ledger note. The sort is rough."),
                 Table(["Reason", "Rows"], crow, caption="Dropped rows by reason."),
                 Raw('<details class="twin"><summary>Open the dropped rows with their ledger notes (source text)</summary>')]
        kids.append(Table(["Row", "Ledger note"], drows, caption=None))
        kids.append(Raw("</details>"))
    kids += [P("What the work did not verify:", cls="small"), UL(UNVERIFIED[fam])]
    src = led.groupby("source").size().sort_values(ascending=False)
    srows = [[D(s if len(s) <= 700 else s[:697] + "..."), int(n)] for s, n in src.items()]
    kids += [Raw('<details class="twin"><summary>Open the sources of the family ({n} different source texts, from the ledger)</summary>'.format(n=len(srows))),
             Table(["Source text of the ledger row", "Rows"], srows), Raw("</details>")]
    return kids


def build(R) -> Section:
    d = R.d
    counts = {f: {"ranker": d.count(f, "verified_local"), "interface": d.count(f, "interface"), "dropped": d.count(f, "dropped")} for f in FAMS}
    fig = charts.chart_counts(counts)
    kids = [
        P("The work has {n_families} families. Each family has one prefix, one level and one owner. "
          "This part describes each family. It says what the family measures and why the family helps. It shows the groups, the strongest and weakest features and the dropped rows. It lists what the work did not verify."),
        Fig(fig, "Ranker features per family range from {n_fam_min} to {n_fam_max}, and F4 dropped the most rows",
            "Horizontal bars, one per family, split into ranker features, interface columns and dropped rows. The numbers sit at the right of each bar.",
            "Data: features/LEDGER.csv, {n_ledger} rows. The status shows the use of a row. A ranker feature goes to the ranker. An interface column goes to F4 only. A dropped row stays in the ledger with its reason.",
            id="fig-counts-family"),
        Table(["Level", "Ranker features", "Families"], [
            ["Molecule", int(R.F["n_mol"]), Raw("F1 <code>qa_</code>, F2 <code>qc_</code>")],
            ["Candidate", int(R.F["n_cand"]), Raw("F3 <code>cs_</code>")],
            ["Pair", int(R.F["n_pair"]), Raw("F3 <code>cf_</code>, F4 <code>pm_</code>, F5 <code>pl_</code>")]],
            caption="Ranker features by level. A molecule-level feature has the same value for all candidates of a molecule."),
    ]
    for fam in FAMS:
        kids += family_section(R, fam)
    return Section("families", "The six feature families", kids)
