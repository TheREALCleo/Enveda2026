"""Part 7: the audit of the ranker features on the sample."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import charts
from .data import FAMS, PREFIX
from .mdhtml import plain
from .nodes import C, D, DECISION, Fig, H, LIMIT, MD, NOTE, P, Raw, Section, Table, UL
from .svg import FAMILY_LABEL

BANDS = [(0.99, 1.01, "99% or more"), (0.80, 0.99, "80% to under 99%"), (0.20, 0.80, "20% to under 80%"), (0.0, 0.20, "under 20%")]


def parse_audit_log(R):
    """Pairs of features whose absolute Spearman reaches the threshold, from the git-ignored audit log."""
    d = R.inp["audit_log"]
    if not d.exists:
        return None
    out: dict[tuple[str, str], dict] = {}
    regime = None
    for ln in d.text.split("\n"):
        m = re.match(r"^== (class1_strict|class2):", ln)
        if m:
            regime = "c1s" if m.group(1) == "class1_strict" else "c2"
            continue
        m = re.match(r"^\s+(\(same family\)\s+)?(\d\.\d{3})\s+(\S+)\s+<->\s+(\S+)\s*$", ln)
        if m and regime:
            same = bool(m.group(1))
            key = (m.group(3), m.group(4))
            out.setdefault(key, {"same": same})[regime] = float(m.group(2))
    return out


def resolution(R, a: str, b: str) -> str:
    led = R.d.led.set_index("name")
    for n in (b, a):
        if n in led.index:
            note = str(led.loc[n, "notes"])
            m = re.search(r"(Cross-family audit[^.]*\.|Audit 2026[^.]*\.|Spearman 0\.\d+ with[^.]*\.)(.*)", note)
            if m:
                txt = (m.group(1) + m.group(2)).strip()
                return txt[:420] + ("..." if len(txt) > 420 else "")
            if note.strip():
                return note.strip()[:300]
    return ""


def register(R):
    F = R.F
    g = R.grab
    g("bc_f4", "ledger_md", r"That is by construction for about (\d+) of them", cast=int)
    g("bc_ctx", "ledger_md", r"About (\d+) are molecule-level context", cast=int)
    g("bc_rest", "ledger_md", r"The remaining (\d+) or so are per-chemistry", cast=int)
    g("bc_auc", "ledger_md", r"\(up to (0\.\d+) AUC against other-formula decoys\)", cast=float)
    g("cross_pairs", "ledger_md", r"(\w+) cross-family pairs reach an absolute Spearman of 0\.97 on the pair grid")
    g("same_pairs", "ledger_md", r"(\w+) same-family pairs reach 0\.97")
    g("spearman_thr", "ledger_md", r"absolute Spearman of (0\.\d+) or more on the sample", cast=float)
    pairs = parse_audit_log(R)
    if pairs is not None:
        cross = [k for k, v in pairs.items() if not v["same"]]
        same = [k for k, v in pairs.items() if v["same"]]
        F.add("log_cross", len(cross), "data/fe_sample/audit.log: cross-family pairs in the final audit")
        F.add("log_same", len(same), "data/fe_sample/audit.log: same-family pairs in the final audit")


def sep_table(R):
    a = R.d.audit
    pair = R.d.audit_pairs()
    sig = R.F["auc_sig"]
    tol = R.F["auc_silent_tol"]
    rows = []
    for fam in FAMS:
        sub = a[a.family == fam]
        p = pair[pair.family == fam]
        if p.empty:
            rows.append([D(FAMILY_LABEL[fam]), len(sub), D("-"), D("-"), D("-"), D("-"), D("-")])
            continue
        s2 = (p.auc_isomer_c2 - 0.5).abs()
        s1 = (p.auc_isomer_c1s - 0.5).abs()
        silent = (s1 <= tol + 1e-9) & ((s2 <= tol + 1e-9) | s2.isna())
        rows.append([D(FAMILY_LABEL[fam]), len(sub), len(p), int(s2.notna().sum()), int((s2 >= sig - 1e-9).sum()),
                     int((s1 >= sig - 1e-9).sum()), int(silent.sum())])
    return rows


def build(R) -> Section:
    d, F = R.d, R.F
    a = d.audit
    pair = d.audit_pairs()
    sig, tol = F["auc_sig"], F["auc_silent_tol"]
    # ---- figures
    fig_dots = charts.chart_auc_dots(pair.assign(), [("auc_isomer_c2", "Class-2 regime: every spectrum of the true structure hidden"),
                                                     ("auc_isomer_c1s", "Class-1 regime: only the spectra from the source of the molecule hidden")])
    art = set(F["artefact_names"].split(", "))
    def top(col):
        p = pair[~pair.feature.isin(art)].dropna(subset=[col]).copy()
        p["sep"] = (p[col] - 0.5).abs()
        p = p.sort_values("sep", ascending=False).head(12)
        return [(r.feature, r.family, float(getattr(r, col))) for r in p.itertuples()]
    fig_top = charts.chart_strongest([("Class-2 regime: twelve strongest pair features", top("auc_isomer_c2")),
                                      ("Class-1 regime: twelve strongest pair features", top("auc_isomer_c1s"))])
    bands = {}
    for fam in FAMS:
        c = a[a.family == fam].coverage
        bands[fam] = [int(((c >= lo) & (c < hi)).sum()) for lo, hi, _ in BANDS]
    fig_cov = charts.chart_coverage(bands, [b[2] for b in BANDS])
    n_low = int((a.coverage < 0.2).sum())
    # ---- tables
    low = a[a.coverage < 0.2].sort_values("coverage")
    low_rows = [[C(r.feature), D(FAMILY_LABEL[r.family]), D(f"{r.coverage * 100:.1f}%"), D(r.group)] for r in low.itertuples()]
    pairs = parse_audit_log(R)
    pair_rows = []
    if pairs:
        for (x, y), v in sorted(pairs.items(), key=lambda kv: -max(kv[1].get("c2", 0), kv[1].get("c1s", 0))):
            pair_rows.append([C(x), C(y), "same family" if v["same"] else "across families",
                              D(f'{v["c2"]:.3f}' if "c2" in v else "-"), D(f'{v["c1s"]:.3f}' if "c1s" in v else "-"),
                              MD(resolution(R, x, y))])
    silent = pair[((pair.auc_isomer_c1s - 0.5).abs() <= tol + 1e-9) & (((pair.auc_isomer_c2 - 0.5).abs() <= tol + 1e-9) | pair.auc_isomer_c2.isna())]
    bygroup = silent.groupby(["family", "group"]).size().reset_index(name="n").sort_values(["family", "n"], ascending=[True, False])
    sil_rows = [[D(FAMILY_LABEL[r.family]), D(r.group), int(r.n), Raw(", ".join(f"<code>{x}</code>" for x in silent[(silent.family == r.family) & (silent.group == r.group)].feature))]
                for r in bygroup.itertuples()]
    kids = [
        P("The audit ran on the sample after all families finished. It builds every ranker feature for every pair in both regimes. "
          "Then it checks for dead features, for duplicates and for features that carry no signal."),
        H(3, "Dead, constant and missing features", "audit-dead"),
        P("No ranker feature is constant or missing everywhere. The smallest number of unique values is {n_unique_min}. No feature has an infinite value."),
        P("{n_cov_low} features have a value for fewer than {cov_low_pct} percent of the rows. {n_cov_thin} of them has a value for fewer than {cov_thin_pct} percent."),
        P("These {n_cov_low} features are conditional. They exist only for molecules with a particular observation, for example a given adduct. "
          "The charter states the same count: {charter_cov_low}."),
        Table(["Feature", "Family", "Coverage", "Group"], low_rows, caption="Ranker features with a value for under {cov_low_pct} percent of the rows. Source: features/AUDIT.csv."),
        Fig(fig_cov, "Most ranker features have a value for nearly every row",
            "Horizontal bars, one per family, split by the share of rows that have a value. The darkest band holds the features with a value in nearly every row.",
            "Data: features/AUDIT.csv, {n_audited} ranker features, built on the sample (seed {sample_seed}) in the class-2 regime. Coverage can differ by regime only for features that read labelled rows.",
            id="fig-coverage"),
        H(3, "Near-duplicates", "audit-dup"),
        P("A pair of features with an absolute Spearman correlation of {spearman_thr} or more counts as a duplicate. The charter rule says to drop one or to justify both in one line. "
          "The audit found {cross_pairs} pairs across families and {same_pairs} pairs inside a family on the pair grid."),
        UL(["One cross-family pair was a true duplicate. The candidate feature `cs_f_rel_mass_defect` repeated the molecule feature `qa_prec_rmd_ppm`. The audit dropped it.",
            "Three cross-family pairs remain. Each one is an F4 adduct feature that equals an F3 site descriptor on the molecules where it has a value. They stay, because the condition is the feature. Each ledger note says so.",
            "The same-family pairs stay with a justification in the notes. In most of them the high correlation comes from shared zeros."]),
        (Table(["Feature A", "Feature B", "Kind", "Spearman, class 2", "Spearman, class 1", "Resolution (ledger note, unedited)"], pair_rows,
               caption="Pairs at or above the threshold in the last audit. Source: the audit log of the sample, and the ledger notes.")
         if pair_rows else NOTE("The audit log was not found, so this report does not list the pairs. The log sits in the folder data/fe_sample, which git ignores.")),
        H(3, "Which pair features separate the truth from same-formula decoys", "audit-sep"),
        P("The strongest test of a pair feature is the within-molecule AUC against decoys with the same molecular formula. Those decoys are the isomers that the ranker must separate. "
          "A feature separates the truth when its AUC differs from {auc_half} by at least {auc_sig:.2f}."),
        P("In the class-2 regime, {n_c2_sig} of {n_pair_audited} pair features separate the truth. In the class-1 regime, {n_c1s_sig} do. "
          "{n_c2_noauc} pair features have no class-2 AUC. They are library features that need the reference spectra of the truth, and the class-2 regime hides those spectra."),
        Table(["Family", "Ranker features", "Pair features", "With a class-2 AUC", "Separating, class 2", "Separating, class 1", "Near {auc_half} in both"], sep_table(R),
              caption="Separation counts by family. A feature separates the truth when its AUC differs from {auc_half} by at least {auc_sig:.2f}. Near {auc_half} means within {auc_silent_tol} in class 1 and, where defined, in class 2."),
    ]
    kids += [
        P("The charter states other counts: {charter_c2_sig} and {charter_c1s_sig}. The audit file gives {n_c2_sig} and {n_c1s_sig} by the rule above. "
          "The files do not explain the difference of two in each regime. Rounded values or an earlier run of the audit can cause it."),
        Fig(fig_dots, "Fragmentation and library features spread far from 0.5, and label-free features stay near it",
            "Two panels of dot plots. In each panel, one row per pair family shows one dot per feature. Dots far from the line at {auc_half} separate the truth from same-formula decoys.",
            "Data: features/AUDIT.csv, pair features only, built on the sample (seed {sample_seed}). The AUC of a feature is the mean over molecules of the chance that the truth has a higher value than a same-formula decoy. "
            "A sample diagnostic. It is not MRR@25.", id="fig-auc-dots", minw=680),
        Fig(fig_top, "Fragmentation scores lead in the class-2 regime, and library similarity leads in the class-1 regime",
            "Horizontal bars from 0.5 to the AUC, for the twelve strongest pair features in each regime. The chart leaves out the five features that identify the truth by missing references.",
            "Data: features/AUDIT.csv, built on the sample (seed {sample_seed}). The class-2 panel has no library-hit features, because they need the truth spectra. Tuning records, not validation.",
            id="fig-strongest", minw=680),
        H(3, "Features that sit at 0.5 by construction", "audit-silent"),
        P("{n_silent} pair features sit within {auc_silent_tol} of {auc_half} against same-formula decoys in both regimes. The charter explains most of them."),
        UL(["About {bc_f4} are F4 features of mass, isotope and formula-level explanation. They have the same value for all isomers of one formula. They rank formulas. They reach up to {bc_auc} AUC against decoys of other formulas.",
            "About {bc_ctx} are molecule-level context columns. Their value is the same for every candidate of a molecule.",
            "The remaining {bc_rest} or so are per-chemistry agreement columns. They fire on too few sample molecules to measure."]),
        P("The file features/AUDIT.csv shows which is which. The table below counts the features by family and group. Keep these features. They matter for the ranker as context and for the other-formula part of the pool."),
        Table(["Family", "Group", "Features", "Names"], sil_rows, caption="Pair features within the tolerance of {auc_half} in both regimes, by family and group."),
        LIMIT("The audit used decoys that are training structures. Every decoy has library spectra, and its formula is close to the truth. "
              "A real pool from PubChem and COCONUT will change the absolute AUC of every feature. Treat the audit as a check for faults, and use the harness for any ranking of features."),
    ]
    return Section("audit", "The audit of the ranker features", kids)
