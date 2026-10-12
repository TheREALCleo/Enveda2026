"""Part 6: findings that cut across the families."""
from __future__ import annotations

import re

import numpy as np

from . import charts
from .data import PREFIX, find_table, num, table_rows
from .mdhtml import plain
from .nodes import DECISION, DL, Fig, H, LIMIT, NOTE, P, Raw, Section, Table, UL, WARN
from .svg import FAMILY_LABEL


def register(R):
    g, tc, F = R.grab, R.tablecell, R.F
    # 1. electron mass
    g("gap_mda", "f1", r"has median \+(0\.\d+) mDa \(MAD", cast=float)
    g("gap_n", "f1", r"For the (\d+) sample molecules seen in both polarities", cast=int)
    g("em_mda", "f1", r"The electron mass is (0\.\d+) mDa", cast=float)
    tc("prec_pos_mda", "f1", ("Adduct", "offset ppm"), {"Adduct": "positive, all"}, "offset mDa", float)
    tc("prec_neg_mda", "f1", ("Adduct", "offset ppm"), {"Adduct": "negative, all"}, "offset mDa", float)
    tc("prec_pos_ppm", "f1", ("Adduct", "offset ppm"), {"Adduct": "[M+H]+"}, "offset ppm", float)
    for nm, src, mode in (("frag_e180_pos", "enveda-180", "positive"), ("frag_e180_neg", "enveda-180", "negative"),
                          ("frag_np_pos", "enveda-np-examples", "positive"), ("frag_np_neg", "enveda-np-examples", "negative")):
        tc(nm, "f2", ("Source", "Mode", "Peaks"), {"Source": src, "Mode": mode}, "Median (mDa)", float)
    g("na_neutral", "f1", r"SODIUM_MAYBE_MZ = (22\.\d+)")
    g("na_ion", "f1", r"Na\+ is (22\.\d+)")
    g("thread_staff", "ledger_md", r"\(thread (\d{6})\)")
    g("gap_min_mol", "ledger_md", r"It needs (\d+) molecules seen in both polarities")
    g("placeholder_gap", "f4", r"\+(0\.\d+) mDa on the placeholder, n = \d+", cast=float)
    g("placeholder_n", "f4", r"\+0\.\d+ mDa on the placeholder, n = (\d+)", cast=int)
    F.add("frag_gap_e180", round(F["frag_e180_pos"] - F["frag_e180_neg"], 3), "difference of two cells of the F2 table")
    F.add("frag_gap_np", round(F["frag_np_pos"] - F["frag_np_neg"], 3), "difference of two cells of the F2 table")
    F.add("prec_gap", round(F["prec_pos_mda"] - F["prec_neg_mda"], 3), "difference of two cells of the F1 table")
    # 2. merged spectra
    g("merged_cases", "f1", r"For the (\d+) merged spectra whose energies all exist as singles", cast=int)
    g("merged_cos", "f1", r"has median (1\.\d+) \(10th percentile", cast=float)
    g("merged_p10_e180", "f1", r"10th percentile (0\.\d+) for `enveda-180`", cast=float)
    g("merged_p10_np", "f1", r"for `enveda-180`, (0\.\d+) for `enveda-np-examples`", cast=float)
    g("np_merged_only", "f1", r"(\d+) of the \d+ natural-product molecules have merged spectra only", cast=int)
    g("np_molecules", "f1", r"\d+ of the (\d+) natural-product molecules have merged spectra only", cast=int)
    g("lib_redundant", "f5", r"([\d,]+) of [\d,]+ rows are redundant", cast=int)
    g("lib_rows", "f5", r"[\d,]+ of ([\d,]+) rows are redundant", cast=int)
    # 3. reference artefact
    m = re.search(r"((?:`pl_\w+`(?:, | and )?)+) score an AUC near 0", R.inp.text("ledger_md"))
    arte = re.findall(r"`(pl_\w+)`", m.group(1))
    F.add("artefact_names", ", ".join(arte), "features/LEDGER.md: item 1 of Before the expensive runs")
    F.add("n_artefact", len(arte), "features/LEDGER.md: item 1 of Before the expensive runs")
    g("toy_noref_a", "exp_readme", r"In the two toy runs (\d+)% and \d+% of decoys had no reference spectrum", cast=int)
    g("toy_noref_b", "exp_readme", r"In the two toy runs \d+% and (\d+)% of decoys had no reference spectrum", cast=int)
    # 4. NP versus Enveda-180
    g("gap_e180_lo", "ledger_md", r"score (0\.\d+) to 0\.\d+ against same-formula decoys; on natural-product queries", cast=float)
    g("gap_e180_hi", "ledger_md", r"score 0\.\d+ to (0\.\d+) against same-formula decoys; on natural-product queries", cast=float)
    g("gap_np_lo", "ledger_md", r"on natural-product queries (0\.\d+) to 0\.\d+", cast=float)
    g("gap_np_hi", "ledger_md", r"on natural-product queries 0\.\d+ to (0\.\d+)", cast=float)
    # 5. the 0.9 rule
    if R.inp.has("res_readme"):
        g("gate", "res_readme", r"best similarity of any query spectrum to any library row is at least (0\.\d+)")
        g("paper_wrong", "res_readme", r"about (\d+)% wrong exact-structure matches", cast=int)
    t = find_table(R.inp.text("f5"), "Queries", "Regime")
    for r in t["rows"]:
        key = (plain(r[0]), plain(r[1]))
        if key == ("400 all", "class-1 strict"):
            F.add("g9_pass", int(num(r[4])), "features/f5_pl/REPORT.md: table of queries and regimes")
            F.add("g9_wrong", int(num(r[5])), "features/f5_pl/REPORT.md: table of queries and regimes")
            F.add("g7_pass", int(num(r[6])), "features/f5_pl/REPORT.md: table of queries and regimes")
            F.add("g7_wrong", int(num(r[7])), "features/f5_pl/REPORT.md: table of queries and regimes")
        if key == ("200 np-examples", "class-1 strict"):
            F.add("g9_pass_np", int(num(r[4])), "features/f5_pl/REPORT.md: table of queries and regimes")
            F.add("g9_wrong_np", int(num(r[5])), "features/f5_pl/REPORT.md: table of queries and regimes")
        if key == ("200 enveda-180", "class-1 strict"):
            F.add("g9_pass_e180", int(num(r[4])), "features/f5_pl/REPORT.md: table of queries and regimes")
            F.add("g9_wrong_e180", int(num(r[5])), "features/f5_pl/REPORT.md: table of queries and regimes")
    F.add("g9_share", round(100 * F["g9_wrong"] / F["g9_pass"], 1), "computed: wrong divided by passing, from the F5 table")
    g("g9_noref", "f5", r"(\d+) of \d+ molecules \(\d+\.\d%\) still pass 0\.9 with a wrong structure", cast=int)
    g("g9_noref_all", "f5", r"\d+ of (\d+) molecules \(\d+\.\d%\) still pass 0\.9 with a wrong structure", cast=int)
    g("g9_noref_pct", "f5", r"\d+ of \d+ molecules \((\d+\.\d)%\) still pass 0\.9 with a wrong structure", cast=float)
    g("np_top_right", "f5", r"the top hit is right (\d+)% of the time", cast=int)
    # 6. fragment accuracy by counts
    t = find_table(R.inp.text("f2"), "Raw counts", "Peaks")
    F.add("n_count_bands", len(t["rows"]), "features/f2_qc/REPORT.md: table by raw counts")
    mads = [num(r[2]) for r in t["rows"]]
    F.add("mad_lo", mads[0], "features/f2_qc/REPORT.md: table by raw counts, first row")
    F.add("mad_lo_band", plain(t["rows"][0][0]), "features/f2_qc/REPORT.md: table by raw counts, first row")
    F.add("mad_top", mads[-1], "features/f2_qc/REPORT.md: table by raw counts, last row")
    F.add("mad_top_band", plain(t["rows"][-1][0]), "features/f2_qc/REPORT.md: table by raw counts, last row")
    F.add("mad_ratio", round(mads[0] / mads[-1]), "computed: first MAD divided by last MAD of the F2 table")
    g("lowcount_third", "f2", r"Below (\d+) counts about a third of the peaks above 1%")
    # 7. isotopes
    g("iso_usable", "f2", r"usable for (\d+) of \d+ sample molecules", cast=int)
    g("iso_total", "f2", r"usable for \d+ of (\d+) sample molecules", cast=int)
    g("iso_pct", "f2", r"usable for \d+ of \d+ sample molecules \((\d+)%", cast=int)
    g("iso_part", "f2", r"a participant reported (\d+)%\)", cast=int)
    g("iso_ratio_med", "f2", r"Measured over theoretical is (0\.\d+) at the median", cast=float)
    g("tr_pos", "f2", r"transmission is (0\.\d+) at the median in positive mode", cast=float)
    g("tr_neg", "f2", r"and (0\.\d+) in negative mode \(0\.\d+, 0\.\d+\)", cast=float)
    g("tr_n", "f2", r"on ([\d,]+) timsTOF library spectra", cast=int)
    g("m2_neg_0", "f2", r"in (\d+) of \d+ negative-mode spectra below m/z \d+", cast=int)
    g("m2_neg_n", "f2", r"in \d+ of (\d+) negative-mode spectra below m/z \d+", cast=int)
    g("m2_neg_mz", "f2", r"in \d+ of \d+ negative-mode spectra below m/z (\d+)", cast=int)
    g("m2_pos_lo", "f2", r"and in (\d+) to \d+% of positive-mode spectra", cast=int)
    g("m2_pos_hi", "f2", r"and in \d+ to (\d+)% of positive-mode spectra", cast=int)
    g("m2_halo_n", "f2", r"of (\d+) chlorinated or brominated timsTOF library spectra", cast=int)
    g("m2_gate", "f2", r"only when M\+1 came through at (0\.\d+) or more of theory", cast=float)
    # 8. tolerance
    g("tol_alt", "ledger_md", r"F2 had recommended (\d+) ppm for fragments", cast=int)
    g("tol_qa_changed", "f1", r"(\d+) of the \d+ `qa_` features change at all", cast=int)
    g("tol_qa_total", "f1", r"\d+ of the (\d+) `qa_` features change at all", cast=int)
    g("tol_qa_rho", "f1", r"lowest Spearman against the 10 ppm values is (0\.\d+)", cast=float)
    g("tol_qc_det", "f2", r"(\d+) of the \d+ dictionary detectors change and every one only loses fires", cast=int)
    g("tol_qc_det_total", "f2", r"\d+ of the (\d+) dictionary detectors change and every one only loses fires", cast=int)
    g("tol_qc_fires_a", "f2", r"only loses fires: ([\d,]+) to [\d,]+ fires", cast=int)
    g("tol_qc_fires_b", "f2", r"only loses fires: [\d,]+ to ([\d,]+) fires", cast=int)
    g("tol_cf_changed", "f3cf", r"At 8 ppm, (\d+) of the \d+ features change at all", cast=int)
    g("tol_cf_total", "f3cf", r"At 8 ppm, \d+ of the (\d+) features change at all", cast=int)
    g("tol_pm_changed", "f4", r"At 8 ppm, (\d+) of the \d+ features change, in a median", cast=int)
    g("tol_pm_total", "f4", r"At 8 ppm, \d+ of the (\d+) features change, in a median", cast=int)
    g("tol_pm_gain_lo", "f2", r"`pm_` gains on four formula-level features by (0\.\d+) to 0\.\d+ of auc_all", cast=float)
    g("tol_pm_gain_hi", "f2", r"`pm_` gains on four formula-level features by 0\.\d+ to (0\.\d+) of auc_all", cast=float)
    # 10. clean natural products
    g("np_struct", "ledger_md", r"Training has (\d+) timsTOF natural-product structures", cast=int)
    g("np_in_sample", "ledger_md", r"\d+ timsTOF natural-product structures and (\d+) of them are in the development sample", cast=int)
    g("np_clean", "ledger_md", r"Only (\d+) usable ones are outside it", cast=int)
    g("dimer_e180", "ledger_md", r"(\d+) of the 200 Enveda-180 queries keep same-batch dimer spectra")
    m = re.search(r"\((\d+) pseudo-molecules, ([\d,]+) pairs, seed (\d+)\)", R.inp.text("ledger_md"))
    F.add("sample_molecules", int(m.group(1)), "features/LEDGER.md: state table of the full sample")
    F.add("sample_pairs", int(m.group(2).replace(",", "")), "features/LEDGER.md: state table of the full sample")
    F.add("sample_seed", m.group(3), "features/LEDGER.md: state table of the full sample")
    m = re.search(r"(\d+) `enveda-np-examples` and (\d+) `enveda-180` pseudo-molecules, ([\d,]+) spectra", R.inp.text("f1"))
    F.add("sample_np", int(m.group(1)), "features/f1_qa/REPORT.md: description of the sample")
    F.add("sample_e180", int(m.group(2)), "features/f1_qa/REPORT.md: description of the sample")
    F.add("sample_spectra", int(m.group(3).replace(",", "")), "features/f1_qa/REPORT.md: description of the sample")
    m = re.search(r"Pass (0\.\d+) \| of which wrong \| Pass (0\.\d+)", R.inp.text("f5"))
    F.add("gate_f5", float(m.group(1)), "features/f5_pl/REPORT.md: header of the table of queries and regimes")
    F.add("gate_loose", float(m.group(2)), "features/f5_pl/REPORT.md: header of the table of queries and regimes")
    g("mz_cut", "f2", r"not on m/z, below m/z (\d+)", cast=int)
    g("lowcount", "f2", r"Below (\d+) counts about a third of the peaks above \d+%", cast=int)
    g("peak_floor_pct", "f2", r"Below \d+ counts about a third of the peaks above (\d+)%", cast=int)
    R.fact("mz_lo", 100, "axis range of the electron-mass chart in charts.py")
    R.fact("mz_hi", 1000, "axis range of the electron-mass chart in charts.py")
    R.fact("ppm_lo", round(F["em_mda"] / 100 * 1000, 1), "computed: electron mass in mDa divided by m/z 100, times 1000")
    R.fact("ppm_hi", round(F["em_mda"] / 1000 * 1000, 2), "computed: electron mass in mDa divided by m/z 1000, times 1000")
    import yaml
    cfg = yaml.safe_load(R.inp.text("exp_yaml"))
    F.add("tol_ppm", cfg["tolerance"]["fragment_ppm"], "experiments/default.yaml: tolerance.fragment_ppm")
    F.add("tol_abs_mda", round(cfg["tolerance"]["fragment_abs"] * 1000, 1), "experiments/default.yaml: tolerance.fragment_abs (Da) times 1000")
    F.add("noise_floor", cfg["evaluate"]["noise_floor"], "experiments/default.yaml: evaluate.noise_floor")



# ---------------------------------------------------------------------------------------- figure data
def gap_items(R):
    out_cf, out_pl = [], []
    t = find_table(R.inp.text("f3cf"), "Feature", "Status", "Coverage")
    h = [plain(c) for c in t["header"]]
    i_np, i_e = h.index("auc_isomer NP"), h.index("auc_isomer E180")
    for r in t["rows"]:
        if plain(r[1]) == "verified_local":
            a, b = num(r[i_np]), num(r[i_e])
            if not (np.isnan(a) or np.isnan(b)):
                out_cf.append((plain(r[0]), 0.5 + abs(a - 0.5), 0.5 + abs(b - 0.5)))
    t = find_table(R.inp.text("f5"), "Feature", "c1s np all")
    h = [plain(c) for c in t["header"]]
    i_np, i_e = h.index("c2 np iso"), h.index("c2 e180 iso")
    for r in t["rows"]:
        a, b = num(r[i_np]), num(r[i_e])
        if not (np.isnan(a) or np.isnan(b)):
            out_pl.append((plain(r[0]), 0.5 + abs(a - 0.5), 0.5 + abs(b - 0.5)))
    out_cf.sort(key=lambda x: -x[1])
    out_pl.sort(key=lambda x: -x[1])
    return out_cf, out_pl


def build(R) -> Section:
    F = R.F
    cf, pl = gap_items(R)
    n_gap = sum(1 for x in cf + pl if x[2] > x[1])
    R.fact("gap_rows", len(cf) + len(pl), "F3-cf diagnostics table and F5 table by query source: features with both numbers")
    R.fact("gap_rows_wider", n_gap, "the same rows: Enveda-180 strength above natural-product strength")
    R.fact("gap_cf_rows", len(cf), "F3-cf diagnostics table: verified_local rows with both numbers")
    R.fact("gap_pl_rows", len(pl), "F5 table by query source: rows with both numbers")
    # electron-mass figure
    em = F["em_mda"]
    bars = [("Electron mass (constant)", em, "ref"),
            ("Positive minus negative neutral mass, same molecule, no labels", F["gap_mda"], "m"),
            ("Precursor offset: positive minus negative", F["prec_gap"], "m"),
            ("Fragment offset: positive minus negative, Enveda-180", F["frag_gap_e180"], "m"),
            ("Fragment offset: positive minus negative, natural products", F["frag_gap_np"], "m")]
    mz = list(range(100, 1001, 25))
    ppm = [em / m * 1000.0 for m in mz]
    fig_e = charts.chart_electron(bars, mz, ppm, F["tol_ppm"], F["tol_abs_mda"], em)
    # fragment accuracy by counts
    t = find_table(R.inp.text("f2"), "Raw counts", "Peaks")
    items = [(plain(r[0]), num(r[2]), f"{plain(r[0])} counts: MAD {plain(r[2])} mDa") for r in t["rows"]]
    fig_c = charts.chart_bars("Fragment mass error by raw counts", "Bars of the spread of the fragment mass error in millidalton for eight bands of raw counts.",
                              items, "Median absolute deviation of the mass error (mDa)", " mDa", left=150)
    fig_c.header = ["Raw counts", "Peaks", "MAD (mDa)", "Share within 3 mDa of a true sub-formula", "Same share for shifted peaks"]
    fig_c.rows = [[plain(r[0]), int(num(r[1])), num(r[2]), num(r[3]), num(r[4])] for r in t["rows"]]
    fig_gap = charts.chart_gap([("F3 cf_ features: fragmentation", "f3_cf", cf), ("F5 pl_ features: analogs and count tables, class-2 regime", "f5_pl", pl)])
    # table: reference artefact
    aud = R.d.audit.set_index("feature")
    art = F["artefact_names"].split(", ")
    art_rows = [[Raw(f"<code>{n}</code>"), float(aud.loc[n, "auc_isomer_c2"]) if n in aud.index else "", float(aud.loc[n, "auc_isomer_c1s"]) if n in aud.index else ""]
                for n in art]
    # table: 0.9 rule
    t9 = find_table(R.inp.text("f5"), "Queries", "Regime")
    rows9 = []
    for r in t9["rows"]:
        rows9.append([Raw(plain(r[0])), Raw(plain(r[1])), int(num(r[2])), int(num(r[4])), int(num(r[5])), int(num(r[6])), int(num(r[7]))])

    has_res = R.inp.has("res_readme")
    gate_text = [P("The public notebooks decide class 1 with one gate. The best similarity of any spectrum to any library row must be at least {gate}. "
                   "A paper measured about {paper_wrong} percent of wrong exact-structure matches at that threshold. This report did not run the public code.")] if has_res else [
        P("The public notebooks decide class 1 with one gate on the best similarity of any spectrum to any library row. "
          "The research files were not found, so this report gives no figure for the public gate.")]
    kids = [
        P("These findings come from the family reports and from the work on the harness. Each one changes how the owner uses the features. "
          "The numbers are sample diagnostics. They are not MRR@25."),
        H(3, "The electron-mass offset", "find-electron"),
        P("Positive-mode m/z values in the training data sit about {gap_mda} mDa above theory. Precursors and fragments carry the same shift. "
          "The size of the shift equals the mass of one electron, which is {em_mda} mDa."),
        P("The shift is constant in daltons and not in ppm. So it is a large error for a light fragment and a small error for a heavy precursor. "
          "Negative-mode values carry almost none of it."),
        Fig(fig_e, "All measured offsets between the polarities are about half a millidalton, the mass of one electron",
            "Panel A shows five bars. Four measured offsets lie between {frag_gap_np} and {gap_mda} mDa, next to the electron mass of {em_mda} mDa. "
            "Panel B shows a fixed shift of that size in ppm. It falls from {ppm_lo} ppm at m/z {mz_lo} to {ppm_hi} ppm at m/z {mz_hi}.",
            "Data: the {sample_molecules}-molecule development sample (seed {sample_seed}). Sources: the F1 and F2 family reports, dated 2026-10-09. "
            "The bars are sample diagnostics. The curve is the electron mass divided by m/z.", id="fig-electron", minw=680),
        H(3, "What causes the offset, and what the hidden test can carry", "find-electron-cause"),
        UL(["The processing code of Enveda-180 builds its positive calibrant masses with the mass of a neutral sodium atom, {na_neutral}. The sodium ion has the mass {na_ion}.",
            "The same code applies one calibrator to the MS1 signals, the MS2 fragments and the precursor values. So all of them move together.",
            "Kaggle staff wrote in thread {thread_staff} that they updated the rerun test data to fix an electron-mass error in some peak masses.",
            "No file says that anyone corrected the training file. So the training data carry the shift, and the hidden test can carry it or not."]),
        P("The sample shows a gap of {gap_mda} mDa between the positive and the negative neutral mass of the same molecule. It rests on {gap_n} molecules. "
          "The visible placeholder test shows {placeholder_gap} mDa on {placeholder_n} molecules."),
        WARN("Do not hard-code the offset. Measure it on the test file that is present at run time."),
        UL(["The function `build_all` measures the gap between the positive and negative adducts of one molecule. It uses no labels.",
            "It needs {gap_min_mol} molecules with spectra in both polarities. With fewer, it keeps the training value and says so.",
            "It passes the value to F4 and to the two error features of the family `cf_`.",
            "The harness measures the value once from all spectra and stores it in `features/meta.json`. The setting `features.electron_offset` overrides it."]),
        H(3, "Merged spectra are sums of single-energy spectra", "find-merged"),
        P("Some spectra list several collision energies. Such a merged spectrum is the sum of the single-energy spectra of the same molecule and adduct. "
          "The median cosine between the two is {merged_cos:.3f} on {merged_cases} cases. The tenth percentile is {merged_p10_e180} for Enveda-180 and {merged_p10_np} for the natural-product source."),
        P("The extraction code of Enveda-180 sums the intensity per m/z over the energies. So a feature that pools a merged spectrum with its singles counts the same ions twice. "
          "Every family skips a merged spectrum in means and votes. It keeps the spectrum in maxima. The column `qa_cmp_n_independent` counts the spectra that are not redundant."),
        P("The rule has a cost. {np_merged_only} of the {np_molecules} natural-product sample molecules have merged spectra only. "
          "So the energy-series features have no value for them. In the library, {lib_redundant} of {lib_rows} rows are redundant merged rows."),
        H(3, "No reference spectrum identifies the truth", "find-noref"),
        P("In the sample, every decoy is a training structure, so every decoy has library spectra. With every spectrum of the true structure hidden, the truth has none. "
          "Then a count of reference spectra identifies the truth. The class-2 AUC of {n_artefact} features is near zero for this reason."),
        Table(["Feature", "AUC, class-2 regime", "AUC, class-1 regime"], art_rows,
              caption="The {n_artefact} features that identify the truth by its missing reference spectra."),
        P("A ranker that trains on such pools learns that no reference means the truth. In the hidden test, most candidates from PubChem and COCONUT have no reference either. "
          "The harness mixes in such candidates. In its two toy runs, {toy_noref_a} percent and {toy_noref_b} percent of the decoys had no reference spectrum."),
        DECISION("Train on pools that contain candidates without reference spectra, or drop these {n_artefact} columns. The harness builds such pools. "
                 "Check the share of decoys without a reference on the real run."),
        H(3, "Natural-product molecules are harder than Enveda-180 molecules", "find-gap"),
        P("The fragmentation and analog features score {gap_e180_lo:.2f} to {gap_e180_hi:.2f} against same-formula decoys on Enveda-180 molecules. "
          "On natural-product molecules the same features score {gap_np_lo:.2f} to {gap_np_hi:.2f}. The hidden test is close to natural products."),
        Fig(fig_gap, "For {gap_rows_wider} of {gap_rows} features, Enveda-180 molecules look easier than natural-product molecules",
            "Dumbbell chart with one row per feature. The circle marks natural-product molecules and the diamond marks Enveda-180 molecules. "
            "The diamond lies to the right of the circle for almost every row.",
            "Data: the {sample_molecules}-molecule sample (seed {sample_seed}), {sample_np} natural-product and {sample_e180} Enveda-180 molecules. "
            "Sources: the tables of the F3 `cf_` and F5 reports, dated 2026-10-09. Strength folds the AUC around {auc_half}. These are tuning records.", id="fig-gap", minw=680),
        P("Trust the natural-product numbers. The Enveda-180 half of the sample has close analogs in the same combinatorial library. "
          "The natural-product half holds common, well-studied compounds. So both halves differ from the hidden test."),
        H(3, "The public library rule makes errors on this sample", "find-gate"),
    ] + gate_text + [
        P("F5 measured the same kind of rule with its own similarity on the sample. In the class-1 regime, {g9_pass} molecules pass the gate of {gate_f5} and {g9_wrong} of them are wrong. That is {g9_share} percent. "
          "Among natural products, {g9_wrong_np} of {g9_pass_np} are wrong. All {g9_pass_e180} Enveda-180 passes are wrong, because their truth has no reference from another library."),
        P("Even when the truth has no reference at all, {g9_noref} of {g9_noref_all} molecules ({g9_noref_pct} percent) pass the gate with a wrong structure."),
        Table(["Molecules", "Regime", "Truth has a matchable reference", "Pass {gate_f5}", "Of those, wrong", "Pass {gate_loose}", "Of those, wrong"], rows9,
              caption="Hits that pass a similarity gate, from the F5 report. The similarity is the F5 weighted entropy similarity."),
        P("The gate has no margin over the runner-up, no isomer check and no count of agreeing spectra. The F5 features `pl_hit_margin` and its relatives add these."),
        H(3, "Fragment mass error depends on signal counts, and not on m/z", "find-counts"),
        P("Below m/z {mz_cut}, the random error of a fragment mass depends on the raw counts of the peak. It does not depend on m/z. "
          "The spread is {mad_lo} mDa for peaks in the band {mad_lo_band}. It falls to {mad_top} mDa for peaks in the band {mad_top_band}."),
        Fig(fig_c, "A fragment with few counts has a mass error about {mad_ratio} times larger than a strong fragment",
            "Horizontal bars for {n_count_bands} bands of raw counts. The spread of the mass error falls as the counts rise.",
            "Data: the {sample_molecules}-molecule sample (seed {sample_seed}), fragments matched to sub-formulas of the true ion formula. Source: the F2 report, dated 2026-10-09. A sample diagnostic.",
            id="fig-counts"),
        P("Below {lowcount} counts, about a third of the peaks above {peak_floor_pct} percent of the base peak are not fragments of the molecule. Others are off by more than {tol_abs_mda:g} mDa. "
          "So no exact-mass conclusion is safe from such a peak."),
        P("A tolerance that depends on counts can sharpen the formula features. The shared tolerance object has no such field."),
        H(3, "Isotope peaks pass the quadrupole only in part", "find-isotope"),
        P("The M+1 peak of the precursor is usable for {iso_usable} of {iso_total} sample molecules. That is {iso_pct} percent. A participant reported {iso_part} percent. "
          "The measured ratio over the theoretical ratio is {iso_ratio_med} at the median, because the isolation window removes part of M+1."),
        P("Transmission differs by polarity. On {tr_n} timsTOF library spectra, the median transmission is {tr_pos} in positive mode and {tr_neg} in negative mode. "
          "The M+2 peak is all or nothing. It was present in {m2_neg_0} of {m2_neg_n} negative-mode spectra below m/z {m2_neg_mz}. In positive mode it was present in {m2_pos_lo} to {m2_pos_hi} percent."),
        P("So the M+2 feature has a value only for molecules with a usable positive-mode spectrum. A zero in positive mode is weak evidence against chlorine or bromine. "
          "M+2 passed only when M+1 came through at {m2_gate} or more of theory. These numbers come from the two Enveda sources only. A different isolation width in the hidden test changes them."),
        H(3, "The tolerance test: {tol_alt} ppm did not beat {tol_ppm:g} ppm", "find-tolerance"),
        P("F2 recommended a fragment tolerance of {tol_alt} ppm. The orchestrator tested it on 2026-10-10 and kept the default of {tol_ppm:g} ppm with a floor of {tol_abs_mda:g} mDa. "
          "The test reran the families at the other tolerance and compared them feature by feature."),
        Table(["Family", "Change at {tol_alt} ppm", "Verdict"], [
            ["F1 `qa_`", "{tol_qa_changed} of {tol_qa_total} features change. The lowest Spearman against the {tol_ppm:g} ppm values is {tol_qa_rho}.", "No effect that matters."],
            ["F2 `qc_`", "{tol_qc_det} of {tol_qc_det_total} detectors change, and each one only loses fires. Fires fall from {tol_qc_fires_a} to {tol_qc_fires_b}.", "Loses fires, gains no precision."],
            ["F3 `cf_`", "{tol_cf_changed} of {tol_cf_total} features change. No feature gains or loses {noise_floor} in strength.", "Flat."],
            ["F4 `pm_`", "{tol_pm_changed} of {tol_pm_total} features change. Four formula-level features gain between {tol_pm_gain_lo} and {tol_pm_gain_hi} of AUC against all decoys.", "A small gain on weak features."],
            ["F3 `cs_` and F5 `pl_`", "These families do not use the shared fragment tolerance. F5 matches peaks with its own window.", "Not affected."],
        ], caption="Result of the tolerance test, from the family reports. The sample is the development sample."),
        P("The test removes true and false fires in equal proportion. It costs halogen evidence, where weak isotope peaks carry the largest mass error. So the default stays."),
        H(3, "The harness found a leak in the prior tables", "find-prior"),
        P("The four `cs_prior_` tables count the neighbours of a candidate among the training structures. In class-2 rows, a decoy counts the true structure among its neighbours. "
          "The truth does not count itself. This marks the truth."),
        P("The harness fixes this in `experiments/priors.py`. The module hides the row of the truth. A test shows that the result equals tables built without that row. "
          "Anyone who calls `PriorTables.features` outside the harness must do the same."),
        H(3, "Few clean natural-product molecules remain for validation", "find-np"),
        P("Training holds {np_struct} timsTOF natural-product structures. {np_in_sample} of them are in the development sample, which the families used to choose settings and to prune features. "
          "Only {np_clean} usable natural-product structures remain outside it."),
        P("So any validation of natural-product behaviour is small. The harness cross-validates the sample molecules in their own flagged strata. A gain seen only there is an upper bound. "
          "The section on the development sample in the harness part gives the details."),
    ]
    return Section("findings", "Findings that cut across the families", kids)
