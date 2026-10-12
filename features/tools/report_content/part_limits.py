"""Part 11: everything that is not verified, in one place, and the inconsistencies between source documents."""
from __future__ import annotations

import re

from .data import find_table, num
from .mdhtml import plain
from .nodes import C, D, H, LIMIT, MD, NOTE, P, Raw, Section, Table, UL


def register(R):
    g, F = R.grab, R.F
    g("se_disc", "discussion", r"standard error of about (0\.\d+)", cast=float)
    g("f2_stale_rk", "f2", r"The family now has \d+ ledger rows: (\d+) ranker features", cast=int)
    g("f2_stale_if", "f2", r"ranker features \(\d+ dictionary detectors and \d+ others\), (\d+) interface columns", cast=int)
    g("f2_ledger_note", "f2", r"so F2 has (\d+) ranker features and (\d+) interface columns", cast=int)
    g("lvl_mol", "ledger_md", r"By level: (\d+) molecule, \d+ candidate, \d+ pair", cast=int)
    g("lvl_cand", "ledger_md", r"By level: \d+ molecule, (\d+) candidate, \d+ pair", cast=int)
    g("lvl_pair", "ledger_md", r"By level: \d+ molecule, \d+ candidate, (\d+) pair", cast=int)
    st = find_table(R.inp.text("ledger_md"), "Family", "Ranker features")
    tot = [r for r in st["rows"] if plain(r[0]) == "Total"][0]
    F.add("charter_total_rk", int(num(tot[1])), "features/LEDGER.md: state table, total row")
    F.add("charter_total_if", int(num(tot[2])), "features/LEDGER.md: state table, total row")
    F.add("charter_total_dr", int(num(tot[3])), "features/LEDGER.md: state table, total row")
    n_diff = sum(1 for k in ("main_competition", "main_data", "main_discussion") if R.inp.has(k))
    F.add("n_main_diff", n_diff, "the main checkout: documents that differ from the repository copies")
    g("loose_rows", "loose_md", r"ledger rows (\d+) \(\d+\)", cast=int)


def build(R) -> Section:
    F = R.F
    ok = lambda a, b: "agree" if a == b else "differ"
    checks = [
        ["Ranker features", "features/LEDGER.csv", F["n_ranker"], "state table of LEDGER.md", F["charter_total_rk"], D(ok(F["n_ranker"], F["charter_total_rk"]))],
        ["Interface columns", "features/LEDGER.csv", F["n_interface"], "state table of LEDGER.md", F["charter_total_if"], D(ok(F["n_interface"], F["charter_total_if"]))],
        ["Dropped rows", "features/LEDGER.csv", F["n_dropped"], "state table of LEDGER.md", F["charter_total_dr"], D(ok(F["n_dropped"], F["charter_total_dr"]))],
        ["Molecule-level ranker features", "features/LEDGER.csv", F["n_mol"], "text of LEDGER.md", F["lvl_mol"], D(ok(F["n_mol"], F["lvl_mol"]))],
        ["Candidate-level ranker features", "features/LEDGER.csv", F["n_cand"], "text of LEDGER.md", F["lvl_cand"], D(ok(F["n_cand"], F["lvl_cand"]))],
        ["Pair-level ranker features", "features/LEDGER.csv", F["n_pair"], "text of LEDGER.md", F["lvl_pair"], D(ok(F["n_pair"], F["lvl_pair"]))],
        ["Ranker features audited", "features/AUDIT.csv", F["n_audited"], "features/LEDGER.csv", F["n_ranker"], D(ok(F["n_audited"], F["n_ranker"]))],
        ["Ledger rows", "features/LEDGER.csv", F["n_ledger"], "summary of LOOSE_ENDS.md", F["loose_rows"], D(ok(F["n_ledger"], F["loose_rows"]))],
        ["Pair features that separate, class 2", "features/AUDIT.csv", F["n_c2_sig"], "text of LEDGER.md", F["charter_c2_sig"], D(ok(F["n_c2_sig"], F["charter_c2_sig"]))],
        ["Pair features that separate, class 1", "features/AUDIT.csv", F["n_c1s_sig"], "text of LEDGER.md", F["charter_c1s_sig"], D(ok(F["n_c1s_sig"], F["charter_c1s_sig"]))],
        ["Ranker features of F2", "features/LEDGER.csv", F["n_qc_ranker"], "addendum of the F2 report", F["f2_stale_rk"], D(ok(F["n_qc_ranker"], F["f2_stale_rk"]))],
        ["Interface columns of F2", "features/LEDGER.csv", F["n_qc_interface"], "addendum of the F2 report", F["f2_stale_if"], D(ok(F["n_qc_interface"], F["f2_stale_if"]))],
        ["Ranker features with the promotion off", "features/LEDGER.csv", F["n_ranker"], "summary of LOOSE_ENDS.md", F["alt_ranker"], D(ok(F["n_ranker"], F["alt_ranker"]))],
    ]
    kids = [
        P("This part lists what the work did not verify, in one place. Each item names the part that holds the detail. "
          "The last section lists the places where source documents disagree."),
        H(3, "What no number here measures", "lim-measure"),
        UL(["Nobody trained a model on real data, and nobody made a Kaggle submission. Every number in the feature work is a diagnostic on the {sample_molecules} sample molecules or on a stated validation set. None is MRR@25.",
            "Nothing ran at full scale and nothing ran on a GPU. The times, disk sizes and memory sizes of the harness are estimates scaled from toy runs.",
            "The families chose their settings and pruned their features on the same {sample_molecules} molecules that their tables report. Treat those tables as tuning records.",
            "The natural-product half of the sample holds {sample_np} common, well-studied compounds. The hidden test holds structures that no database lists."]),
        H(3, "The data and the hidden test", "lim-data"),
        UL(["The hidden test is unseen. The visible test file is a placeholder drawn from training. The class shares are unknown.",
            "The public leaderboard covers only part of the test. A difference of about {noise_floor} MRR is noise. A participant reports a standard error of about {se_disc} for the difference between two submissions. The claim is not reproduced here.",
            "The hidden test can carry the electron-mass offset or not. Measure it at run time from the test file.",
            "The energy sets of the hidden test are unknown. If most molecules have one merged spectrum, the breakdown features are mostly missing.",
            "The numbers for isotope transmission and fragment mass error come from two Enveda sources only. Another isolation width or calibration changes them.",
            "Every decoy in the sample is a training structure with library spectra and a formula near the truth. A real pool from PubChem and COCONUT differs, so every absolute AUC will change."]),
        H(3, "The features", "lim-features"),
        UL(["The team validated the rare chemistry on other instruments only. Training holds no timsTOF carrier of the rarest groups.",
            "The F4 evidence-map weights are constants derived from labels of training structures. They are not refitted per fold.",
            "The count tables of F5 come from a thin library of the sample. They must be rebuilt on the full training file. The F5 times and memory sizes at full size are extrapolations.",
            "The code computes descriptors on the SMILES as stored. A small share of molecules differ from the canonical tautomer of the metric. The harness writes every candidate in canonical form, and the features were not audited in that form.",
            "The {n_prior_ranker} prior features, which carry popularity-like information, need an ablation as one group. Nobody tested the priors outside training.",
            "Each per-chemistry AUC of F4 rests on few molecules. None of them ranks one chemistry above another.",
            "The five features that count reference spectra identify the truth in the sample. They are safe only in pools that hold candidates without reference spectra."]),
        H(3, "Sources and licences", "lim-sources"),
        UL(["The agent read {src_abs} sources as an abstract or a bibliographic record only. So nobody verified their content. A tool that makes short summaries read the web pages for the agent, and the tool cuts long papers.",
            "Two NIST-related constants wait for the decision of the owner. The hosts forbid NIST-derived data and models.",
            "The research did not read the first engine of the public pipeline. Several preprints stayed closed to it. Nobody reproduced the participant claims, and one claim is not on its page.",
            "The repository copies of competition.md, data.md and discussion.md are older than the copies in the main checkout. {n_main_diff} of them differ. The main copies hold more host rulings."]),
        H(3, "The harness", "lim-harness"),
        UL(["The harness choices that the README marks as open can change what the numbers mean. The pool is a sample, so its MRR@25 is easier than the MRR@25 of a full mass window.",
            "Class 3 scores zero in the harness by construction. The harness shows how the score blends at assumed class-1 shares.",
            "The harness flags the numbers for the development sample. A gain seen only there is an upper bound. The holdout holds no natural products."]),
        H(3, "This report", "lim-report"),
        UL(["The text follows the main rules of ASD-STE100. A program checked it. It was not checked against the official dictionary by a licensed checker.",
            "The browser pane of the Claude app refused the file from disk. The author checked the layout in that pane through a local server. The orchestrator must still look at the page.",
            "Competition data rows do not appear in this report. The report holds aggregate numbers, names of features and text of the ledger."]),
        H(3, "Where source documents disagree", "lim-inconsistent"),
        P("Numbers that two files both state must agree. The table compares them. A difference is not always an error. A later correction can explain it. The sources mark some of these differences themselves."),
        Table(["Quantity", "File A", "Value A", "File B", "Value B", "Result"], [[a, b, c, d, e, f] for a, b, c, d, e, f in checks],
              caption="Numbers that two files state, compared at build time."),
        P("Three differences have a known cause."),
        UL(["The audit file gives {n_c2_sig} and {n_c1s_sig} pair features that separate the truth. The charter gives {charter_c2_sig} and {charter_c1s_sig}. The files do not say why.",
            "The summary of the loose-ends file still shows {alt_ranker} ranker features and {alt_interface} interface columns. The orchestrator note above it says that the ledger stands at {n_ranker} and {n_interface}. The note wins.",
            "The F2 addendum opens with {f2_stale_rk} ranker features and {f2_stale_if} interface columns. A later bullet of the same addendum switches the promotion off and gives {n_qc_ranker} and {n_qc_interface}. The ledger agrees with the later bullet."]),
    ]
    return Section("limits", "Limits and what was not verified", kids)
