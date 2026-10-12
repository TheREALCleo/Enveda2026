"""Part 4: how the feature work was organised."""
from __future__ import annotations

import re
from collections import Counter

from . import diagrams
from .data import FAMS, PREFIX, find_table, table_rows
from .mdhtml import plain
from .nodes import C, D, DL, DECISION, Fig, H, LIMIT, MD, NOTE, P, Raw, Section, Table, UL
from .part_families import MDBlock
from .svg import FAMILY_LABEL, LEVEL_OF

RULE_GLOSS = {
    1: "A feature reads only the columns that exist in the test file, on the side of the molecule.",
    2: "Do not tune, filter or key anything on the placeholder test file. It serves interface checks only.",
    3: "A feature that reads labelled rows takes an exclusion map. Both leakage regimes must work.",
    4: "Identity is the official metric key. The stored key in the training file is a different key.",
    5: "No family redefines a mass, an adduct or a tolerance. All of them come from the shared tolerance object.",
    6: "A missing value is NaN. The code uses no sentinel number and no infinity.",
    7: "Each report states the measured time. The time per pair defines the classes low, med and high.",
    8: "Code needs an OSI licence that allows commercial use. NIST-derived data and models are forbidden.",
    9: "Run every number that a report states. The report says on what data and with which seed.",
    10: "Drop a near-copy of a feature or justify it in one line. Ten variants of one idea count as one idea.",
    11: "Competition data stays in the folder `data/`, which git ignores. Nobody commits, uploads or pastes its rows.",
}


def register(R):
    g, F = R.grab, R.F
    R.fact("n_agents", "five", "orchestrator brief for this report (not in a file): agents that ran in parallel")
    R.fact("n_interrupt", "twice", "orchestrator brief for this report (not in a file): session limit interruptions")
    R.fact("n_claims", len(R.d.claims), "features/CLAIMS.md: entries of the log")
    g("rule_low_ms", "ledger_md", r"`low` is under (\d+) ms per pair", cast=int)
    g("rule_med_ms", "ledger_md", r"`med` under (\d+) ms", cast=int)
    g("public_offset", "f1", r"hard-codes a (-[\d.]+) ppm correction")
    g("dimer_n", "f5", r"(\d+) of the 200 enveda-180 truths keep \d+ same-batch dimer rows", cast=int)
    g("dimer_rows", "f5", r"keep (\d+) same-batch dimer rows", cast=int)
    g("key_diff", "claims_md", r"stored inchikey14 differs from the metric key in ([\d.]+)% of candidate rows", cast=float)
    g("key_diff_n", "ledger_md", r"in the sample (\d+) of [\d,]+ candidate rows disagree", cast=int)
    g("key_diff_of", "ledger_md", r"in the sample \d+ of ([\d,]+) candidate rows disagree", cast=int)
    g("lib_spectra", "f5", r"a library slice of ([\d,]+) training rows over ([\d,]+) structures", cast=int)
    g("lib_structs", "f5", r"a library slice of [\d,]+ training rows over ([\d,]+) structures", cast=int)
    g("decoy_ppm", "f3cs", r"training structures within (\d+) ppm of the truth", cast=int)
    if R.inp.has("build_info"):
        bi = R.inp.json("build_info")
        F.add("bi_cand_structs", bi["candidate_structures"], "data/fe_sample/build_info.json: candidate_structures")
        F.add("bi_dups", bi["tautomer_duplicate_candidates_removed"], "data/fe_sample/build_info.json: tautomer_duplicate_candidates_removed")
        F.add("bi_failures", bi["metric_key_failures"], "data/fe_sample/build_info.json: metric_key_failures")
        F.add("bi_rows", bi["candidate_rows"], "data/fe_sample/build_info.json: candidate_rows")


def claims_tables(R):
    cl = R.d.claims
    by_from = Counter(c["from"] for c in cl)
    by_to = Counter()
    for c in cl:
        for tkn in re.split(r",\s*", c["to"]):
            by_to[tkn.strip()] += 1
    rows_from = [[D(k), v] for k, v in sorted(by_from.items(), key=lambda kv: -kv[1])]
    rows_to = [[D(k), v] for k, v in sorted(by_to.items(), key=lambda kv: -kv[1])]
    dates = sorted({c["date"] for c in cl})
    return rows_from, rows_to, dates


def build(R) -> Section:
    d, F = R.d, R.F
    rf, rt, dates = claims_tables(R)
    F.add("claims_first", dates[0], "features/CLAIMS.md: first date in the log")
    F.add("claims_last", dates[-1], "features/CLAIMS.md: last date in the log")
    counts = {p: F[f"n_{p}_ranker"] for p in PREFIX.values()}
    fig_pipe = diagrams.diagram_pipeline({"spectra_max": F["spectra_max"], "max_guesses": F["max_guesses"], "n_ranker": F["n_ranker"], "n_mol": F["n_mol"],
                                          "n_cand": F["n_cand"], "n_pair": F["n_pair"]},
                                         {f: F[f"n_{PREFIX[f]}_ranker"] for f in FAMS})
    fig_lev = diagrams.diagram_levels({p: F[f"n_{p}_ranker"] for p in PREFIX.values()})
    # charter tables
    fam_rows = []
    for r in d.charter_families:
        pref = plain(r["Prefix"]).strip("_")
        n = F[f"n_{pref}_ranker"] if f"n_{pref}_ranker" in F else ""
        fam_rows.append([MD(r["Agent"]), MD(r["Family dir"]), MD(r["Prefix"]), MD(r["Level"]), MD(r["Scope"]), MD(r["Target"]), n])
    if_rows = [[MD(r["Column"]), MD(r["Producer"]), MD(r["Meaning"]), MD(r["Read by"])] for r in d.interface_cols]
    own_rows = [[MD(r["Question"]), MD(r["Owner"])] for r in d.charter_ownership]
    rules = []
    sec = re.search(r"^## Rules\n(.*?)(?=\n## )", R.inp.text("ledger_md"), flags=re.S | re.M).group(1)
    titles = {int(m.group(1)): m.group(2).rstrip(".") for m in re.finditer(r"^(\d+)\. \*\*(.+?)\*\*", sec, flags=re.M)}
    for n in sorted(titles):
        rules.append([n, D(titles[n]), RULE_GLOSS.get(n, "")])
    method = re.search(r"## Method notes\n(.*)", R.inp.text("ledger_md"), flags=re.S).group(1).strip()
    kids = [
        P("The feature work needed a plan that {n_agents} agents can follow at the same time. This part describes the plan: the timeline, the levels, the six families, "
          "the boundaries between them, the sample and the quality rules."),
        H(3, "Timeline", "org-timeline"),
        Table(["Date", "What happened"], [
            [D("2026-10-08 and earlier"), "A previous session wrote the research reports for the three novelty classes and downloaded external data."],
            [D("2026-10-09"), "The orchestrator read the public notebooks, sorted by public score, and the write-ups of Luca (user name yijiey). It wrote the charter, the shared code and the development sample. "
                              "Then it ran {n_agents} agents in parallel, one feature family each. One agent owned two families. The session limit of the account interrupted all {n_agents} agents {n_interrupt}. "
                              "Each time, the agents resumed from their own transcripts. After that, the orchestrator ran all families together on the sample and audited them."],
            [D("2026-10-09 to 2026-10-11"), "One agent closed the loose ends. It opened the sources at their origin and validated rare chemistry on carriers from the full training file. "
                                            "The orchestrator declined one rule extension that promoted {chem_promoted} detectors to ranker features."],
            [D("2026-10-11"), "One agent built the experiment harness for the training laptop of the owner. The laptop has {lap_cores} cores, {lap_ram} GB of memory and a GPU with {lap_vram} GB. "
                              "The development machine has {dev_cores} cores, {dev_ram} GB and no NVIDIA GPU. So nothing trained at full scale and nothing ran on a GPU."],
        ], caption="Timeline of the work. The facts about the agents come from the brief for this report and not from a file."),
        P("Nobody trained a model on real data. Nobody made a Kaggle submission. Every number in the feature work is a diagnostic on the sample or on a stated validation set. None is MRR@25."),
        H(3, "Three levels and six families", "org-levels"),
        P("A feature belongs to one of three levels. A molecule-level feature has one value for a molecule and the same value for all its candidates. "
          "A candidate-level feature has one value for a candidate, whatever the spectra say. A pair-level feature has one value for a molecule with one candidate."),
        Table(["Level", "Families", "One row of the matrix is", "Ranker features"], [
            ["Molecule", Raw("F1 <code>qa_</code>, F2 <code>qc_</code>"), "one molecule", int(F["n_mol"])],
            ["Candidate", Raw("F3 <code>cs_</code>"), "one candidate structure", int(F["n_cand"])],
            ["Pair", Raw("F3 <code>cf_</code>, F4 <code>pm_</code>, F5 <code>pl_</code>"), "one molecule with one candidate", int(F["n_pair"])]],
            caption="The three levels."),
        Fig(fig_pipe, "Each family acts at one step between the spectra and the ranked list",
            "Flow diagram in three lanes. Test spectra feed F1 and F2. A candidate pool feeds F3 cs. The pair families F3 cf, F4 and F5 read the molecule and candidate evidence. "
            "The ranker reads all ranker features and writes the ranked list. The labelled library feeds F5.",
            "Source: the charter of `features/LEDGER.md` and the harness runbook. Counts are ledger rows with the ranker status.", id="fig-pipeline", minw=860),
        P("The table below is the charter table. It names the agent, the folder, the prefix, the level and the scope of each family. The last column adds the count of ranker features now."),
        Table(["Agent", "Family folder", "Prefix", "Level", "Scope (charter text)", "Target in the charter", "Ranker features now"], fam_rows,
              caption="The six families, from the charter. The charter text is source text."),
        H(3, "Interface columns, and who owns the edges", "org-interface"),
        P("The agents built the families at the same time. So the charter fixed by name the columns that one family reads from another. "
          "The producer owns the definition. The consumer codes against the name and accepts the frame as an argument."),
        Fig(fig_lev, "F4 reads columns from F1, F2 and F3 cs, and no other family reads another family",
            "Diagram of the three levels. Arrows run from F1 and F2 and F3 cs to F4 and carry the names of the interface columns.",
            "Source: the interface table of the charter in `features/LEDGER.md`. The counts are ledger rows with the ranker status.", id="fig-levels", minw=860),
        Table(["Column", "Producer", "Meaning", "Read by"], if_rows, caption="The interface columns that the charter fixed. Source text of the charter."),
        P("The charter settles who owns each question at the edges between the families. For example, F2 owns anything that reads an m/z difference as chemistry. F4 never reads training labels. F5 reads all of them. "
          "The table of the edges is below, and the claims log records the cases that the charter did not settle."),
        Raw('<details class="twin"><summary>Open the table of ownership at the edges (charter text)</summary>'),
        Table(["Question", "Owner"], own_rows),
        Raw("</details>"),
        H(3, "The claims log", "org-claims"),
        P("The log `features/CLAIMS.md` holds {n_claims} entries. Each entry touches the scope of another family. Examples are a feature near an edge, a new shared vocabulary id, a problem in shared code and a number that another family needs. " +
          ("All entries date from {claims_first}. " if F["claims_first"] == F["claims_last"] else "The entries run from {claims_first} to {claims_last}. ") + "The log is append-only. The full log is in the appendices."),
        Table(["Sender", "Entries"], rf, caption="Entries by sender."),
        Table(["Addressed to", "Entries"], rt, caption="Entries by receiver. An entry with several receivers counts for each of them."),
        H(3, "The development sample and the two leakage regimes", "org-sample"),
        P("All feature diagnostics ran on one sample of {sample_molecules} molecules: {sample_np} natural-product molecules and {sample_e180} Enveda-180 molecules. "
          "The sample holds {sample_spectra} spectra and {sample_pairs} candidate pairs. The seed is {sample_seed}. Each molecule has its truth and decoys. Decoys are training structures within {decoy_ppm} ppm of the truth."),
        P("The sample deduplicates candidates by the metric key and keeps the truth. In the sample, the stored `inchikey14` differs from the metric key in {key_diff_n} of {key_diff_of} candidate rows. "
          "The library slice holds {lib_spectra} training spectra over {lib_structs} structures."),
        P("A feature that reads labelled rows must work in two regimes. In class 2, the library has no spectrum of the true structure. "
          "In class 1, the library lacks only the spectra from the source of the molecule. F5 calls the second regime strict, because plain class 1 is optimistic on this sample."),
        P("The reason is that {dimer_n} of the {sample_e180} Enveda-180 truths keep {dimer_rows} same-batch dimer rows in the library. No hidden molecule can have such a same-batch reference."),
        H(3, "What the three statuses mean", "org-status"),
        DL([("Ranker feature", "A column that the ledger proposes as an input to the ranker. Its status is `verified_local`: it ran on the sample and its tests pass. A dictionary column is a ranker feature only if it stands on its own."),
            ("Interface column", "A column that the family still computes, tests and returns. F4 reads it, but the ranker does not receive it, and it does not count toward the target. Most dictionary columns are interface columns."),
            ("Dropped row", "A ledger row that stays with its reason. The family measured it and then dropped it, for example because it duplicated another feature.")]),
        H(3, "The quality rules", "org-rules"),
        Table(["#", "Rule (charter title)", "In short"], rules, caption="The rules of the charter that every family followed."),
        P("A feature must have a mechanism. A feature that cannot say why it separates the truth from a decoy does not go in. "
          "Only low-compute work happened here: the sample, one process, no GPU and no model training beyond counting tables. The owner runs the expensive ablations."),
        H(3, "What came from the public notebooks and from Luca", "org-method"),
        P("The orchestrator read the ranker code of the public pipeline on 2026-10-09 and wrote down its gaps. The public pipeline uses library entropy similarity, shifted matches and analog propagation. "
          "It uses a ppm error with a hand-set offset of {public_offset} ppm, a fragment score per adduct and cross terms with a fingerprint model. "
          "It ignores collision energy and instrument. It never reasons about the spectra of one molecule together. One threshold decides whether a library hit is real."),
        P("Those gaps are where engineered features can add something that the public models lack. The write-ups of Luca (user name yijiey) gave a method. The charter keeps these points:"),
        UL(["Organise features by entity level, and document each one in a table.",
            "State facts that follow from the observations. Do not feed in guesses about what is usually true. The hidden test holds structures that no database lists.",
            "A hand-drafted feature is worth its compute when the model cannot easily derive it from raw input. Summarise an energy series, a set of adducts or a fragmentation tree in a few numbers.",
            "Keep one layout for all settings. A feature means the same thing in both polarities and for every adduct, or the ledger splits it.",
            "Select with a cheap proxy before the expensive run, and write down what the team tried and dropped.",
            "Build the evaluation before the model, and never evaluate on what the model trained on."]),
        MDBlock(method, "Open the method notes of the charter (source text)"),
    ]
    return Section("organisation", "How the team organised the feature work", kids)
