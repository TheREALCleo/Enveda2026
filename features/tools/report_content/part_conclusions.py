"""Part 1: conclusions and what to do next. This is the first screen."""
from __future__ import annotations

import re

from .data import find_table
from .part_harness import command_block
from .mdhtml import plain
from .nodes import C, Callout, Code, D, DECISION, H, KPIs, LIMIT, MD, NOTE, P, Raw, STEPS, Section, Table, UL, WARN


def register(R):
    import yaml
    cfg = yaml.safe_load(R.inp.text("exp_yaml"))
    R.fact("chem_repr", cfg["chem"]["representation"], "experiments/default.yaml: chem.representation")
    R.fact("stage_weight_np", cfg["train"]["stratum_weight"]["np"], "experiments/default.yaml: train.stratum_weight.np")


def build(R) -> Section:
    F = R.F
    has_res = R.inp.has("res_readme")
    t = find_table(R.inp.text("exp_readme"), "#", "Command", "Produces")
    cmds = command_block(t)
    kids = [
        Callout("note", ["Read this part first. To act, read the harness part and the limits part next. "
                         "The other parts give the evidence. The feature table lists every ledger row, and the appendices hold every source document in full."],
                title="How to read this report"),
        KPIs([("{n_ranker}", "ranker features in {n_families} families"), ("{n_interface}", "interface columns"), ("{n_dropped}", "dropped rows, kept with reasons"),
              ("{sample_molecules}", "molecules in the development sample"), ("{src_total}", "sources checked"), ("{tests_all}", "tests that pass")]),
        H(3, "What exists", "concl-exists"),
        UL(["A feature ledger of {n_ledger} rows. {n_ranker} rows are ranker features, which are inputs for a candidate ranker. Each row has a definition, an example, a reason, a source, a cost and a leakage class. "
            "The families work at three levels: {n_mol} molecule, {n_cand} candidate and {n_pair} pair features.",
            "Code that builds every feature, with {tests_features} tests. It ran on a sample of {sample_molecules} molecules with {sample_pairs} candidate pairs, in two leakage regimes. An audit checked the result.",
            "A check of sources and of rare chemistry. One agent opened {src_opened} of the {src_total} sources at their origin. The same agent validated the detectors for rare groups on real carriers from other instruments.",
            "An experiment harness for your training laptop. It builds candidate pools, features, a cross-fitted ranker, MRR@25 tables and ablations. {tests_harness} tests cover it, and a toy run of every stage passes.",
            "Research reports for the three novelty classes, written before the feature work, with the experiments that decide the open choices."]),
        H(3, "What the checks cover", "concl-verified"),
        Table(["Item", "What the work did", "What the work did not do"], [
            ["Features", "Run on the sample. {tests_features} tests pass. Audited for dead, constant and duplicate features in two regimes.", "Nobody trained a model. No number is MRR@25. The families tuned their settings on the sample."],
            ["Rare chemistry", "Validated on real carriers from all of training, on other instruments.", "No timsTOF carrier exists for the rarest groups."],
            ["Sources", "An agent opened {src_opened} of {src_total} sources at their origin. The check corrected wrong claims.", "The agent read {src_abs} sources as an abstract or a record only."],
            ["Harness", "The harness has {tests_harness} tests, and the full suite of {tests_all} tests passes. A toy run passes {smoke_checks_w} checks.", "Nothing ran at full scale. Nothing ran on a GPU. Times are estimates."],
            ["Research", "Three agents read the literature, the threads and the public notebooks.", "The agents ran nothing. Nobody reproduced the participant claims."],
            ["This report", "Built from the files. A program checked the text against the main ASD-STE100 rules.", "The text is not certified. The author did not see the page from disk in a browser."],
        ], caption="What each part of the work verified, and what it did not."),
        H(3, "Findings that change decisions", "concl-findings"),
        UL(["Pools must hold candidates without reference spectra. Otherwise {n_artefact} library features identify the truth. [Details](#find-noref)",
            "Natural-product molecules are harder than Enveda-180 molecules. The fragmentation and analog features score {gap_np_lo:.2f} to {gap_np_hi:.2f} on them, against {gap_e180_lo:.2f} to {gap_e180_hi:.2f}. Trust the lower numbers. [Details](#find-gap)",
            "Measure the electron-mass offset on the hidden test file at run time. The sample shows a gap of {gap_mda} mDa, close to the mass of one electron. [Details](#find-electron)",
            "The public library gate lets wrong hits through. On the sample, {g9_wrong} of {g9_pass} hits that pass a gate of {gate_f5} are wrong. F5 used its own similarity, and not the public code. [Details](#find-gate)",
            "A merged spectrum is the sum of its single-energy spectra. Pool it once. [Details](#find-merged)",
            "The prior tables mark the truth in class-2 rows. The harness hides the row of the truth, which removes the mark. [Details](#find-prior)",
            "Only {np_clean} clean natural-product structures remain for validation. [Details](#find-np)",
            "In class 2, {n_c2_sig} of {n_pair_audited} pair features separate the truth from same-formula decoys. In class 1, {n_c1s_sig} do. The F4 features of mass and formula rank formulas and sit at 0.5 against isomers by construction. [Details](#audit-sep)",
            "The fragment tolerance of {tol_alt} ppm did not beat the default of {tol_ppm:g} ppm. [Details](#find-tolerance)"]),
        H(3, "Decisions that are yours", "concl-decisions"),
        P("The files mark these choices as open. Each row names the default and the part that explains it."),
        Table(["Decision", "Default in the files", "Where to read more"], [
            ["The two NIST-related constants", "Both stay in F5 until you decide. The hosts forbid NIST-derived data and models.", Raw('<a href="#src-licence">Licence flags</a>')],
            ["Pool policy", "The truth, plus {pool_train} training, {pool_coconut} COCONUT and {pool_pubchem} PubChem structures within {pool_ppm:g} ppm of the estimated mass.", Raw('<a href="#harness-decisions">Decisions of the harness</a>')],
            ["Treatment of the development sample", "The setting `split.dev_sample` is `{dev_mode}`. The harness scores the molecules out of fold in flagged strata. The other value is `{dev_mode_train_only}`.", Raw('<a href="#harness-devsample">Development sample</a>')],
            ["Form of the candidates", "The setting `chem.representation` is `{chem_repr}`. The harness writes every candidate as the canonical tautomer of the metric.", Raw('<a href="#harness-decisions">Decisions of the harness</a>')],
            ["Regime mix and strata weights", "Class 2 for every molecule, class 1 strict where the truth has another source. Equal weights. The natural-product weight is {stage_weight_np:g}.", Raw('<a href="#harness-decisions">Decisions of the harness</a>')],
            ["Verdict rule", "The interval excludes zero, the effect is at least {noise_floor}, and the harness gives no verdict under {verdict_min} molecules.", Raw('<a href="#harness-decisions">Decisions of the harness</a>')],
            ["Research choices", ("{n_decisions_res} decisions, among them the class-1 engine, the simulator to retrain and the class-2 first stage." if has_res else "The research files were not found."), Raw('<a href="#research">Research</a>')],
        ], caption="Decisions that the files leave to the owner."),
        DECISION("The hosts forbid NIST-derived data and models. Authors published the two constants, and they are not NIST data. You must say whether they are acceptable. "
                 "Replacing the guard is easy. Replacing the weights means a switch to the unweighted similarity.", title="Decision for the owner: NIST-related constants"),
        H(3, "The next commands", "concl-next"),
        WARN("Do not run the final holdout stage until every choice is frozen. The harness logs each use. Do not submit to Kaggle from this work. The owner decides when to submit."),
        STEPS(["Copy the repository and the data files to the training laptop. The harness README lists the files and the sizes.",
               "Create the Python environment with the pinned packages. RDKit must report {rdkit_version}.",
               "Run the test suite and the toy run. The toy run must end with the words ALL PASSED.",
               "Run `doctor` and read every line. The line for GPU training must say OK.",
               "Run the stages in order, from `keys` to `features`. Each stage is resumable.",
               "Train the ranker, then evaluate it. Read the strata before you read the total.",
               "Plan the ablations, run a quick look, then run the full set.",
               "Read the report that the harness writes. Treat the development-sample rows as an upper bound.",
               "Run the final holdout stage once, when every choice is frozen."]),
        Code(cmds),
        P("The harness part gives the estimates of time, disk and memory for each stage."),
    ]
    return Section("conclusions", "Conclusions and next steps", kids)
