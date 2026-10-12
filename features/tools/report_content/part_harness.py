"""Part 10: the experiment harness."""
from __future__ import annotations

import re

import yaml

from . import diagrams, mdhtml
from .data import find_table, num
from .mdhtml import plain
from .nodes import C, D, DECISION, Fig, H, LIMIT, MD, NOTE, P, Raw, Section, STEPS, Table, UL, WARN, Code

STAGE_NOTE = {
    "smoke": "A toy run of every stage",
    "doctor": "Versions, hashes, GPU and disk",
    "keys": "Metric key of every training structure",
    "split": "Molecules, folds and holdout",
    "pools": "Candidate index and one pool per molecule",
    "library": "Labelled library and prior tables",
    "features": "All ranker features per pair, both regimes",
    "train": "Cross-fitted XGBoost ranker",
    "evaluate": "MRR@25 with intervals",
    "ablate": "Feature sets added or left out",
    "report": "Tables and one HTML file",
    "final": "One scoring of the holdout",
}


def commands(R):
    t = find_table(R.inp.text("exp_readme"), "#", "Command", "Produces")
    return t


def command_block(t: dict) -> str:
    """The commands of the README table as one shell block. Cells with several commands are split."""
    lines = []
    for r in t["rows"]:
        spans = re.findall(r"`([^`]+)`", r[1])
        out, base = [], None
        for sp in spans:
            if sp.startswith("&"):
                out.append(sp)
                m = re.match(r"(& \$py -m experiments \w+)", sp)
                base = m.group(1) if m else None
            elif sp.startswith("--") and base:
                out.append(base + " " + sp)
            else:
                out.append("& $py -m experiments " + sp)
        pre = plain(re.split(r"`", r[1])[0]).strip().rstrip(":")
        note = plain(r[2]).split(". ")[0]
        if len(note) > 110:
            note = note[:107].rsplit(" ", 1)[0] + "..."
        head = f"# step {plain(r[0])}" + (f" ({pre})" if pre else "") + f": {note}"
        lines.append(head)
        lines.extend(out)
    return "\n".join(lines)


def stage_of(cmd: str) -> str:
    c = plain(cmd)
    if "--final" in c and "train" in c:
        return "final"
    m = re.search(r"experiments (\w+)", c)
    if m:
        return m.group(1)
    if "pytest" in c:
        return "tests"
    return "other"


def register(R):
    g, F = R.grab, R.F
    t = R.inp.text("exp_readme")
    cfg = yaml.safe_load(R.inp.text("exp_yaml"))
    g("dev_cores", "exp_readme", r"development machine \((\d+) cores, \d+ GB, no NVIDIA GPU\)", cast=int)
    g("dev_ram", "exp_readme", r"development machine \(\d+ cores, (\d+) GB, no NVIDIA GPU\)", cast=int)
    g("lap_cores", "exp_yaml", r"training laptop \((\d+) cores, \d+ GB, RTX 5070 Ti \d+ GB\)", cast=int)
    g("lap_ram", "exp_yaml", r"training laptop \(\d+ cores, (\d+) GB, RTX 5070 Ti \d+ GB\)", cast=int)
    g("lap_vram", "exp_yaml", r"training laptop \(\d+ cores, \d+ GB, RTX 5070 Ti (\d+) GB\)", cast=int)
    g("smoke_checks_w", "exp_readme", r"passes its (\w+) checks in about (\w+) minutes")
    g("smoke_min_w", "exp_readme", r"passes its \w+ checks in about (\w+) minutes")
    g("disk_in", "exp_readme", r"besides the ([\d.]+) GB of inputs", cast=float)
    g("disk_index", "exp_readme", r"about (\d+) GB for the candidate index", cast=int)
    g("disk_out", "exp_readme", r"and about (\d+) GB of outputs", cast=int)
    g("dev_np_usable", "exp_readme", r"(\d+) are usable as queries", cast=int)
    g("dev_np_in", "exp_readme", r"are usable as queries, and (\d+) of those are in the", cast=int)
    g("dev_size", "exp_readme", r"in the (\d+)-molecule development sample \(\d+ natural products", cast=int)
    g("dev_clean_np", "exp_readme", r"Only (\d+) usable natural-product structures are outside it", cast=int)
    g("dev_fold_n", "exp_readme", r"one fifth of them \((\d+) of \d+, \d+ of them natural products\)", cast=int)
    g("dev_fold_np", "exp_readme", r"one fifth of them \(\d+ of \d+, (\d+) of them natural products\)", cast=int)
    g("dev_np_cv", "exp_readme", r"from about (\d+) natural-product training molecules where `train_only`", cast=int)
    g("dev_np_cv_alt", "exp_readme", r"where `train_only` has about (\d+)\.", cast=int)
    g("dev_toy_drop", "exp_readme", r"was (0\.\d+) lower under the default", cast=float)
    g("dev_split_pm", "exp_readme", r"about ([\d,]+) pseudo-molecules, folds", cast=int)
    F.add("n_items_before", len(ledger_items(R)), "features/LEDGER.md: numbered items under Before the expensive runs")
    F.add("xgb_depth", cfg["train"]["xgb"]["max_depth"], "experiments/default.yaml: train.xgb.max_depth")
    F.add("xgb_eta", cfg["train"]["xgb"]["eta"], "experiments/default.yaml: train.xgb.eta")
    F.add("xgb_rounds", cfg["train"]["xgb"]["rounds"], "experiments/default.yaml: train.xgb.rounds")
    F.add("xgb_stop", cfg["train"]["xgb"]["early_stopping"], "experiments/default.yaml: train.xgb.early_stopping")
    F.add("eval_k", cfg["evaluate"]["k"], "experiments/default.yaml: evaluate.k")
    tt = commands(R)
    for r in tt["rows"]:
        st = stage_of(r[1])
        bare = re.fullmatch(r"&? ?\$py -m experiments \w+", plain(r[1]).strip()) is not None
        tcell = re.split(r" \(", plain(r[3]).strip())[0]
        if st == "features" and bare:
            F.add("t_features", tcell, "experiments/README.md: commands table, time of the features stage")
        if st == "train" and bare:
            F.add("t_train", tcell, "experiments/README.md: commands table, time of the train stage")
        if st == "ablate" and bare:
            F.add("t_ablate", tcell, "experiments/README.md: commands table, time of the full ablate stage")
    g("pub_floor", "exp_readme", r"every public pipeline at (0\.\d+) and above", cast=float)
    F.add("n_seeds", len(cfg["train"]["seeds"]), "experiments/default.yaml: number of train.seeds")
    F.add("n_folds", cfg["split"]["n_folds"], "experiments/default.yaml: split.n_folds")
    F.add("pool_train", cfg["pools"]["max_train"], "experiments/default.yaml: pools.max_train")
    F.add("pool_coconut", cfg["pools"]["max_coconut"], "experiments/default.yaml: pools.max_coconut")
    F.add("pool_pubchem", cfg["pools"]["n_pubchem"], "experiments/default.yaml: pools.n_pubchem")
    F.add("pool_ppm", cfg["pools"]["window_ppm"], "experiments/default.yaml: pools.window_ppm")
    F.add("dev_mode", cfg["split"]["dev_sample"], "experiments/default.yaml: split.dev_sample")
    F.add("dev_mode_train_only", "train_only", "experiments/default.yaml: the other value of split.dev_sample")
    F.add("verdict_min", cfg["evaluate"]["min_molecules"], "experiments/default.yaml: evaluate.min_molecules")
    F.add("boot", cfg["evaluate"]["bootstrap"], "experiments/default.yaml: evaluate.bootstrap")
    F.add("hold_e180", cfg["split"]["holdout_fraction"]["e180"], "experiments/default.yaml: split.holdout_fraction.e180")
    F.add("hold_np", cfg["split"]["holdout_fraction"]["np"], "experiments/default.yaml: split.holdout_fraction.np")
    F.add("n_e180_random", cfg["queries"]["n_e180_random"], "experiments/default.yaml: queries.n_e180_random")
    F.add("harness_seed", cfg["seed"], "experiments/default.yaml: seed")


def decisions(R):
    sec = re.search(r"## Decisions you may want to overrule\n(.*?)(?=\n## )", R.inp.text("exp_readme"), flags=re.S).group(1)
    items = re.split(r"\n(?=\d+\. )", "\n" + sec.strip())
    out = []
    for it in items:
        it = it.strip()
        m = re.match(r"(\d+)\. \*\*(.+?)\*\*(.*)", it, flags=re.S)
        if m:
            out.append((int(m.group(1)), m.group(2).strip(), m.group(3).lstrip(" :").strip()))
    return out


def ledger_items(R):
    sec = re.search(r"## Before the expensive runs\n(.*?)\n## Method notes", R.inp.text("ledger_md"), flags=re.S).group(1)
    out = {}
    for m in re.finditer(r"^(\d+)\. \*\*(.+?)\*\*", sec, flags=re.M):
        out[int(m.group(1))] = m.group(2).rstrip(".:")
    return out


def build(R) -> Section:
    F = R.F
    t = commands(R)
    # stages for the diagram
    stages, seen = [], {}
    for r in t["rows"]:
        st = stage_of(r[1])
        if st in ("tests", "other"):
            continue
        time = re.split(r" \(|:| on ", plain(r[3]))[0]
        bare = re.fullmatch(r"&? ?\$py -m experiments \w+", plain(r[1]).strip()) is not None
        if st in seen:
            if bare and st == "ablate":
                stages[seen[st]]["time"] = time
            continue
        seen[st] = len(stages)
        stages.append({"name": st if st != "final" else "final holdout", "note": STAGE_NOTE.get(st, ""), "time": time, "key": st in ("features", "train")})
    fig = diagrams.diagram_harness(stages)
    cmd_rows = [[MD(c) for c in r] for r in t["rows"]]
    items = ledger_items(R)
    h_map = {}
    mt = find_table(R.inp.text("exp_readme"), "#", "Item", "Where")
    for r in mt["rows"]:
        h_map[int(plain(r[0]))] = r[2]
    map_rows = []
    for n in sorted(items):
        how = h_map.get(n)
        if how is None:
            how = {13: "`experiments/priors.py` hides the row of the truth in class-2 rows. A test shows that the result equals tables built without that row.",
                   14: "The setting `split.dev_sample` decides how the sample molecules are scored. The section on the development sample below gives the details."}.get(n, "")
        map_rows.append([int(n), D(items[n]), MD(how)])
    dec_rows = []
    for n, title, md in decisions(R):
        body, _ = mdhtml.convert(md, heading_shift=3, link_map=mdhtml.ext_only)
        dec_rows.append([n, D(title), Raw(body)])
    cmd_block = command_block(t)
    kids = [
        P("The harness tests whether the features improve molecule-level MRR@25 on held-out molecules. It tests them in sets. "
          "It is the next thing for the owner to run. The agent that built it wrote the runbook in `experiments/README.md`. This part summarises it and keeps its facts."),
        H(3, "Stages", "harness-stages"),
        Fig(fig, "The harness starts with a toy check, and the feature stage and the ablations are the long steps",
            "Flow diagram in two rows of boxes. Each box names a stage and gives its time estimate on the training laptop. The stages run from the toy run to the final holdout.",
            "Source: the commands table of `experiments/README.md` and `python -m experiments --help`. All times are estimates for the laptop, scaled from toy runs. Nothing ran at full scale.",
            id="fig-harness", minw=860),
        P("Each stage is resumable. Finished chunks stay on disk, and a rerun skips them. The stage `smoke` runs every stage at toy scale and ends with the words ALL PASSED."),
        H(3, "What ran, and what did not run", "harness-run"),
        LIMIT("The development machine has {dev_cores} cores, {dev_ram} GB of memory and no NVIDIA GPU. On it, {tests_all} tests pass. "
              "The stage `smoke` runs every stage at toy scale and passes its {smoke_checks_w} checks in about {smoke_min_w} minutes. "
              "Nothing ran at full scale. Nothing trained on a GPU. Every time, disk and memory figure for the laptop is an estimate scaled from toy runs.",
              title="Estimates only"),
        P("The training laptop has {lap_cores} cores, {lap_ram} GB of memory and a GPU with {lap_vram} GB. Each stage prints its real rate and the time left. "
          "The stages `doctor` and `ablate --plan` measure before you commit."),
        H(3, "Runbook", "harness-run-book"),
        WARN("Do not run the final holdout stage until every choice is frozen. The harness logs each use in `holdout_log.json`. Do not submit to Kaggle from this work. The owner decides when to submit."),
        P("Run the stages in the order below, from the repository root. Every setting is in `experiments/default.yaml`. "
          "To override a setting, pass the same file with `--config` to every stage. The outputs go to `data/experiments/main/`, which git ignores."),
        Table(["#", "Command", "Produces", "Time (estimate)", "Disk and memory (estimate)"], cmd_rows,
              caption="The commands in order, with the estimates of the harness agent. Source: `experiments/README.md`.", cls="md"),
        Code(cmd_block),
        P("The long stages are `features` and the full `ablate` run. The README estimates {t_features} for `features` and {t_ablate} for the full `ablate` run. It estimates {t_train} for one `train` run. The README calls the estimates for `train` and `ablate` guesses, and the command `ablate --plan` measures the real time."),
        P("The candidate index needs about {disk_index} GB of free disk. The outputs need about {disk_out} GB. Both come on top of the {disk_in} GB of inputs. "
          "The README lists what to copy to the laptop: the repository, the training file, the PubChem files and the COCONUT file."),
        H(3, "The ranker", "harness-ranker"),
        P("The primary ranker is XGBoost with the LambdaMART objective. It trains on the GPU after a probe with a tiny model, and it falls back to all CPU cores. "
          "Early stopping uses MAP at {eval_k}, which equals MRR@25 when one candidate is relevant. Two cross-checks use the same interface: LightGBM with a rank objective and scikit-learn `HistGradientBoosting`."),
        P("The reason is that boosted trees over feature tables are what every public pipeline at {pub_floor:.2f} and above uses in this competition. "
          "XGBoost is the library with a CUDA trainer in its Windows wheel. The settings are defaults that nobody tuned: depth {xgb_depth}, eta {xgb_eta}, up to {xgb_rounds} rounds and a stop after {xgb_stop}. "
          "The harness trains {n_folds} folds with {n_seeds} seeds."),
        H(3, "What each item before the expensive runs became", "harness-items"),
        P("The charter lists {n_items_before} things that the family reports said will matter when the features meet a real pool. The table shows what the harness does for each one."),
        Table(["#", "Item in the ledger", "What the harness does (source text)"], map_rows,
              caption="The items of the section Before the expensive runs, and what the harness does for each. Source: `features/LEDGER.md` and `experiments/README.md`."),
        P("The harness found two problems that the ledger did not know."),
        UL(["The prior tables of F3 leak in class-2 rows when used directly. The harness hides the row of the truth.",
            "Mixed SMILES conventions across the candidate sources can mark the truth. The harness writes every candidate as the canonical tautomer of the metric. "
            "Identity stays the key of the original string, because a few canonical SMILES re-key differently."]),
        H(3, "Decisions that the owner can overrule", "harness-decisions"),
        P("The agent made these choices and marked them as open. Each one changes what the numbers mean."),
        Table(["#", "Setting", "What the README says (source text)"], dec_rows,
              caption="Decisions that the owner can overrule. Source: the decisions section of `experiments/README.md`."),
        H(3, "The development sample", "harness-devsample"),
        P("Training holds {np_struct} timsTOF natural-product structures. {dev_np_usable} of them are usable as queries. {dev_np_in} of those are in the development sample of {dev_size} molecules. "
          "The feature families used that sample to choose matching settings and to prune features. No model was ever fitted to those molecules, but the features have seen their answers in diagnostics. "
          "Only {dev_clean_np} usable natural-product structures lie outside the sample."),
        P("The setting `split.dev_sample` decides how the harness treats the {dev_size} molecules. They always carry their own strata, `np_dev` and `e180_dev`."),
        UL(["The default is `{dev_mode}`. The molecules join the cross-validation folds like all others, and the harness scores them out of fold. The harness reports them only as `np_dev` and `e180_dev`, after the clean strata. They never join `np`, `e180`, `e180_xref` or `all`.",
            "The other value is `{dev_mode_train_only}`. The molecules sit in the train-only fold, which is fold `-1` in the files. Every model trains on them, and none scores them."]),
        P("Read the rows for these strata with care. A gain seen only there is an upper bound, because the families tuned the features on those molecules. "
          "No gain even there is good evidence that a feature set does not help. The verdicts say so and never read helps. Every table has a column with the reason, and the report tints those rows."),
        UL(["Early stopping never reads a sample molecule. Each fit stops on the clean molecules of the next fold, in both modes.",
            "The final holdout never holds a sample molecule, and the final-holdout fits are identical in both modes.",
            "A clean number from cross-validation does differ between the modes. Under the default, the model has not trained on the sample molecules of the scored fold. That is {dev_fold_n} of the {dev_size} molecules, and {dev_fold_np} of them are natural products.",
            "So a clean natural-product number comes from about {dev_np_cv} natural-product training molecules, where `{dev_mode_train_only}` has about {dev_np_cv_alt}. That is less training data and not contamination. Its size at full scale is not measured.",
            "On a toy run with tiny models, the class-2 natural-product number was {dev_toy_drop} lower under the default. It warns the reader and is not an estimate."]),
        P("To measure the effect, run the optional step `10a`.It trains with `{dev_mode_train_only}` under another name and compares the two runs. Nothing is rebuilt. "
          "Nobody can score a table built with `{dev_mode_train_only}` later without a new run of `split` and `features --fresh`."),
        P("The holdout has no natural products by default. The setting `split.holdout_fraction.np` is {hold_np}. With {dev_clean_np} clean structures, a holdout share holds few molecules and costs the cross-validation much of its power. "
          "So the holdout, which holds Enveda-180 molecules only, cannot confirm a natural-product claim."),
    ]
    return Section("harness", "The experiment harness", kids)
