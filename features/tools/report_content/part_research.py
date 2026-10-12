"""Part 3: the research that came before the feature work."""
from __future__ import annotations

import re

from . import mdhtml
from .data import find_table, table_rows
from .mdhtml import plain
from .nodes import C, D, DECISION, H, LIMIT, MD, NOTE, P, Raw, Section, Table, UL
from .part_families import MDBlock


def register(R):
    if not R.inp.has("res_readme"):
        return
    g, F = R.grab, R.F

    def m(name, pat, cast=str):
        g(name, "res_readme", pat, cast=cast)
    m("pub_hi", r"from (0\.\d+) down to (0\.\d+) is the same two-engine stack", float)
    m("pub_lo", r"from 0\.\d+ down to (0\.\d+) is the same two-engine stack", float)
    m("pub_lib_only", r"library-only submission scored (0\.\d+) on the public leaderboard", float)
    m("ent_lo", r"plain entropy matching reportedly reaches (0\.\d+) to 0\.\d+ MRR", float)
    m("ent_hi", r"plain entropy matching reportedly reaches 0\.\d+ to (0\.\d+) MRR", float)
    m("sim_gain", r"a perfect similarity engine adds about (0\.\d+)\.", float)
    m("c3_lo", r"is (\d+) to \d+% top-25 recall on class-3 molecules", int)
    m("c3_hi", r"is \d+ to (\d+)% top-25 recall on class-3 molecules", int)
    m("gl_top1", r"([\d.]+)% for ICEBERG 2\.0 and ([\d.]+)% for GLACIER", float)
    m("gl_glacier", r"and ([\d.]+)% for GLACIER \[paper\]", float)
    m("fp_lo", r"top-1 is about (\d+) to \d+% for fingerprint and contrastive models", int)
    m("fp_hi", r"top-1 is about \d+ to (\d+)% for fingerprint and contrastive models", int)
    m("flare", r"([\d.]+)% for the best joint-attention contrastive model \(FLARE\)", float)
    m("enc_a", r"A fingerprint encoder goes from ([\d.]+)% to [\d.]+% top-1", float)
    m("enc_b", r"A fingerprint encoder goes from [\d.]+% to ([\d.]+)% top-1", float)
    m("main_pool", r"The main pool is about ([\d,]+) structures", int)
    m("pc_pool", r"covers about (\d+)M structures", int)
    m("lgb_feats", r"four prebuilt LightGBM boosters over (\d+) features", int)
    m("pop_w", r"The popularity prior is (0\.\d+) ×", float)
    m("either_way", r"left the public score at (0\.\d+) either way", float)
    m("replay", r"A promotion rule tuned to (0\.\d+) on the replay", float)
    m("fpnet_train", r"scores (\d+)% top-1 on training structures and \d+% on timsTOF", int)
    m("fpnet_np", r"scores \d+% top-1 on training structures and (\d+)% on timsTOF", int)
    m("se_pub", r"about (0\.\d+) standard error on the public subset", float)
    m("part_se", r"differences of (0\.\d+) are inside the noise", float)
    t = find_table(R.inp.text("res_readme"), "Thread", "Author", "Ruling")
    F.add("n_rulings", len(t["rows"]), "Research/README.md: rows of the table of host rulings")
    t2 = find_table(R.inp.text("res_readme"), "#", "Experiment", "Decides")
    F.add("n_experiments", len(t2["rows"]), "Research/README.md: rows of the table of experiments")
    t3 = find_table(R.inp.text("res_readme"), "Component", "Serves", "Status")
    F.add("n_components", len(t3["rows"]), "Research/README.md: rows of the component map")
    m("pub_da", r"entropy similarity at (0\.\d+) Da inside a \d+ ppm", float)
    m("pub_ppm", r"entropy similarity at 0\.\d+ Da inside a (\d+) ppm", int)
    m("iso_max", r"same-formula track \(up to (\d+) isomers\)", int)
    m("m1_gain", r"worth \+(0\.\d+) MRR", float)
    m("sim_add", r"have added between nothing and about (0\.\d+) in this competition", float)
    m("dec_10", r"Everything above (\d+)% is a fingerprint predictor", int)
    m("e2e_lo", r"End-to-end spectrum-to-SMILES models reach (\d+) to \d+% top-1", int)
    m("e2e_hi", r"End-to-end spectrum-to-SMILES models reach \d+ to (\d+)% top-1", int)
    m("c3_stop", r"under about (\d+)% top-25 on date-held-out natural products", int)
    sec = re.search(r"^## Decisions that are yours\n(.*?)(?=^## )", R.inp.text("res_readme"), flags=re.S | re.M).group(1)
    F.add("n_decisions_res", len(re.findall(r"^\d+\. ", sec, flags=re.M)), "Research/README.md: numbered list under Decisions that are yours")
    if R.inp.has("ext_data"):
        g("ext_budget", "ext_data", r"The download budget was (\d+) GB", cast=int)
        g("ext_cover", "ext_data", r"already more than (\d+)% covered", cast=int)
        g("ext_add_lo", "ext_data", r"add about (\d+)% to \d+% in new structures", cast=int)
        g("ext_add_hi", "ext_data", r"add about \d+% to (\d+)% in new structures", cast=int)


def section_md(R, key: str, heading: str) -> str:
    t = R.inp.text(key)
    m = re.search(r"^## " + re.escape(heading) + r"\n(.*?)(?=^## |\Z)", t, flags=re.S | re.M)
    return m.group(1).strip() if m else ""


def build(R) -> Section:
    if not R.inp.has("res_readme"):
        return Section("research", "The research before the feature work", [
            LIMIT("The earlier research files were not found when this report was built. This part is empty. "
                  "Run the generator again with the option --research-dir and the path of the research folder. The research folder sits in the main checkout.",
                  title="Research files missing")])
    F = R.F
    inp = R.inp
    comp = find_table(inp.text("res_readme"), "Component", "Serves", "Status")
    comp_rows = [[MD(c) for c in r] for r in comp["rows"]]
    host = find_table(inp.text("res_readme"), "Thread", "Author", "Ruling")
    host_rows = [[MD(c) for c in r] for r in host["rows"]]
    exp = find_table(inp.text("res_readme"), "#", "Experiment", "Decides")
    exp_rows = [[MD(c) for c in r] for r in exp["rows"]]
    held = find_table(inp.text("ext_data"), "Directory", "Source and version") if inp.has("ext_data") else None
    held_rows = [[MD(c.replace("](#", "](#app-ext_data--")) for c in r] for r in held["rows"]] if held else []
    disc = section_md(R, "res_readme", "Discrepancies and things to treat with care")
    notread = section_md(R, "res_readme", "What was not read")
    decisions = section_md(R, "res_readme", "Decisions that are yours")
    kids = [
        P("Before the feature work, three agents each wrote one research report, one for each novelty class. They read the literature, the Kaggle threads and the code of the public notebooks. "
          "The reports date from 2026-10-08 and 2026-10-09. The agents ran, trained, downloaded for training and submitted nothing. So no number in this part is a measurement of this project."),
        P("The reports label each statement by its kind. This report keeps the labels."),
        UL(["**Host ruling.** A statement in a thread, written by an account that Kaggle marks as a competition host or as Kaggle staff.",
            "**Paper's claim.** A claim of a publication or a preprint. The research marks preprints.",
            "**Participant's unreproduced claim.** A claim of a Kaggle participant that nobody reproduced. Do not weight it by the rank of the participant.",
            "**The agent's judgement.** An inference of the research agent, and not a measurement by anyone."]),
        H(3, "The short version", "res-short"),
        UL(["The plan mostly survives. The reranker that has evidence behind it is a forward spectrum simulator. The generator that has evidence behind it takes a predicted fingerprint and a formula as its condition.",
            "Two models serve all classes. A spectrum-to-fingerprint encoder serves the class-2 first stage and feeds the class-3 generator. A forward simulator ranks class-2 isomers and scores class-3 candidates.",
            "All three reports reach the same fusion rule. Put every candidate from every source on one calibrated probability scale, and sort. Fixed slots for each source are a workaround for uncalibrated scores.",
            "No published number measures this test. Library papers do not test timsTOF spectra against Orbitrap references. Retrieval benchmarks hold well-studied compounds. De novo benchmarks hold database-listed molecules. So each report ends in a cheap local experiment.",
            "The expected value falls steeply from class 1 to class 3. A correct library hit is cheap. Class 2 is where most of the model work pays. For class 3 the agent estimates {c3_lo} to {c3_hi} percent top-25 recall for a legal pipeline.",
            "The public notebooks run one program. Every notebook from {pub_hi} down to {pub_lo} is the same two-engine stack with other constants. So the spread among the top notebooks is noise.",
            "Compliance has teeth. A host wrote that the final check can remove teams from the leaderboard. Reuse code under MIT or Apache-2.0, and retrain the weights."]),
        H(3, "What the public pipeline does", "res-public"),
        P("The second pass sorted the Code tab by public score on 2026-10-08. It read the code of the top notebooks. This describes what other participants run, so that the owner knows its weak points. It is not a recommendation."),
        UL(["One lineage. Everything at {pub_floor:.2f} and above combines two engines. The first engine holds a fingerprint network, a gradient-boosted ranker and an analog generator. "
            "The second engine is the analog-propagation engine of another author. The source of the first engine is in a non-commercial dataset. No agent read it.",
            "Library matching uses the raw training file, keyed by the stored `inchikey14` and not by the metric key. It scores entropy similarity at {pub_da} Da inside a {pub_ppm} ppm window. It ignores collision energy and instrument, and it never merges the spectra of one molecule.",
            "One hard gate decides class 1: the best similarity must reach {gate}. There is no margin over the runner-up, no isomer check and no count of spectra that agree. A paper measured about {paper_wrong} percent of wrong exact-structure matches at that threshold.",
            "Generated structures go through the same ranker as database candidates. They get no reserved slot and no popularity bonus, while documented structures get both.",
            "The main pool holds about {main_pool} structures. A separate PubChem channel covers about {pc_pool} million structures and scores them by fingerprint only. The main ranker is four LightGBM boosters over {lgb_feats} features.",
            "The popularity prior adds {pop_w} times the sum of the log counts of substances and of PubMed records to standardised scores.",
            "The authors give their own evidence that their validation misleads. Switching the forward models off left the public score at {either_way}. A promotion rule tuned to {replay} on the replay lowered the leaderboard score. "
            "Their fingerprint model scores {fpnet_train} percent top-1 on training structures and {fpnet_np} percent on timsTOF natural products that it did not fit."]),
        H(3, "Class 1: structures with public reference spectra", "res-c1"),
        UL(["**Paper's claim.** Entropy similarity gave the best result among many scores, and across instrument types. Even at a threshold of {gate}, about {paper_wrong} percent of exact-structure matches are wrong because of isomers.",
            "**Participant's unreproduced claims.** A library-only submission scored {pub_lib_only} on the public leaderboard. Plain entropy matching reaches {ent_lo} to {ent_hi} MRR on timsTOF natural-product molecules against other-instrument references. "
            "If both hold, class 1 is about a sixth of the test, and a perfect similarity engine adds about {sim_gain}.",
            "**The agent's judgement.** The points are in the open-set decision, which says whether a library hit is real, and in library hygiene. They are not in a better similarity score. "
            "Build a clean library keyed by the metric key. Search it by neutral mass with entropy and cosine scores. Add a calibrated hit-confidence model. Nothing published does this for small molecules.",
            "**Open.** The engine: classical scores, DreaMS embeddings, an own encoder, or MS2DeepScore. A cross-instrument test on training data decides it.",
            "**Host ruling.** The hosts allow the DreaMS weights. The hosts forbid NIST-derived resources. Data that sat on GNPS for about six months before the competition, and that nobody took down, is fair game. This holds even when NIST matching made its annotations."]),
        H(3, "Class 2: known structure, no public spectra", "res-c2"),
        UL(["**Paper's claim.** On the formula-known benchmark, with up to {iso_max} isomers, the top-1 rate of fingerprint and contrastive models is {fp_lo} to {fp_hi} percent. FLARE reaches {flare} percent. "
            "ICEBERG reaches {gl_top1} percent and GLACIER {gl_glacier} percent. A fingerprint encoder trained with simulated spectra goes from {enc_a} to {enc_b} percent. The MetFrag authors say that a selection by formula risks losing the correct candidate when the formula is uncertain.",
            "**Participant's unreproduced claims.** Off-the-shelf simulators added between nothing and about {sim_add} MRR in this competition. The top notebooks switch ICEBERG off. "
            "One participant found the M+1 peak of the precursor usable for {iso_part} percent of molecules, worth {m1_gain} MRR.",
            "**Host ruling.** MassSpecGym checkpoints for ICEBERG and GLACIER are fine. The hosts allow training on private cloud compute. They accept PubChem structures for retrieval.",
            "**The agent's judgement.** Build the forward simulator first and retrain it for timsTOF. Use a simple wide first stage meanwhile. Use no hard formula filter. Fuse by calibrated probability, and not by fixed slots.",
            "**Open.** The first stage: a fingerprint encoder with simulated spectra, a contrastive retriever, or a plain fingerprint model. More open choices: which simulator, and whether to use popularity priors."]),
        H(3, "Class 3: novel structures", "res-c3"),
        UL(["**Host ruling.** Class 3 is absent from both PubChem and COCONUT. The hosts give no class proportions.",
            "**Paper's claim.** Every method above {dec_10} percent top-1 on the de novo benchmark first predicts a fingerprint and then decodes a structure with a language model. Other designs score between {e2e_lo} and {e2e_hi} percent. "
            "None of these numbers measures class 3, because every benchmark molecule is database-listed.",
            "**The agent's judgement.** A legal pipeline reaches about {c3_lo} to {c3_hi} percent top-25 recall on class-3 molecules. That is at or below the noise of the public leaderboard unless class 3 is large.",
            "**Plan.** Modify the best analogs by simple rules into the low-value slots. Measure virtual libraries first. Build a decoder only if the class-2 fingerprint model is good. "
            "Stop at the analog modification if a retrained decoder scores under about {c3_stop} percent on date-held-out natural products."]),
        H(3, "The component map", "res-components"),
        P("Favoured means that the reports found clear evidence. Open means that the options are close and the choice is the owner choice. The table is source text of the research synthesis."),
        Table(["Component", "Serves", "Status"], comp_rows, caption="Component map. Source: Research/README.md."),
        H(3, "Host rulings", "res-rulings"),
        P("The research found {n_rulings} host and staff rulings that were not yet in competition.md. The table lists them with the thread, the author and the ruling. The agents read all of them on 2026-10-08 or later."),
        Table(["Thread", "Author", "Ruling", "Read by agent"], host_rows, caption="Host rulings. Source: Research/README.md.", cls="md"),
        H(3, "Proposed experiments", "res-experiments"),
        P("The research proposes {n_experiments} experiments, cheapest first. They need the official metric key, so they must run on Kaggle or on a Linux machine. "
          "Three rules repeat in all reports. Hold out by the metric key across every library. Resample held-out molecules to the spectra count of the test. Never report a gain on the panel that tuned it."),
        Table(["#", "Experiment", "Decides", "Source"], exp_rows, caption="The proposed experiments. Source: Research/README.md."),
        H(3, "Discrepancies and things to treat with care", "res-discrepancies"),
        MDBlock(disc, "Open the discrepancies, as the research synthesis states them (source text)"),
        H(3, "What the research did not read", "res-notread"),
        MDBlock(notread, "Open the list of unread and partly read sources (source text)"),
        H(3, "External data held locally", "res-external"),
        P("The earlier session downloaded external data under a budget of {ext_budget} GB. It followed three rules: reputable hosts only, a malware check, and no source that training already covers by more than {ext_cover} percent. "
          "Four independent probes agree that current open electrospray libraries add only about {ext_add_lo} to {ext_add_hi} percent of new structures. More open library spectra add acquisitions of known structures and no new chemistry."),
        (Table(["Directory", "Source and version", "Licence as stated", "Bytes", "What it is", "Overlap with training"], held_rows,
               caption="External data held locally. Source: external-data.md.", cls="md") if held_rows else NOTE("The file external-data.md was not found, so this report does not list the external data.")),
        DECISION("Decide which of the research decisions to take first. The research synthesis lists {n_decisions_res}. The first three are the class-1 engine, the simulator to retrain and the class-2 first stage.",
                 title="Decisions that are yours, from the research"),
        MDBlock(decisions, "Open the decisions as the research synthesis lists them (source text)"),
    ]
    return Section("research", "The research before the feature work", kids)
