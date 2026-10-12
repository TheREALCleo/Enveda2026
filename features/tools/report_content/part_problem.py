"""Part 2: the problem, the rules and a glossary."""
from __future__ import annotations

import re

from .data import find_table, table_rows
from .mdhtml import plain
from .nodes import C, D, DL, H, LIMIT, MD, NOTE, P, Raw, Section, Table, UL

GLOSSARY = [
    ("Molecule", "The unknown compound to identify. It has between {spectra_min} and {spectra_max} spectra in the test. The submission holds one ranked list for each molecule."),
    ("Spectrum (MS/MS)", "A list of peaks. A peak is a pair of an m/z value and an intensity. Think of a sparse vector with a position and a height for each entry."),
    ("m/z", "The position of a peak. For an ion with one charge, it is close to the mass of the ion in daltons."),
    ("Intensity and base peak", "The height of a peak. The base peak is the tallest peak. The files scale it to one."),
    ("Precursor", "The intact ion that the instrument selects and breaks. Its m/z sits in the column `precursor_mz`."),
    ("Fragment", "A piece that the break produces. Its peak sits below the precursor in m/z."),
    ("Adduct", "The charged form of the molecule that the instrument sees. Examples are `[M+H]+` (a proton added), `[M+Na]+` (sodium added) and `[M-H]-` (a proton removed). The adduct fixes the neutral mass behind a precursor."),
    ("Polarity", "Positive or negative ion mode. A molecule can have spectra in one mode or in both."),
    ("Collision energy", "The energy of the collisions that break the precursor, in eV. A higher energy gives more and smaller fragments. A merged spectrum lists several energies."),
    ("Neutral loss", "The mass difference between the precursor and a fragment. A fixed loss, such as a sugar unit, points to a chemical group."),
    ("Diagnostic ion", "A fragment whose m/z points to one chemical group."),
    ("Isotope peaks (M+1, M+2)", "Small peaks that sit about one and two daltons above a peak. They come from heavy atoms: heavy carbon, chlorine, bromine and sulfur."),
    ("Mass defect", "The decimals of the exact mass. It follows the share of hydrogen in the molecule."),
    ("ppm and mDa", "Two units of mass error. Parts per million is relative. A millidalton is absolute. A fixed error in mDa is a larger error in ppm for a light ion."),
    ("Formula and isomer", "A formula counts the atoms. Isomers are different structures with one formula. The hard part of the task is to rank isomers."),
    ("Truth and decoy", "The truth is the correct structure of a sample molecule. A decoy is any other candidate. A same-formula decoy has the formula of the truth."),
    ("Tautomer", "One of several forms of a molecule that differ in the place of a hydrogen. The metric merges them with a canonical form."),
    ("SMILES and InChIKey", "A SMILES is a text string that encodes a structure. An InChIKey is a hash of the structure. The metric uses the first block of the key as the identity."),
    ("Natural product", "A molecule that nature makes. The hidden test holds nature-like molecules."),
    ("Library and reference spectrum", "A library is the set of labelled training spectra. A reference spectrum is a library spectrum of a known structure."),
    ("Entropy similarity", "A score for how well two spectra match. It treats each spectrum as a distribution of intensity."),
    ("Candidate and pool", "A candidate is a proposed structure. A pool is the set of candidates that the system considers for one molecule."),
    ("timsTOF and Orbitrap", "Two types of mass spectrometer. The hidden test comes from a Bruker timsTOF. Most other training libraries come from Orbitrap and other instruments."),
    ("Quadrupole isolation", "The step that selects the precursor. Its window removes part of the isotope peaks, so isotope ratios in a spectrum are lower than natural ratios."),
    ("Within-molecule AUC", "The chance that the truth has a higher feature value than a random decoy of the same molecule, averaged over molecules. The value {auc_half} means no signal."),
    ("MRR@25", "The mean reciprocal rank with a cut at {max_guesses}. A molecule scores one divided by the rank of its first correct candidate, or zero when no guess among {max_guesses} matches."),
    ("Novelty class", "Class 1 has public reference spectra. Class 2 has no spectra, but the structure is in PubChem or COCONUT. Class 3 is in neither database."),
    ("Leakage regime", "The rule for which library rows a feature can see. In class 2 the library hides every row of the true structure. In class 1 it hides the rows from the source of the molecule."),
]


def register(R):
    g, F = R.grab, R.F
    g("rr1", "competition", r"ranks 1, 2, and 25 contributes ([\d.]+), [\d.]+, and [\d.]+ respectively", cast=float)
    g("rr2", "competition", r"ranks 1, 2, and 25 contributes [\d.]+, ([\d.]+), and [\d.]+ respectively", cast=float)
    g("rr25", "competition", r"ranks 1, 2, and 25 contributes [\d.]+, [\d.]+, and ([\d.]+) respectively", cast=float)
    g("deadline_final", "agents", r"Final submission deadline is ([A-Za-z]+ \d+, \d{4}), \d\d:\d\d UTC")
    g("deadline_time", "agents", r"Final submission deadline is [A-Za-z]+ \d+, \d{4}, (\d\d:\d\d UTC)")
    g("deadline_entry", "competition", r"\| Entry / rules acceptance deadline \| ([A-Za-z]+ \d+, \d{4}) \|")
    g("runtime_w", "agents", r"within (\w+) hours")
    g("subs_w", "agents", r"(\w+) submissions per day")
    g("final_sel_w", "agents", r"submissions per day, (\w+) final selections")
    g("mass_lo", "data", r"Neutral monoisotopic masses \*\*(\d+)[–-][\d,]+ Da\*\*", cast=int)
    g("mass_hi", "data", r"Neutral monoisotopic masses \*\*\d+[–-]([\d,]+) Da\*\*", cast=int)
    g("mass_med", "data", r"median \*\*(\d+) Da\*\*", cast=int)
    g("adducts_w", "data", r"The supplied list contains \*\*(\w+)\*\* test adducts")
    for nm, col in (("train_rows", "Rows"), ("train_cols", "Columns"), ("train_bytes", "Bytes")):
        R.tablecell(nm, "data", ("File", "Bytes", "Rows"), {"File": "train.parquet"}, col, int)
    R.tablecell("ph_rows", "data", ("File", "Bytes", "Rows"), {"File": "test.parquet"}, "Rows", int)
    g("train_structs", "data", r"\| `train.parquet` \|[^|]*\|[^|]*\|[^|]*\| ([\d,]+) distinct", cast=int)
    t = find_table(R.inp.text("data"), "ingest_lib", "Spectra")
    F.add("n_libs", len(t["rows"]), "data.md: rows of the table of training libraries")
    g("e180_spectra", "data", r"\| `enveda-180` \| ([\d,]+) \|", cast=int)
    g("e180_structs", "data", r"\| `enveda-180` \| [\d,]+ \| ([\d,]+) \|", cast=int)
    g("np_ex_structs", "data", r"\| `enveda-np-examples` \| [\d,]+ \| (\d+) \|", cast=int)
    g("np_ex_spectra", "data", r"has \*\*([\d,]+) spectra\*\*, rather than", cast=int)
    g("prize_total", "competition", r"Total: \*\*USD ([\d,]+)\*\*", cast=int)
    g("key_chars", "agents", r"first (\d+) characters of the InChIKey", cast=int)
    g("np_extra", "data", r"all (\d+) extra training rows", cast=int)
    for k in ("subs_w", "final_sel_w"):
        F.set(k, F[k].lower(), F.origin[k] + " (lower case)")


def build(R) -> Section:
    F = R.F
    lib_t = find_table(R.inp.text("data"), "ingest_lib", "Spectra")
    lib_rows = [[MD(c) for c in r] for r in lib_t["rows"]]
    cls_t = find_table(R.inp.text("data"), "Novelty class", "Definition")
    cls_rows = [[MD(c) for c in r] for r in cls_t["rows"]]
    rules_t = find_table(R.inp.text("competition"), "Topic", "Rule")
    rules_rows = [[MD(c) for c in r] for r in rules_t["rows"]]
    kids = [
        P("The competition asks for the structure of an unknown molecule. The input is a set of tandem mass spectra. The output is a ranked list of candidate structures. "
          "This part states the task, the metric, the hidden test, the data and the rules, and it defines the terms that the report uses."),
        H(3, "The task", "prob-task"),
        P("For each molecule, the system reads all of its spectra together. It writes one row with at most {max_guesses} SMILES, best guess first. "
          "The molecules are nature-like: confirmed or hypothesised natural products, their analogs, and synthetic molecules that nature can plausibly make. "
          "The system must handle structures that no reference library lists."),
        H(3, "The metric", "prob-metric"),
        P("The score is the mean reciprocal rank at {max_guesses} (MRR@25). There is exactly one correct structure for each molecule. A correct guess at the first, second and last rank gives {rr1}, {rr2} and {rr25}. "
          "A molecule with no correct guess gives zero."),
        P("The identity of a structure is a key. The metric and every local check must compute the key in the same way:"),
        UL(["Parse the SMILES.",
            "Remove the stereochemistry.",
            "Canonicalise the tautomer with the default tautomer enumerator of RDKit.",
            "Take the first {key_chars} characters of the InChIKey."]),
        P("The metric needs RDKit {rdkit_version}, because tautomer output changes between releases. "
          "The stored `inchikey14` column in the training file is a different key. Do not use it for scoring or for deduplication. Constitutional isomers stay different molecules."),
        H(3, "The submission", "prob-submission"),
        P("The file `submission.csv` has two columns: `molecule_id` and `smiles`. Every test molecule appears once. The guesses sit in one field, separated by semicolons. "
          "A guess that fails to parse still takes its rank. The notebook runs offline for at most {runtime_w} hours. RDKit is not in the Kaggle image, so the wheel must travel with the weights."),
        H(3, "The hidden test", "prob-test"),
        UL(["It holds about {test_spectra} spectra for {test_molecules} molecules. A molecule has {spectra_min} to {spectra_max} spectra, with a median of {spectra_median}.",
            "All spectra come from a Bruker timsTOF. The neutral masses run from {mass_lo} to {mass_hi:,} Da, with a median of {mass_med} Da.",
            "The list of test adducts has {adducts_w} entries, in both polarities. No ion mobility value is available.",
            "The organisers removed spectra whose precursor disagreed with the structure, and spectra with a low raw base peak. They removed peaks above the precursor plus a small margin.",
            "The visible `test.parquet` is a placeholder drawn from training. Hidden data replace it at the rerun. Use it for interface checks only. A filter keyed to its masses, formulas or identifiers is useless at scoring time."]),
        P("The hosts do not publish the share of each novelty class. The three classes decide which evidence can reach the truth."),
        Table(["Novelty class", "Definition and accessible evidence (data reference)"], cls_rows, caption="The three novelty classes of the hidden test. Source: data.md."),
        H(3, "The training data", "prob-data"),
        P("The training file holds {train_rows} spectra, one per row. It covers about {train_structs} structures, counted with the stored key. It comes from {n_libs} source libraries. "
          "The libraries differ in instrument, collision-energy convention and chemistry. The file is not a uniformly processed benchmark."),
        P("Only two libraries come from the same type of instrument as the test: `enveda-180` and `enveda-np-examples`. Enveda-180 holds {e180_spectra} spectra of {e180_structs} structures, "
          "mostly synthetic drug-like chemistry. The natural-product library holds {np_ex_structs} structures with {np_ex_spectra} spectra in this download."),
        Table(["Library", "Spectra", "Unique structures", "Characteristics"], lib_rows, caption="Training libraries as the organisers report them. Source: data.md. The natural-product spectrum count differs by {np_extra} in the download, which data.md records."),
        H(3, "Rules that constrain the work", "prob-rules"),
        UL(["The competition data has the licence CC BY-NC 4.0. Do not redistribute it. It stays in the ignored folder `data/raw/`. Never commit it or a copy that derives from it.",
            "Make competition code public only on the Kaggle forums or notebooks. Keep this repository private once it holds code, and ask the owner before anything becomes public.",
            "Open-source code in a submission needs an OSI licence that allows commercial use. Check the licence of every tool and model first.",
            "A team can submit {subs_w} times a day and can select {final_sel_w} final submissions. Submitting is the decision of the owner. Final submissions close on {deadline_final} at {deadline_time}.",
            "Validation structures must be disjoint from training structures by the metric key, across all libraries.",
            "The hosts forbid NIST-derived data and models. The ledger rules state this, and the sources part shows the effect."]),
        Table(["Topic", "Rule (competition reference)"], rules_rows, caption="The rules that affect decisions about the code. Source: competition.md, a short summary and not the rules themselves."),
        LIMIT("The repository copies of competition.md, data.md and discussion.md are older than the copies in the main checkout. The main copies hold more host rulings, dated 2026-10-08. "
              "This report uses the repository copies for the facts of this part, and it lists the main copies in the appendices when they differ."),
        H(3, "Glossary", "prob-glossary"),
        P("This report uses each term below in one sense. The terms suit a reader who knows tabular competitions and not mass spectrometry."),
        DL([(t, d) for t, d in GLOSSARY]),
    ]
    return Section("problem", "The problem and the rules", kids)
