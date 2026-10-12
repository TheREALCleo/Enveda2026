# Enveda CASMI 2026

Kaggle code competition: predict one ranked list of up to 25 molecular structures (SMILES) per molecule from LC-MS/MS spectra. Final submission deadline is December 14, 2026, 23:59 UTC.

This repository holds reference documents, a data manifest, the engineered-feature code under `features/` (start with [features/LEDGER.md](features/LEDGER.md)), and the experiment harness under `experiments/` that tests those features on held-out molecules (start with [experiments/README.md](experiments/README.md); `python -m experiments --help` lists the stages). There is no submission pipeline yet, and no model has been trained at full scale. Run the tests with `python -m pytest features experiments -q` and the ledger check with `python -m features.tools.build_ledger --check`, from the repository root, in a Python environment that has RDKit 2026.03.3.

## Where to look

- [competition.md](competition.md): metric, submission contract, rules summary, deadlines, source status.
- [data.md](data.md): schemas, local data, licences, preprocessing caveats, Kaggle notebook paths.
- [discussion.md](discussion.md): participant observations. These are leads to test, not rules or reproduced results.
- [data-manifest.json](data-manifest.json): hashes, sizes, and schemas of the downloaded files as of 2026-09-29.

Read the section a task needs rather than every document.

## Competition invariants

- Predict per `molecule_id`: pool all of its spectra and emit one row with at most 25 ranked SMILES. Read the IDs from the `test.parquet` present at run time.
- Score and deduplicate with the official key: parse the SMILES, remove stereochemistry, apply RDKit's default `TautomerEnumerator` canonicalization, then take the first 14 characters of the InChIKey. Use RDKit 2026.03.3, because tautomer output changes between releases. The stored `inchikey14` column in training is a different key. The reference implementation is summarized in [competition.md](competition.md#official-metric-implementation).
- The visible `test.parquet` is a placeholder drawn from training and is replaced by hidden data at rerun. Use it for interface checks only. Anything filtered or keyed to its masses, formulas, or IDs is useless at scoring time.
- Keep validation structures disjoint from training structures by the metric key, including across source libraries.
- Inference runs offline on Kaggle within nine hours. RDKit is not in the Kaggle image, so bundle its wheel along with weights and any external data.

## Rules that constrain how we work

- Competition data is CC BY-NC 4.0 and must not be redistributed. It stays in ignored `data/raw/`; never commit it or derived copies of it.
- Competition code may be shared publicly only on Kaggle's forums or notebooks, and never privately outside the team. Keep this repository private once it contains code, and ask the owner before making anything public.
- Open-source code used in a submission must carry an OSI-approved licence that permits commercial use. Check the licence of any tool or model before depending on it.
- Five submissions per day, two final selections. Submitting is the owner's decision; do not submit or spend a submission slot without being asked.

## Working here

- Add directories when there are real files to put in them. No empty scaffolding or `.gitkeep` files.
- Never save, print, or commit credentials. Use a process-scoped environment variable or a hidden prompt, and avoid login helpers that persist tokens.
- Keep official facts, observed file properties, and experimental claims distinct in the reference documents. Date and cite changes, and record unresolved discrepancies rather than guessing.
- Report a measurement only if it was actually run. For each experiment record the data version, split, seed, dependencies, runtime, and molecule-level MRR@25.
- The public leaderboard covers only part of the roughly 400 test molecules, so small leaderboard differences are noise. Prefer held-out molecules for decisions.
- `CLAUDE.md` imports this file with `@AGENTS.md`. Edit this file for guidance shared by all agents; put Claude-only notes below the import in `CLAUDE.md`.
