# Feature ledger: charter

Started 2026-10-09. This file is the contract between the five feature-engineering agents. The feature rows themselves live in each family's `specs.py`; `python -m features.tools.build_ledger` merges them into `LEDGER.csv` and flags overlap. Boundary questions go in [CLAIMS.md](CLAIMS.md).

## Goal

400 to 500 engineered features for a candidate ranker: given one test molecule (1 to 16 timsTOF spectra) and one candidate structure, how well does the candidate explain the evidence. Every feature has a mechanism behind it. A feature that cannot say why it should separate the true structure from a decoy, or which property of the molecule it predicts, does not go in.

Only low-compute work happens here: the 400-molecule sample, one process, no GPU, no model training beyond counting tables. The owner runs the expensive ablations later.

## Three levels, six namespaces, five owners

| Agent | Family dir | Prefix | Level | Scope | Target |
| --- | --- | --- | --- | --- | ---: |
| 1 | `f1_qa` | `qa_` | molecule | Acquisition, precursor and adduct algebra, intensity and peak-count shape, collision-energy series, agreement between a molecule's spectra | 70-80 |
| 2 | `f2_qc` | `qc_` | molecule | Chemical reading of fragment m/z: neutral losses, diagnostic ions, peak-pair differences, isotope spacing, mass defect, sub-formula decomposition, element evidence | 100-110 |
| 3 | `f3_cs` | `cs_` | candidate | Formula and structure descriptors of a candidate, independent of any spectrum | 65-70 |
| 3 | `f3_cf` | `cf_` | pair | In-silico fragmentation: which peaks a candidate's bonds can produce | 30-35 |
| 4 | `f4_pm` | `pm_` | pair | Label-free consistency: mass, adduct, isotope pattern, formula-level peak explanation, observed evidence against candidate substructures, candidate-pool context | 95-105 |
| 5 | `f5_pl` | `pl_` | pair | Anything transferred from labelled training rows: library similarity, hit confidence, analog propagation, target-encoded evidence tables | 95-105 |

The ranges sum to 455-505. The orchestrator prunes cross-family duplicates afterwards, so the final ledger lands between 400 and 500.

**Ranker features and interface columns (added 2026-10-09).** The targets count ranker features: columns proposed as inputs to the ranker. The shared vocabularies grew to 46 losses, 34 ions and 65 substructures, which is 145 dictionary columns before anything else. Most of those matter only through F4's agreement and conflict scores. Such a column gets `status="interface"`: it is still computed, tested and returned by `compute`, and F4 still reads it, but it is not a ranker feature and does not count. A dictionary column is a ranker feature only if it stands on its own: it fires or is non-zero in at least about 2% of sample molecules or candidates, and its validation shows what it claims. In `compute.py`, `FEATURE_NAMES` lists every returned column and `RANKER_FEATURES` lists those whose status is neither `interface` nor `dropped`.

Molecule-level features are constant across a molecule's candidates. They matter as context for the ranker's splits, as inputs to auxiliary predictors, and as the evidence that pair features score against.

### Who owns what at the edges

| Question | Owner |
| --- | --- |
| Neutral mass estimate, agreement of that estimate across adducts, precursor mass defect and parity | F1 |
| Precursor survival, entropy, peak counts, intensity quantiles, share of intensity by m/z fraction of precursor | F1 |
| How shape statistics move with collision energy (breakdown behaviour) | F1 |
| Anything that reads a fragment m/z or an m/z difference as chemistry (dictionary hit, formula, isotope spacing, fragment mass defect or parity) | F2 |
| Detecting M+1 / M+2 isotope peaks beside the precursor or a fragment | F2 |
| How a specific loss or ion moves with collision energy | F2 |
| Adduct-specific chemistry in the spectrum (NH3 loss from an ammonium adduct, Na retention) | F2 |
| Counts of functional groups, rings, sugars, ionisable sites in a candidate; its theoretical isotope ratios | F3 `cs_` |
| Priors from training structures only (scaffold frequency and the like), flagged `prior=True`, at most 8 | F3 `cs_` |
| Peaks explained by breaking bonds of the candidate; cleavage counts and penalties | F3 `cf_` |
| Precursor ppm error of a candidate, per adduct and pooled | F4 |
| Measured isotope pattern against the candidate formula | F4 |
| Peaks and losses explained by sub-formulas of the candidate formula (no bonds; identical for isomers) | F4 |
| Observed loss or ion (an F2 detector) against presence of the matching group (an F3 count) | F4 |
| Observed adduct set against the candidate's ionisable sites | F4 |
| Size and composition of the candidate pool for a molecule | F4 |
| Similarity to reference spectra of the candidate, of its analogs, or of anything else labelled | F5 |
| Whether a library hit is trustworthy (margin, agreement, isomer competition) | F5 |
| Tables counted from training labels (peak or loss bin against substructure) and scores built on them | F5 |

F4 is first-principles and never reads training labels. F5 is everything that does. `cf_` breaks bonds; `pm_` never does.

### Interface columns

Families are built at the same time, so the columns one family reads from another are fixed here by name. The producer owns the definition; the consumer codes against the name and accepts the frame as an argument.

| Column | Producer | Meaning | Read by |
| --- | --- | --- | --- |
| `qc_nl_<id>` for every id in `vocab.NEUTRAL_LOSSES` | F2 | Strength in [0, 1] that the loss is observed from the precursor or a major fragment, pooled over the molecule's spectra. 0 means looked and absent. NaN means no spectrum could show it. | F4 |
| `qc_ion_<id>` for every id in `vocab.DIAGNOSTIC_IONS` | F2 | Strength in [0, 1] that the diagnostic ion is present, pooled. Same 0 and NaN semantics. | F4 |
| `qc_iso_m1_ratio`, `qc_iso_m2_ratio` | F2 | Measured (M+1)/M and (M+2)/M intensity ratios at the precursor, pooled. NaN when the monoisotopic precursor peak or the window is not usable. | F4 |
| `cs_n_<id>` for every id in `vocab.SUBSTRUCTURES` | F3 | Count of the substructure in the candidate. | F4 |
| `features/f1_qa/calibration.json` | F1 | Per adduct: median and MAD of (observed - theoretical) precursor ppm on the sample, with n. | F4 |

F4's `compute` takes `qc` (F2's molecule frame) and `cs` (F3's candidate frame) as arguments and is tested with synthetic frames, so it does not wait for F2 or F3. `chem.isotope_ratios` gives the theoretical isotope ratios for both F3 and F4. F5's tables use RDKit's own keys (MACCS, Morgan), not F3's vocabulary, for the same reason.

### Not ledger features

- Within-query views (z-score, percentile, gap to best). `features/common/relative.py` makes them for any pair column. Public rankers reach "153 features" as 51 columns times three views; this ledger counts the 51.
- Outputs of trained models (fingerprint networks, simulators). They are reserved names, not engineering.
- Features of `instrument_type` or `collision_energy_orig_units`. Both are constant in the hidden test.
- External-database popularity (PubChem or PubMed counts). Out of scope for this pass, which is about the Kaggle files.

## Shared code, read-only for agents

| Module | Use |
| --- | --- |
| `features/common/chem.py` | Element masses, `parse_formula`, `formula_mass`, `parse_adduct`, `neutral_mass`, `ion_mz`, `ppm`, `MassTol`. No family redefines a mass, an adduct or a tolerance. |
| `features/common/spectrum.py` | `clean_peaks(mz, intensity, precursor_mz, preset)` with presets `raw`, `f001`, `f01`, `f05`; `ce_values`; `iter_molecules`. Every feature reads peaks through a preset and names it in its spec. |
| `features/common/vocab.py` | IDs shared across families. F2 owns losses and ions, F3 owns substructures, F4 owns the map between them. Append only. |
| `features/common/spec.py` | `FeatureSpec`. |
| `features/common/sample.py`, `paths.py` | Sample loaders, `metric_key`. |
| `features/common/relative.py` | Within-query views. |
| `features/tools/diagnose.py` | `basic_stats`, `source_shift`, `pair_report`, `redundancy`. Use these so numbers are comparable across families. |

If shared code is wrong or missing something, write it in CLAIMS.md and work around it inside your own family directory. Do not edit `features/common` or `features/tools`, with one exception: owners append to their own dictionary in `vocab.py`.

## What each family delivers

Inside `features/<family>/`:

- `specs.py`: `SPECS = [FeatureSpec(...), ...]`. Pure data, importable without RDKit. Written first, as `planned`, before any implementation, so other agents can see the claim.
- `compute.py`: `FEATURE_NAMES` (live names, in column order) and `compute(...)` returning a float32 `DataFrame` with exactly those columns.
  - molecule level: `compute(spectra, tol=DEFAULT_TOL)`, indexed by `molecule_id`, one row per id in `spectra`.
  - candidate level: `compute(cands)`, where `cands` has `cand_key` and `smiles`; indexed by `cand_key`.
  - pair level: `compute(spectra, pairs, tol=DEFAULT_TOL, ...)`, where `pairs` has `molecule_id`, `cand_key`, `smiles`; indexed by `(molecule_id, cand_key)`. F5 also takes `library` (training-schema rows) and an exclusion policy.
- `tests/`: pytest files. Synthetic spectra and molecules with known answers, plus invariants: peak order does not matter, no exception on an empty spectrum, a null collision energy, an unknown adduct or an unparseable SMILES.
- `REPORT.md`: what was built, the diagnostics table, what was tried and dropped and why, sources read, open questions.

`spectra` is always the test schema (the 12 columns of `test.parquet`). A molecule-level or pair-level `compute` must run unchanged on `sample.load_test_placeholder()`.

## Rules

1. **Test columns only on the query side.** `ingest_lib`, `precursor_error_ppm`, `adduct_orig`, `num_peaks`, `molecular_formula`, `inchikey*` and `normalized_smiles` do not exist at test time. `base_peak_intensity` exists in test and in the two Enveda sources but is null in most other training libraries.
2. **The placeholder test is for interface checks.** Nothing is tuned, filtered or keyed on it.
3. **Leakage.** A feature that reads labelled training rows declares `needs_library=True, leakage="oof"` and its `compute` takes the rows to exclude. Exclusion is by structure key, across every library. Two regimes must both work: class-1 style (only the query's own spectra are absent) and class-2 style (every spectrum of the true structure is absent).
4. **Identity is the metric key.** `paths.metric_key` on RDKit 2026.03.3. The stored `inchikey14` is a different key: in the sample 179 of 10,779 candidate rows disagree.
5. **Tolerances come from `MassTol`.** Enveda-180 positive-mode precursors sit about +2 ppm from theory in the sample, with a median absolute deviation near 0.6 ppm. F1 measures precursor error and F2 fragment error on the sample; both write the result in their report so the defaults can be set once.
6. **Missing is NaN** unless the spec says otherwise. No sentinel numbers, no infinities.
7. **Cost.** State the measured time per molecule or per pair in the report. `low` is under 5 ms per pair, `med` under 50 ms, `high` above. `high` features are meant for a shortlist.
8. **Licences.** Code a feature depends on needs an OSI licence that allows commercial use. NIST-derived data or models are forbidden by the hosts. Record the licence of anything borrowed.
9. **Honest numbers.** A number in a report was run. Say on what, with which seed. Sample diagnostics are not MRR@25.
10. **No padding.** A near-copy of an existing feature (absolute Spearman of 0.97 or more on the sample) is dropped or justified in one line. Ten parameter variants of one idea count as one idea unless each is argued.
11. **Competition data stays local.** `data/` is git-ignored. Do not commit, upload or paste rows of it anywhere.

## State on 2026-10-11

Updated after the loose-ends pass of 2026-10-09 to 2026-10-11 ([LOOSE_ENDS.md](LOOSE_ENDS.md)): sources were opened and corrected, rare chemistries were validated on real carriers, the evidence map got measured weights, and four interface ions were added. The ranker count did not change.

All five agents finished. The orchestrator then ran every family together through `features.tools.build_features` on the full sample (400 pseudo-molecules, 10,693 pairs, seed 20261009) in two leakage regimes, and audited the result with `features.tools.audit`. Numbers are sample diagnostics, not MRR@25.

| Family | Ranker features | Interface-only | Dropped, with reason | Tests | Cost on the sample | Report |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `f1_qa` | 71 | 2 | 26 | 62 | 2 to 6 ms per molecule | [REPORT](f1_qa/REPORT.md) |
| `f2_qc` | 68 | 46 | 11 | 38 | 15 to 40 ms per molecule | [REPORT](f2_qc/REPORT.md) |
| `f3_cs` | 69 | 39 | 3 | 78 | 4 to 5 ms per candidate; 34 ms with the priors | [REPORT](f3_cs/REPORT.md) |
| `f3_cf` | 35 | 0 | 4 | 20 | 3.5 ms per pair | [REPORT](f3_cf/REPORT.md) |
| `f4_pm` | 81 | 0 | 50 | 74 | 2.4 to 3.9 ms per pair | [REPORT](f4_pm/REPORT.md) |
| `f5_pl` | 102 | 0 | 20 | 43 | 7 to 10 ms per pair | [REPORT](f5_pl/REPORT.md) |
| Total | 426 | 87 | 114 | 315 | about 530 s for the whole sample, one process | |

By level: 139 molecule, 69 candidate, 218 pair. 106 read labelled training rows and are built leave-structure-out; 7 are flagged as priors. `LEDGER.csv` has every row; `AUDIT.csv` has coverage and within-molecule AUCs per ranker feature in both regimes.

What the audit found:

- No ranker feature is constant or all-missing on the sample, and none produces an infinity. Eleven have a value for under 20% of rows; they are adduct-conditional features that exist only for molecules observed a particular way.
- Four cross-family pairs reach an absolute Spearman of 0.97 on the pair grid. `cs_f_rel_mass_defect` repeated F1's `qa_prec_rmd_ppm` and was dropped. The other three are F4 adduct features that equal an F3 site descriptor on the molecules where they are defined; they are kept because the condition is the feature, and each says so in its notes.
- Five same-family pairs reach 0.97 (the fifth, `pm_ev_agree_total` with `pm_ev_agree_share`, since the evidence map was revised); each is justified in the notes.
- Of the 218 pair features, 78 separate the truth from same-formula decoys by 0.10 AUC or more with every spectrum of the true structure hidden, and 109 do with only the query's own source hidden (76 and 107 before the evidence map was revised on 2026-10-10). Another 47 exist only when the candidate has reference spectra.
- 72 pair features sit within 0.02 of 0.5 against same-formula decoys in both regimes. That is by construction for about 40 of them: F4's mass, isotope and formula-level explanation features are identical for isomers and rank formulas (up to 0.95 AUC against other-formula decoys). About 8 are molecule-level context. The remaining 20 or so are per-chemistry agreement columns that fire on too few sample molecules to measure. `AUDIT.csv` shows which is which.
- Re-running the families end to end reproduced the agents' reported numbers, including the artefact in item 1 below.

To reproduce:

```bash
python -m pytest features -q
python -m features.tools.build_ledger --check
python -m features.tools.build_features --regime class2
python -m features.tools.build_features --regime class1_strict
python -m features.tools.audit
```

## Before the expensive runs

Everything in the ledger was verified on 400 pseudo-molecules with decoys drawn from training structures. These are the things the family reports say will bite when the features meet a real training pool or the hidden test. Each links to the report that measured it.

1. **Candidate pools need structures without reference spectra.** In the sample every decoy is a training structure, so every decoy has library spectra. With the truth's spectra hidden, "no reference" then identifies the truth: `pl_ref_n_spectra`, `pl_ref_n_sources`, `pl_ref_n_adducts`, `pl_ref_n_matchable` and `pl_own_frac_q_compared` score an AUC near 0. Train on pools that mix in PubChem or COCONUT candidates in realistic proportion, or drop those columns. ([f5_pl](f5_pl/REPORT.md))
2. **Set `exclude` for every training row.** Class-1 style rows hide the truth's rows from the query's own source library; class-2 style rows hide every row of the true structure by metric key. Plain "nothing excluded" is optimistic on this sample: 95 of the 200 Enveda-180 queries keep same-batch dimer spectra in the library. `features.tools.build_features.sample_exclude` shows both maps. ([f5_pl](f5_pl/REPORT.md))
3. **The electron-mass offset is decided from the test file.** Positive-mode m/z in the training sources sit about +0.55 mDa high, precursors and fragments alike, and Kaggle staff say the rerun test was corrected (thread 746954). The published Enveda-180 processing code builds its positive calibrant masses with the neutral sodium mass and applies one calibrator to precursors and fragments, which is where the offset comes from. `build_features.build_all` measures the gap between positive and negative adducts of the same molecule and passes it to F4 and, since 2026-10-10, to F3-cf's two error features. It needs 20 molecules seen in both polarities; with fewer it keeps the training value and says so. ([f1_qa](f1_qa/REPORT.md), [f4_pm](f4_pm/REPORT.md))
4. **Rebuild the count tables on the full training file.** The `pl_te_` tables were counted from 12,530 structures and are thin; their sample AUCs are not comparable with the similarity features. The F5 library for all of `train.parquet` needs a metric key for about 276k structures (about 20 minutes on four processes, estimated) and should be built once and saved. F3's four `cs_prior_` tables likewise. ([f5_pl](f5_pl/REPORT.md), [f3_cs](f3_cs/REPORT.md))
5. **Trust the natural-product numbers.** On Enveda-180 queries the fragmentation and analog features score 0.93 to 0.98 against same-formula decoys; on natural-product queries 0.69 to 0.80. The hidden test is natural-product-like. ([f3_cf](f3_cf/REPORT.md), [f5_pl](f5_pl/REPORT.md))
6. **Matching settings were tuned on the sample.** The fragmenter's hydrogen-shift range and bond caps, F5's 0.01 Da peak tolerance and F4's error model were chosen on the same 400 molecules their tables report. Treat those tables as tuning records. ([f3_cf](f3_cf/REPORT.md))
7. **Tolerance.** Features were verified at `MassTol` defaults (10 ppm, 3 mDa floor). F2 had recommended 8 ppm for fragments. It was tested on 2026-10-10 (`build_features --fragment-ppm 8 --tag ppm8`, then `audit --compare ppm8`): F2's detectors only lose fires with no gain in precision, the fragmentation family is flat, and F4 gains at most 0.011 on its weak window-based shares. The default stays at 10 ppm. ([f2_qc](f2_qc/REPORT.md))
8. **Merged spectra.** A spectrum listing several collision energies is the sum of the molecule's single-energy spectra when those exist. Every family skips such a spectrum in means and votes and keeps it in maxima. 62 of the 200 natural-product sample molecules have merged spectra only, so energy-series features are missing for them. ([f1_qa](f1_qa/REPORT.md))
9. **Rare chemistry is validated on other instruments only.** The sample has no sulfate ester, N-acetylhexosamine or malonyl ester. On 2026-10-10 their detectors were validated on real carriers drawn from all of training (6,721 pseudo-molecules, mostly Orbitrap and other QTOF): every named detector fires more for carriers than for controls. Training has no timsTOF carrier of these groups, so timsTOF behaviour is still untested. `qc_ion_hso4` on sulfur-free structures turned out to be bisulfate background in non-timsTOF reference records, and it never fired on 693 sulfur-free timsTOF controls. ([f2_qc](f2_qc/REPORT.md), [f4_pm](f4_pm/REPORT.md))
10. **Tautomer form.** Descriptors are computed on the SMILES as stored. 77 of 107 `cs_` columns never differ from the metric's canonical tautomer; `cs_sc_np_like` and `cs_sc_sa` differ for 6.7% of molecules. F5's fingerprints have the same exposure. Canonicalise the pool once offline if that matters. ([f3_cs](f3_cs/REPORT.md))
11. **Ablate the seven priors as one group**: the four `cs_prior_` columns, `pm_pool_formula_share`, `pl_ref_n_spectra`, `pl_ref_n_sources`.
12. **Weights in F4's evidence map are measured constants.** Since 2026-10-10 they are log-likelihood ratios measured on the carrier set, and the map's membership was revised. They are derived from labels of training structures and are not refitted per fold; the ranker can still learn its own weighting from the per-chemistry columns. ([f4_pm](f4_pm/REPORT.md))

13. **F3's prior tables need the truth hidden in class-2 rows.** Found on 2026-10-11 while the experiment harness was built: with the tables used as they are, decoys count the true structure among their neighbours and the truth does not count itself, which marks the truth. `experiments/priors.py` hides the truth's row. Anyone calling `PriorTables.features` outside the harness must do the same.
14. **Few clean natural products are left for validation.** Training has 250 timsTOF natural-product structures and 200 of them are in the development sample. Only 45 usable ones are outside it. [../experiments/README.md](../experiments/README.md) says how the harness treats the sample's molecules.

The experiment harness in `experiments/` implements these items; its README maps each one to a module.

Entry point: `features.tools.build_features.build_all(spectra, pairs, library, exclude, priors)` returns every family's frame and `ranker_matrix` joins the ranker features onto the pair grid. Within-query views come from `features.common.relative.relativize`.

## Method notes

From the public pipeline (Research/README.md in the main checkout; ranker code read 2026-10-09): the engineered columns in use are library entropy similarity and its mean and count, modified-cosine ("shifted") library matches, analog propagation (Tanimoto to spectral neighbours weighted by similarity cubed), ppm error with a hand-set -1.5 ppm offset, a MetFrag-like fragment score per adduct, and cross terms with a fingerprint model's rank. Collision energy and instrument are ignored, spectra of one molecule are never reasoned about jointly, and one 0.9 threshold decides whether a library hit is real. Those gaps are where engineered features can add something the public models do not have.

From Luca's (yijiey) write-ups, 1st in the Pokémon TCG simulation and 13th in Orbit Wars:

- Features are organised by entity level (global, object, pair) and documented in a table with columns feature, dims, source (raw or derived), normalisation, and meaning with an example. `FeatureSpec` follows that layout.
- Derived features state facts and bounds established from what was observed, not guesses from what is usually true. He chose not to feed in priors over familiar decks because they underestimate the unfamiliar. Here: prefer "this spectrum rules a hexoside in or out" over "structures like this are common". The hidden test deliberately contains structures no database lists.
- Hand-drafted features are worth their compute when the model would struggle to derive them from raw input. A projection of a complicated state into a bounded summary (his passive rollout) is the pattern to copy: summarise an energy series, a set of adducts or a fragmentation tree into a few numbers.
- One layout for all settings. He kept one-hot seats so two-player and four-player games share a layout. Here: a feature means the same thing in both polarities and for every adduct, or it is split explicitly.
- Select with a cheap proxy before the expensive run, and write down what was tried and dropped.
- Build the evaluation before the model, and never evaluate on what was trained on.
