# F5 report: evidence transferred from labelled training rows (`pl_`)

Written 2026-10-09 by the F5 agent; filed by the orchestrator from the agent's hand-back text, unedited apart from heading levels. 122 features were specified, 102 are live (`verified_local`), and 20 are dropped with the reason in `specs.py`.

Everything measured here was run on the local sample: 400 pseudo-molecules, 1,876 query spectra, 10,693 candidate pairs, and a library slice of 107,528 training rows over 12,530 structures (`features/tools/build_sample.py`, seed 20261009). The environment was Python 3.11, numpy, scipy, pandas, pyarrow and RDKit 2026.03.3, on one process. The numbers are sanity diagnostics, not MRR@25. Nothing was trained.

## Files

| File | Role |
| --- | --- |
| `specs.py` | 122 ledger rows. The docstring holds the shared vocabulary. |
| `similarity.py` | Peak preparation and kernels: entropy (weighted and unweighted), square-root cosine, m/z-weighted cosine, modified cosine with greedy assignment. One query is scored against many references per call. |
| `library.py` | `Library`: reference rows as flat arrays sorted by structure (metric key), per-polarity binned sparse matrices, `visible(exclude)`. `build_library` reads a parquet path, a pyarrow table or a DataFrame. |
| `structs.py` | RDKit descriptors: Morgan radius-2 2048 bits, Morgan radius-1 1024 bits, MACCS, element counts, generic Murcko scaffold hash, modification table. |
| `compute.py` | `compute(spectra, pairs, library, exclude=None, tol=DEFAULT_TOL)`, `FEATURE_NAMES`, `RANKER_FEATURES`. `all_features=True` also returns the dropped columns. |
| `build_cache.py` | Builds and caches the sample `Library` under `data/fe_sample/cache_f5/`. |
| `diagnose_f5.py` | The three-regime run. Writes `diag_<regime>.csv`, `redundancy_<regime>.csv`, `hits_<regime>.json` and `diag_live.csv`. |
| `tests/` | 43 tests: kernels, library, known answers for every live feature, degenerate inputs, leakage. |

## Leakage

`exclude` maps a `molecule_id` to invisible library rows. An entry is either a bare metric key or a `(metric key, ingest_lib)` tuple. A bare key hides every row of that structure, across source libraries and tautomer or stereo aliases, because the library is keyed by `paths.metric_key`. A tuple hides only that source. Exclusion is a boolean row mask per molecule; the library is never rebuilt.

Two rules hold in every regime:

- Only `pl_ref_`, `pl_own_` and `pl_hit_` read the candidate's own reference spectra. `pl_ana_` removes the candidate's structure from the neighbours. `pl_te_` subtracts it from every count, from the prior and from the population size.
- Priors are computed without hidden structures.

What the tests show:

- Class-2 exclusion equals, for all 122 columns and every candidate, a library that never contained the truth. Without the exclusion more than 40 columns differ.
- Under class-2 every `pl_own_` column of the truth is NaN. The one exception is `pl_own_frac_q_compared`, a share that is 0 by definition. Margins are NaN and counts are 0.
- `pl_hit_best_other` stays defined for the truth, as the best wrong hit.
- A structure stored under two tautomer SMILES and three libraries is hidden by either alias's key.
- A `(key, ingest_lib)` exclusion equals a library that never held those rows.
- Exclusion is per molecule.
- Deleting a candidate's own spectra changes none of its `pl_ana_` or `pl_te_` values.

## Three regimes

| Regime | Hidden | Use |
| --- | --- | --- |
| class-1 | Nothing beyond the query rows already removed | As specified; optimistic on this sample |
| class-1 strict | The truth's rows from the query's own source library | Headline class-1 number |
| class-2 | Every row of the true structure | Class-2 and class-3 behaviour |

Plain class-1 is optimistic because the sample builder removed only the query rows. 95 of the 200 enveda-180 truths keep 412 same-batch dimer rows, and only one has a reference from another library. Under class-1 strict, 199 truths have a comparable reference: 198 np-examples and one enveda-180.

## Design choices that were measured

- **Peak-to-peak tolerance of 0.01 Da.** Measured on same-adduct pairs of a query and a true-structure reference, using peaks at 5% or more. Against Orbitrap references (62,379 pairs), the nearest reference peak within 0.1 Da lay within 2 / 5 / 10 / 20 mDa in 84.7 / 91.6 / 93.5 / 95.4% of cases. Against other QTOF references (37,782 pairs) the figures were 62.0 / 83.6 / 90.3 / 94.2%. A control with the query shifted by 7.3137 Da found 94 chance matches within 10 mDa. `MassTol.fragment_window` (3 mDa at m/z 200) would miss a quarter of true QTOF matches. timsTOF queries sit 0.55 mDa above Orbitrap references in the median, in line with F1's positive-mode offset.
- **Unit-resolution rows are not matched.** Only 14.9% of their nearest peaks were within 10 mDa. They count in `pl_ref_n_spectra` only. This affects 2,913 sample rows.
- **F5 peaks.** `clean_peaks(f001)`; drop peaks at or above precursor - 1.6 Da; merge within 0.02 Da; renormalise to the largest fragment; 1% floor; top 100. After the merge a peak has at most one partner within 0.01 Da, which allows one vectorised call per query.
- **Pair-specific ceiling.** Both spectra of a pair are cut at min(precursor) - 1.6 Da, so cross-adduct comparisons do not count the lighter ion's precursor region as unmatched.
- **0.01 Da bins for open search and count tables.** A query peak goes to its own bin and the nearer neighbouring bin. The binned score only shortlists; neighbours are rescored exactly.
- **Merged spectra are not counted twice.** F1's "redundant merged" definition is used. Means, shares, minima, votes, the merged query and the evidence units read independent spectra only; maxima read everything. On the library side (same structure, source and adduct), 11,148 of 107,528 rows are redundant. They are matched but left out of `pl_ref_n_matchable`, the replicate summaries and the consensus references.
- **Modified cosine.** Direct and precursor-shifted partners compete, accepted greedily by descending product, each peak once. A direct-first version failed a known answer: for methyl versus ethyl ester, 121.03 + CH2 lands on the reference's own 135.04 peak.

## The sample, described

Library slice by instrument: 54,758 timsTOF rows, 35,714 Orbitrap or FT, 12,020 other QTOF, 2,913 unit resolution, 2,123 unknown. Other row counts: 17,247 multimers; 2,428 with a precursor more than 20 ppm from their own structure and adduct; 14,709 without collision energy. The median is 12 F5 peaks per row, and 968 rows have none.

Of the candidate pairs, 99.0% have a library row and 93.2% have a matchable one. 70% of decoy rows are structures found only in enveda-180. Every decoy has reference spectra, because candidates were drawn from training structures.

"Hit" below is the highest weighted entropy similarity between any query spectrum and any library row within 10 ppm neutral mass, on F5 peaks. This is F5's similarity, not the public notebooks' code.

| Queries | Regime | Truth has a matchable reference | Top hit is the truth | Pass 0.9 | of which wrong | Pass 0.7 | of which wrong |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 200 np-examples | class-1 strict | 198 | 173 | 100 | 8 | 187 | 22 |
| 200 enveda-180 | class-1 strict | 1 | 1 | 17 | 17 | 46 | 45 |
| 400 all | class-1 strict | 199 | 174 | 117 | 25 | 233 | 67 |
| 400 all | class-1 | 274 | 211 | 133 | 24 | 255 | 63 |
| 200 np-examples | class-2 | 0 | 0 | 17 | 17 | 76 | 76 |
| 200 enveda-180 | class-2 | 0 | 0 | 17 | 17 | 45 | 45 |

For natural products with a cross-instrument reference, the top hit is right 87% of the time (173 of 198). Of the 100 molecules a 0.9 gate accepts, 8 are wrong. When the truth has no reference at all, 34 of 400 molecules (8.5%) still pass 0.9 with a wrong structure, and 121 pass 0.7.

## Diagnostics

The full table of 102 features across three regimes (coverage, n molecules, auc_all, auc_isomer, top1) is `data/fe_sample/cache_f5/diag_live.csv`. Regenerate it with `python -m features.f5_pl.diagnose_f5`. An AUC under 0.5 means lower is better. A NaN truth removes the molecule from that feature's AUC.

Ten most convincing (auc_all / auc_isomer; "-" means the truth has no value):

| Feature | class-1 | class-1 strict | class-2 | Cost |
| --- | --- | --- | --- | --- |
| `pl_own_entw_mean` | 0.894 / 0.869 | 0.980 / 0.964 | - | low |
| `pl_hit_margin_mean` | 0.894 / 0.869 | 0.980 / 0.964 | - | low |
| `pl_own_m3_entw_max` | 0.862 / 0.841 | 0.977 / 0.961 | - | low |
| `pl_hit_margin_xinst` | 0.971 / 0.959 | 0.971 / 0.959 | - | low |
| `pl_hit_open_tail` (lower is better) | 0.159 / 0.189 | 0.028 / 0.053 | - | med |
| `pl_own_cons_entw` | 0.963 / 0.931 | 0.963 / 0.931 | - | low |
| `pl_ana_prop_max` | 0.791 / 0.752 | 0.795 / 0.757 | 0.866 / 0.854 | med |
| `pl_ana_tani_max10` | 0.832 / 0.802 | 0.832 / 0.802 | 0.848 / 0.833 | med |
| `pl_ana_noniso_prop_max` | 0.823 / 0.813 | 0.824 / 0.813 | 0.835 / 0.813 | med |
| `pl_te_morgan_frag_llr` | 0.764 / 0.702 | 0.765 / 0.703 | 0.803 / 0.766 | med |

Five least convincing, kept:

| Feature | class-1 | class-1 strict | class-2 |
| --- | --- | --- | --- |
| `pl_ref_median_nfrag` | 0.425 / 0.404 | 0.540 / 0.504 | - |
| `pl_own_low_info` | 0.469 / 0.455 | 0.583 / 0.574 | - |
| `pl_own_ce_gap_best` | 0.566 / 0.581 | 0.458 / 0.461 | - |
| `pl_te_loss_best_key` | 0.545 / 0.459 | 0.523 / 0.434 | 0.653 / 0.629 |
| `pl_ana_dform_onesided_w` | 0.464 / 0.303 | 0.478 / 0.324 | 0.602 / 0.533 |

The last is formula-level and its sign flips between regimes.

Group summary (auc_all / auc_isomer):

- **own, class-1 strict (189 molecules).** Similarity columns reach 0.90 to 0.98 / 0.85 to 0.96. Best is `pl_own_entw_mean` at 0.980 / 0.964. `pl_own_sameadd_entw_max` is 0.976 / 0.957, `pl_own_2nd_ref` 0.956 / 0.935, and `pl_own_pol_min` 0.953 / 0.944 at 19% coverage.
- **hit, class-1 strict.** `pl_hit_margin_mean` 0.980 / 0.964, `pl_hit_margin` 0.978 / 0.960, `pl_hit_margin_xinst` 0.971 / 0.959, `pl_hit_cons_margin` 0.963 / 0.931, `pl_hit_open_tail` 0.028 / 0.053 (lower is better), `pl_hit_vote_share` 0.690 / 0.670, `pl_hit_best_other` 0.302 / 0.321. The context columns are 0.5 by construction.
- **ana.** Class-1 strict gives 0.72 to 0.83 / 0.67 to 0.81. Class-2 gives 0.78 to 0.87 / 0.77 to 0.85, with `pl_ana_prop_max` at 0.866 / 0.854.
- **te.** The MACCS fragment table gives 0.674 / 0.579 under class-1 strict and 0.727 / 0.672 under class-2. The Morgan fragment table gives 0.765 / 0.703 and 0.803 / 0.766. `pl_te_bin_tanimoto_max` gives 0.680 / 0.633 and 0.699 / 0.672.

### What class-2 numbers mean on this sample

- `pl_own_` and the margins have no class-2 AUC, as intended.
- `pl_ref_n_spectra`, `pl_ref_n_sources`, `pl_ref_n_adducts`, `pl_ref_n_matchable` and `pl_own_frac_q_compared` show an AUC near 0. Every decoy has library rows and the hidden truth has none, so "no reference" identifies the truth. `pl_hit_vote_share` and `pl_hit_best_other` carry a weaker form of the same thing.
- This is an artefact of a pool made only of training structures. In the hidden test a class-2 truth has no reference, but neither do most PubChem and COCONUT candidates. A ranker trained on pools like this sample's would learn "no reference means truth". Training pools need candidates without spectra in realistic proportion, and class-1 strict and class-2 rows need to be mixed.
- `pl_ana_` and `pl_te_` are the meaningful class-2 columns, because they are leave-candidate-out.
- Analog features score higher under class-2 than under class-1 strict. In class-1 the truth's references are neighbours for every decoy and lift decoys that resemble the truth, while the truth cannot use itself.
- `pl_ana_dform_*` are formula-level and identical for isomers except through the leave-out. Their isomer AUC is not isomer discrimination, and the sign differs between regimes: 0.691 under class-1 strict against 0.460 under class-2 for `pl_ana_dform_atoms_w`.

### By query source

| Feature | c1s np all | c1s np iso | c1s e180 all | c1s e180 iso | c2 np all | c2 np iso | c2 e180 all | c2 e180 iso |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pl_ana_prop_max` | 0.687 | 0.615 | 0.897 | 0.884 | 0.833 | 0.821 | 0.897 | 0.884 |
| `pl_ana_prop_wmean` | 0.757 | 0.699 | 0.863 | 0.840 | 0.828 | 0.815 | 0.863 | 0.840 |
| `pl_ana_tani_max10` | 0.779 | 0.733 | 0.883 | 0.865 | 0.812 | 0.798 | 0.883 | 0.865 |
| `pl_ana_noniso_prop_max` | 0.772 | 0.770 | 0.874 | 0.852 | 0.795 | 0.770 | 0.874 | 0.852 |
| `pl_ana_knn_maccs_ll` | 0.704 | 0.586 | 0.837 | 0.810 | 0.801 | 0.752 | 0.837 | 0.812 |
| `pl_te_morgan_frag_llr` | 0.715 | 0.608 | 0.812 | 0.789 | 0.793 | 0.741 | 0.812 | 0.789 |
| `pl_te_morgan_loss_llr` | 0.683 | 0.565 | 0.737 | 0.711 | 0.770 | 0.711 | 0.737 | 0.711 |
| `pl_te_frag_llr` | 0.660 | 0.494 | 0.687 | 0.656 | 0.769 | 0.690 | 0.687 | 0.656 |
| `pl_te_frag_cos` | 0.693 | 0.541 | 0.669 | 0.640 | 0.779 | 0.692 | 0.669 | 0.640 |
| `pl_te_bin_tanimoto_max` | 0.649 | 0.570 | 0.710 | 0.692 | 0.688 | 0.651 | 0.710 | 0.692 |

The enveda-180 analog numbers are high because that library is combinatorial chemistry, with close analogs in the same library. Hidden-test molecules are natural products, so the np-example class-2 columns are the closer guide. The caveat is that np-examples are common, well-studied natural products.

### Count tables are thin

The `pl_te_` tables are counted from 12,530 structures. A bin shown by a few structures gives a posterior that the pseudo-count of 5 pulls most of the way back to the prior. The 1024-bit Morgan vocabulary is thinner still. These columns must be rebuilt on the full training file before any ablation, and their sample AUCs should not be compared with the similarity features. Nothing has to be precomputed: the tables are the binned library matrix plus the key matrix, counted at query time behind the exclusion mask.

## Cost

Measured on the sample with one process, two BLAS threads and about 27 candidates per molecule. Three runs on a machine shared with four other agents gave 7.2 to 10.1 ms per pair in total, or 190 to 270 ms per molecule.

Breakdown from one 100-molecule run, in ms per pair:

| Step | ms per pair |
| --- | ---: |
| RDKit descriptors | 2.55 |
| Own and hit tables | 0.9 + 0.2 |
| Open search | 0.86 |
| Analog features | 0.45 |
| Count tables | 3.26 |
| Query preparation and inventory | 0.1 |

By charter class, `pl_ref_`, `pl_own_` and `pl_hit_` are `low`, except `pl_hit_open_tail`, which is `med`. `pl_ana_` and `pl_te_` are `med`.

Extrapolated, not measured: the open search and the tables scale with library rows. On the full training file (23.6 times the rows) the estimate is roughly 0.5 s per molecule for the open search, about 1 GB of library arrays and about 2 GB of sparse matrices. Building the full library needs a metric key for about 276k structures, about 20 minutes with four processes. It should be built once and saved with `Library.save`.

## Dropped, and why (20)

- **Similarity variants at Spearman 0.97 or more with a kept column (14).** Unweighted entropy maximum; square-root cosine maximum and mean; quality-weighted mean; low-mass range cut; same-adduct mean; timsTOF-only and non-timsTOF-only maxima; merged query against rows; single queries against consensus; consensus cosine; same-adduct margin; adduct count at 0.7; nearest-neighbour fingerprint Tanimoto. In each case the kept column has the equal or better isomer AUC.
- **Redundant flag (1).** `pl_ref_has_tims`, the binary form of `pl_ref_frac_tims` (0.990).
- **Parameter variant (1).** `pl_ana_dform_atoms_top1`.
- **Weak (2).** `pl_ana_dform_known_w` (class-2 0.527 / 0.483, zero for 74% of pairs) and `pl_te_loss_bin_tanimoto` (0.568 / 0.529).
- **No signal as built (2).** `pl_ana_shift_share_top1` is nearly constant inside a molecule; a candidate-level version needs the candidate's atoms, which is `cf_` territory. `pl_te_units_supported` is near-constant.

Three live pairs still correlate at 0.97 or more, each justified in `notes`:

- `pl_own_frac_q_ge07` with `pl_own_n_sources_ge07`: 0.998 from 96% joint zeros, 0.37 among non-zero rows.
- `pl_own_entw_max` with `pl_own_sameadd_entw_max`: 0.973. Under plain class-1 the same-adduct rule holds 0.957 isomer AUC against 0.868.
- `pl_hit_best_other` with `pl_hit_best_any`: 0.974. The second is molecule-level context.

## Molecule-level context columns

Constant across a molecule's candidates: `pl_hit_best_any` (the number behind the public 0.9 gate), `pl_hit_top_gap`, `pl_hit_n_window_structs`. Nearly constant: `pl_ana_top1_sim`, `pl_ana_n_ge06`. `pl_hit_n_isomer_structs` is constant within a formula; it counts the candidate itself, so it cannot double as a "has references" flag.

## Boundary claims

- `pl_ref_n_spectra` and `pl_ref_n_sources` are popularity-like (`prior=True`) and do not count against F3's eight.
- `pl_hit_n_window_structs` and `pl_hit_n_isomer_structs` count library structures with references in the mass window, not F4's candidate pool.
- The neutral mass is used only to place the window; no mass feature is emitted.
- The pooling quality weight is never emitted.
- Peak matching uses 0.01 Da (`compute(match_da=...)`), not `MassTol.fragment_window`.
- `pl_ana_dform_*` are label-based but formula-level.
- `pl_ana_scaffold_w` compares scaffolds with neighbours; it is not a scaffold frequency prior.

## Problems in shared code

None blocked F5. Two observations:

- `pair_report` skips molecules whose truth is NaN, so a class-2 AUC can rest on zero molecules.
- `redundancy` uses pairwise-complete rows, so a masked copy shows as a duplicate even though its missingness differs.

## Sources and licences

| Source | What was taken | Licence |
| --- | --- | --- |
| Li et al. 2021, spectral entropy; `ms_entropy` | Entropy similarity and weighting; precursor removal at 1.6 Da; 1% floor. Reimplemented | Apache-2.0 |
| Li and Fiehn 2023, flash entropy search | Open plus neutral-loss search; binning for speed (idea) | Apache-2.0 |
| matchms | Cosine and modified cosine definitions, greedy assignment. Reimplemented | Apache-2.0 |
| MS2Query, de Jonge et al. 2023 | Idea of hit-reliability features | Apache-2.0 |
| TIMS-Bench (Enveda) | Thresholds only: 0.7 and at least 3 matched fragments. Its NIST-containing library was not touched | Apache-2.0 code |
| Scheubert et al. 2017 | Idea of an empirical null and search-space dependence | Paper |
| ModiFinder | Idea of shifted against unshifted peaks, from the research report. No code read | Academic-only; not used |
| Public analog-propagation engine | Tanimoto times similarity cubed, as described in `Research/README.md`. Rebuilt | Idea only |
| RDKit 2026.03.3 | Fingerprints, scaffolds, metric key | BSD-3-Clause |

No web pages were fetched for this family. Papers are cited as `Research/README.md` and `Research/class-1-public-spectra.md` summarise them.

## Not verified, and open questions

- Nothing was run on the full training file. Tables, neighbourhoods, timings and memory at 2.5M rows are extrapolations.
- Only one enveda-180 truth has an other-library reference, so every class-1 number is about 198 common natural products.
- The 0.9-rule numbers use F5's similarity; the public rule's own error rate was not reproduced.
- Library hygiene is flagged, not enforced. Mass-inconsistent rows, byte-identical spectra and conflicting-label pairs are still in the library. `pl_ref_frac_mass_ok` and `pl_hit_ref_confus` expose two of these.
- Fingerprints are computed on the SMILES as given, not on the metric's canonical tautomer.
- Ranker training must set `exclude`: own-source rows for class-1-style rows, all rows of the structure for class-2-style rows. Pools must include candidates without spectra.
- If no hidden-test molecule is in enveda-180, a high similarity to a timsTOF reference is always a wrong hit. `pl_ref_frac_tims` and `pl_hit_margin_xinst` let a ranker learn that only if the training rows are built class-1 strict.

## Addendum 2026-10-11: sourcing and chemistry validation

Written by the orchestrator from the loose-ends agent's working notes and tables; the agent was cut off before it wrote this section. The full sourcing table, with a numbered verdict on each claim, is in [../LOOSE_ENDS.md](../LOOSE_ENDS.md). Nothing in F5 computes differently: all 102 `pl_` ranker columns are bit-identical in the rebuilt sample matrices of both regimes. Source and rationale fields changed in `specs.py`, and comments in `similarity.py`.

**The sources were opened this time.** The table under "Sources and licences" above cited papers as earlier research notes summarised them. The agent read them at their origin. These attributions were wrong or imprecise and are corrected in the specs:

- The 1.6 Da precursor guard is not in Li et al. 2021. It comes from `ms_entropy` and Li and Fiehn 2023, who say they took it from the settings of the NIST MS Search 3.0 software.
- Flash entropy search does not bin spectra; the paper says the method needs no binning. The binning here is this family's own choice.
- matchms's cosine defaults are intensity power 1; the square-root transform is the GNPS convention (Watrous et al. 2012, read in full: modified cosine with square-root intensities, edges at cosine 0.7 with 6 matched peaks). On ties in greedy assignment this report was wrong about matchms: its source sorts with a reversed stable sort, so an exact tie goes to the shifted pair, not the direct one. The direct-first rule here is this family's own choice, and no value changes.
- MS2Query's model has five inputs and none is a margin or a competitor score. `pl_hit_margin` and its relatives are this family's own idea.
- Scheubert et al. 2017 use decoy libraries and a mixture model, and show that thresholds differ between projects. "Empirical null" and "depends on the search space" overstated it.
- TIMS-Bench's thresholds (similarity 0.7, at least 3 matched fragments) were verified in its Methods.

**Licence flags.** Nothing incompatible is used as code or data. Three items trace to NIST-related work and are the owner's call, because the hosts forbid NIST-derived data and models:

- The 1.6 Da precursor guard is one published constant taken, by its authors, from NIST MS Search settings. F3-cf uses 0.5 Da for the same purpose, so a value chosen on the sample is an easy replacement.
- The weighted entropy similarity (weight 0.25 + 0.25 S below S = 3) is a published formula whose constants were chosen on a benchmark that included NIST20. The hosts' own TIMS-Bench uses the same similarity. Unweighted variants exist here as dropped columns.
- One rationale quotes a statistic (about 15% false discoveries at 0.9) that Li 2021 measured on NIST20. It is text only.

ModiFinder is licensed for academic and non-profit use only; it was confirmed that no code was read or taken.

**Library hygiene, new.** The bisulfate ion at m/z 96.96 appears in reference spectra of sulfur-free compounds: 75 of 185 'ESI-QFT' records (MoNA, RIKEN), 20 of 934 Orbitrap records and 0 of 693 timsTOF records in the agent's control set. It is background or a co-isolated ion, not a fragment. Reference spectra from those sources therefore carry at least one peak that does not belong to the labelled structure. The effect on this family's similarity scores was not measured.

**An idea judged and not built.** An MS2Query-style "similarity of the candidate's nearest structural neighbours" was considered and left out as the mirror image of the `pl_ana_` columns.
