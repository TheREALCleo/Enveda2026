# F3-cf report: in-silico fragmentation (`cf_`)

Written 2026-10-09 by the F3 agent; filed by the orchestrator from the agent's hand-back text, unedited apart from heading levels. All numbers come from `python -m features.f3_cf.diagnose_cf` (add `--variants` and `--errors` for the last two tables) on `data/fe_sample` (build seed 20261009): 10,693 (molecule, candidate) pairs of 400 pseudo-molecules, 1,876 timsTOF spectra, `MassTol` defaults (10 ppm, 0.003 Da floor), no random numbers. `auc_isomer` is the within-molecule AUC of the truth against same-formula decoys from `pair_report`. Decoys are training structures only. These are not MRR@25.

## What was built

- `fragmenter.py`: a bounded fragmenter on the stereo-stripped heavy-atom graph.
- `compute.py`: `compute(spectra, pairs, tol=DEFAULT_TOL, names=None)` returns float32 indexed by `(molecule_id, cand_key)`. `FEATURE_NAMES` and `RANKER_FEATURES` both have 35 columns.
- `specs.py`: 39 rows (35 `verified_local`, 4 `dropped`). The docstring holds the shared definitions.
- `tests/test_cf.py`: 16 tests, including a run on the placeholder `test.parquet` with dummy candidates.
- `diagnose_cf.py`, `measured.py`: the diagnostics and their generated record.

## The fragmenter

- **Depth-1 event.** One acyclic single bond cut, or a ring opening: two ring bonds whose joint removal disconnects the molecule.
  - Two ring bonds do that exactly when they lie on the same set of cycles. This is found exactly from a spanning tree: each non-tree bond gets one bit, each tree bond the bits of the fundamental cycles through it, and bonds with equal non-zero labels form a class.
  - Checked against brute force on 300 random sample candidates: identical event sets, except one 31-membered macrocycle where the class cap applies (361 of 386 events kept).
- **Pieces.** Each event gives two pieces; both are depth-1 fragments.
- **Depth-2 fragment.** The molecule minus one piece of each of two events from different classes whose pieces are disjoint.
  - Exactly one such pair of pieces exists per pair of events and the remainder is always connected, so no connectivity test is needed. Masses, hydrogen counts and costs come by subtraction in numpy.
  - Checked against brute force on 60 candidates: identical depth-2 mass multisets (same macrocycle exception).
- **Cost.** A fragment's bond count is the number of bonds on its boundary (1 to 4). Its bond cost uses MAGMa's weights: single 1, double 2, triple or aromatic 3, times 2 when both atoms are carbon.
- **Caps.** 300 events per ring class, 800 events per molecule, 20,000 depth-2 fragments, 120 heavy atoms. All tie-breaks use mass and cost, so the result does not depend on atom order.
- **Size on the sample.** Median 41 events and 621 depth-2 fragments per candidate; 99th percentile 63 and 1,597.

## Matching

- A fragment explains a peak when `m_f + h * m_H + carrier` is within `tol.fragment_window` of the peak.
- Carriers: proton; sodium or potassium retained, or proton, for metal adducts; minus proton in negative mode. Ammonium, formate and chloride adducts are treated as the protonated or deprotonated molecule.
- Hydrogen shift: `|h| <= min(bonds, 2)`. Equal parity of `h` and bond count means an even-electron ion.
- Negative-mode fragments need a heteroatom.
- In-source water-loss adducts allow the lost water for free.
- Peaks are read with preset `f01`. Peaks at or above precursor m/z minus 0.5 Da are not considered. No deisotoping.
- A merged spectrum is skipped when singles of the same adduct cover all its energies (F1's finding).
- Per-spectrum values are averaged over the used spectra with equal weight.
- Matching works backwards: each (peak, hydrogen shift, carrier) asks for a base mass, which is looked up in the sorted fragment masses. That is a few thousand lookups per candidate, not hundreds of thousands.

## Three views of "explained"

- `d1`: a depth-1 fragment.
- `b2`: a fragment with at most two bonds cut.
- `d2`: any fragment of depth 2 or less (up to four bonds).

The narrower the view, the better it separates isomers; the wider, the more intensity it covers. Mean explained intensity is 0.147, 0.214 and 0.433 for the three.

## Diagnostics

| Feature | Status | Coverage | auc_all | auc_isomer | n | top1 | auc_isomer NP | auc_isomer E180 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cf_exp_int_d1 | verified_local | 1.000 | 0.898 | 0.865 | 367 | 0.494 | 0.792 | 0.930 |
| cf_exp_int_b2 | verified_local | 1.000 | 0.892 | 0.850 | 367 | 0.517 | 0.735 | 0.954 |
| cf_exp_int_d2 | verified_local | 1.000 | 0.864 | 0.814 | 367 | 0.402 | 0.687 | 0.928 |
| cf_exp_cnt_d1 | verified_local | 1.000 | 0.893 | 0.862 | 367 | 0.471 | 0.774 | 0.941 |
| cf_exp_cnt_b2 | verified_local | 1.000 | 0.879 | 0.837 | 367 | 0.491 | 0.702 | 0.958 |
| cf_exp_int_ee | dropped | 1.000 | 0.894 | 0.851 | 367 | 0.496 | 0.738 | 0.954 |
| cf_exp_int_upper | verified_local | 0.994 | 0.882 | 0.845 | 365 | 0.419 | 0.741 | 0.939 |
| cf_exp_int_d2w | dropped | 1.000 | 0.860 | 0.801 | 367 | 0.386 | 0.672 | 0.917 |
| cf_exp_idf | verified_local | 0.999 | 0.888 | 0.850 | 367 | 0.532 | 0.728 | 0.960 |
| cf_exp_idf_d1 | dropped | 0.999 | 0.897 | 0.865 | 367 | 0.483 | 0.782 | 0.939 |
| cf_dep_nbonds_mean | verified_local | 0.989 | 0.179 | 0.198 | 367 | 0.327 | 0.326 | 0.081 |
| cf_dep_d2_share | verified_local | 0.989 | 0.185 | 0.202 | 367 | 0.210 | 0.270 | 0.140 |
| cf_dep_cost_mean | verified_local | 0.989 | 0.164 | 0.176 | 367 | 0.345 | 0.279 | 0.083 |
| cf_sc_magma | verified_local | 1.000 | 0.092 | 0.131 | 367 | 0.573 | 0.240 | 0.033 |
| cf_sc_metfrag | verified_local | 1.000 | 0.910 | 0.873 | 367 | 0.634 | 0.755 | 0.980 |
| cf_sc_metfrag_d1 | verified_local | 1.000 | 0.924 | 0.892 | 367 | 0.601 | 0.805 | 0.971 |
| cf_sc_parsimony | verified_local | 1.000 | 0.899 | 0.859 | 367 | 0.581 | 0.730 | 0.975 |
| cf_top_base | verified_local | 1.000 | 0.855 | 0.813 | 367 | 0.281 | 0.709 | 0.907 |
| cf_top_3 | verified_local | 1.000 | 0.886 | 0.848 | 367 | 0.414 | 0.731 | 0.953 |
| cf_top_unexpl_max | dropped | 1.000 | 0.148 | 0.205 | 367 | 0.304 | 0.328 | 0.095 |
| cf_top_unexpl_b2 | verified_local | 1.000 | 0.131 | 0.174 | 367 | 0.386 | 0.289 | 0.071 |
| cf_h_abs_mean | verified_local | 0.989 | 0.343 | 0.355 | 367 | 0.097 | 0.411 | 0.304 |
| cf_h_radical_share | verified_local | 0.989 | 0.302 | 0.331 | 367 | 0.128 | 0.408 | 0.261 |
| cf_err_ppm_abs | verified_local | 0.989 | 0.306 | 0.396 | 367 | 0.120 | 0.432 | 0.364 |
| cf_err_ppm_sd | verified_local | 0.962 | 0.350 | 0.401 | 367 | 0.128 | 0.443 | 0.363 |
| cf_cut_n_used | verified_local | 1.000 | 0.825 | 0.785 | 367 | 0.240 | 0.693 | 0.868 |
| cf_cut_cheap_recall | verified_local | 0.901 | 0.924 | 0.887 | 264 | 0.327 | 0.770 | 0.930 |
| cf_cut_both_sides | verified_local | 1.000 | 0.757 | 0.723 | 367 | 0.164 | 0.638 | 0.799 |
| cf_cut_d2_supported | verified_local | 0.979 | 0.882 | 0.836 | 364 | 0.366 | 0.729 | 0.934 |
| cf_ce_depth_concord | verified_local | 0.797 | 0.736 | 0.715 | 279 | 0.058 | 0.665 | 0.738 |
| cf_ce_low_d1 | verified_local | 0.884 | 0.905 | 0.870 | 312 | 0.450 | 0.757 | 0.940 |
| cf_ce_high_d2_gain | verified_local | 0.845 | 0.661 | 0.663 | 289 | 0.148 | 0.539 | 0.726 |
| cf_add_pos_b2 | verified_local | 0.932 | 0.884 | 0.855 | 338 | 0.507 | 0.739 | 0.958 |
| cf_add_neg_b2 | verified_local | 0.458 | 0.871 | 0.798 | 182 | 0.431 | 0.696 | 0.924 |
| cf_add_metal_b2 | verified_local | 0.129 | 0.673 | 0.622 | 58 | 0.141 | 0.656 | 0.525 |
| cf_add_min_class | verified_local | 0.441 | 0.849 | 0.803 | 176 | 0.455 | 0.720 | 0.920 |
| cf_add_cut_jaccard | verified_local | 0.289 | 0.603 | 0.583 | 166 | 0.094 | 0.545 | 0.633 |
| cf_opp_n_frag_d1 | verified_local | 1.000 | 0.493 | 0.509 | 367 | 0.069 | 0.495 | 0.522 |
| cf_opp_n_frag_d2 | verified_local | 1.000 | 0.488 | 0.512 | 367 | 0.066 | 0.508 | 0.516 |

Notes on the table:

- An AUC below 0.5 means lower is better.
- `n` is the number of molecules with a same-formula decoy and a defined value. The NP and E180 columns use 174 and 193 molecules for full-coverage features.
- No pair of returned columns reaches absolute Spearman 0.97. The closest are `cf_exp_int_b2` with `cf_exp_idf` (0.946) and with `cf_add_pos_b2` (0.935).

## What the numbers say

- **Parsimony is the main effect.** One event beats two (0.865 against 0.814 for explained intensity). The best single column weights depth-1 matches by mass and intensity (`cf_sc_metfrag_d1`, 0.892). This agrees with the participants' claim that favouring fewer cleavages helps.
- **Three-bond and four-bond fragments hurt coverage features but help depth features.** See the variant table below. That is why the family carries the `b2` view next to `d2`, not a global cap.
- **The sample flatters the family.** On the 200 Enveda-180 queries almost everything scores 0.93 to 0.98. On the 200 natural-product queries the same columns score 0.69 to 0.80. The hidden test is natural-product-like, so expect the lower figure.
- **Energy coherence is real but modest.** `cf_ce_depth_concord` reaches 0.715 (0.665 on natural products) on the 279 molecules with two single-energy spectra of one adduct. `cf_ce_low_d1` is among the strongest columns (0.870).
- **Predicted-but-absent works.** `cf_cut_cheap_recall`, the share of the candidate's cheap bonds that are seen breaking, scores 0.887 on 264 molecules.
- **Rarity weighting does not beat plain coverage on AUC** (0.850 for both `cf_exp_idf` and `cf_exp_int_b2`), but the truth is strictly best more often (53.2% against 51.7%). It is pool-relative, so its value will change with the candidate source.
- **Weakest columns:** `cf_add_cut_jaccard` (0.583, 29% coverage) and `cf_add_metal_b2` (0.622 on 58 molecules). They are kept because each is the only column for its idea; both are candidates for the first cut.

## Matching variants (sample tuning record, `auc_isomer`)

These were run before the `b2` view existed, when `cf_exp_idf` used the `d2` view.

| Column | Default (10 ppm / 3 mDa, h 2, 4 bonds) | 5 ppm / 2 mDa | 20 ppm / 5 mDa | h up to 1 | At most 3 bonds | At most 2 bonds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cf_exp_int_d1 | 0.865 | 0.860 | 0.864 | 0.859 | 0.865 | 0.865 |
| cf_exp_int_d2 | 0.814 | 0.822 | 0.812 | 0.830 | 0.805 | 0.850 |
| cf_sc_metfrag | 0.873 | 0.881 | 0.875 | 0.880 | 0.871 | 0.870 |
| cf_sc_parsimony | 0.859 | 0.864 | 0.857 | 0.854 | 0.851 | 0.862 |
| cf_top_3 | 0.848 | 0.847 | 0.847 | 0.841 | 0.840 | 0.851 |
| cf_exp_idf (d2 view) | 0.810 | 0.811 | 0.806 | 0.821 | 0.816 | 0.850 |
| cf_ce_depth_concord | 0.715 | 0.717 | 0.710 | 0.711 | 0.680 | 0.687 |
| cf_h_radical_share | 0.331 | 0.342 | 0.336 | 0.384 | 0.336 | 0.479 |

- **By source.** `cf_exp_int_d2` on natural products / Enveda-180: 0.687 / 0.928 with four bonds, 0.663 / 0.934 with three, 0.735 / 0.954 with two. Limiting `h` to 1 moved `cf_exp_int_d1` from 0.792 to 0.759 on natural products and from 0.930 to 0.949 on Enveda-180, so 2 was kept.
- **Tolerance.** Nothing moved by more than 0.03, so the shared default stands.
- These choices were made on the same 400 molecules that the table reports. They are tuning, not validation.

## Mass error of the true structure's matches

- All depth-1 matches of the truth (11,437 peaks): median +2.72 ppm, MAD 3.42, 5th to 95th percentile -10.3 to +15.1, 56.8% within 5 ppm.
- Peaks at 10% of base peak or more (4,204): median +2.85 ppm, MAD 2.37, 5th to 95th -6.4 to +11.4, 67.6% within 5 ppm.
- This agrees with F2's +0.44 mDa offset. A 5 ppm window would cut a third of real matches. `MassTol` has no fragment offset field, so none is subtracted.

## Cost

- 3.5 to 3.8 ms per pair for the whole family over three runs on a shared machine, fragmentation included.
- By candidate size: 2.2 ms under 20 heavy atoms, 3 to 4 ms at 20 to 45, 6.6 to 7.2 ms above 45.
- The sample's largest candidate has 77 heavy atoms; nothing larger was timed.
- Every feature is marked `low`. The family is cheap enough for full pools of a few thousand candidates per molecule.

## Tried and dropped

- `cf_exp_int_d2w` (depth 2 plus one extra water loss): Spearman 0.978 with `cf_exp_int_d2` and a lower AUC (0.801 against 0.814).
- `cf_exp_int_ee` (even-electron explanations only): Spearman 0.950 with `cf_exp_int_b2`, same AUC. The idea stays in `cf_h_radical_share`.
- `cf_exp_idf_d1`: Spearman 0.953 with `cf_exp_int_d1`, same AUC.
- `cf_top_unexpl_max`: replaced by `cf_top_unexpl_b2` (0.174 against 0.205, lower is better).
- Not built:
  - hand-written bond propensities beyond MAGMa's weights (participants report no gain);
  - a third generation (participants report a loss, and the three-bond variant above agrees);
  - a shifted-peak null model (all masses sit on the same formula lattice, so shifted decoys match nothing);
  - retained ammonium, formate or chloride on fragments;
  - deisotoping (F2's).

## Sources and licences

- MetFrag: Wolf et al. 2010 and Ruttkies et al. 2016. Scoring exponents 1.84, 0.59 and 0.47 are taken from the paper. The software is LGPL and was not read.
- MAGMa: Ridder et al. 2012. Bond weights and the missing-fragment penalty of 10 come from `NLeSC/MAGMa` `pars.py`, Apache-2.0, values only. The paper itself was not read.
- `coleygroup/ms-pred` fragmentation engine: MIT, copyright 2023 Samuel Goldman. Read for the bit-set representation and hydrogen-shift handling; no code copied.
- FIORA: Nowatzky et al. 2025, MIT. Paper read for the observed fragment ion series and the limits of single-step models.
- Participant claims on cleavage-count parsimony: Kaggle discussion 743254, as summarised in the research notes. Leads, not reproduced results, apart from the agreement shown above.
- RDKit 2026.03.3, BSD-3-Clause.

## Open questions

- The natural-product AUCs are the ones to trust. A validation set with PubChem or COCONUT isomers as decoys would say more than this sample can.
- If the hosts' electron-mass correction removes the +0.44 mDa offset in the hidden test, `cf_err_ppm_abs` and `cf_err_ppm_sd` shift with it. They are the columns most exposed to calibration.
- Candidates above 120 heavy atoms get NaN. The hidden test tops out at 1,159 Da, about 80 heavy atoms, so this should not bite.
- `cf_exp_idf` depends on which candidates share the pool. It should be recomputed whenever the candidate source changes.

## Addendum 2026-10-11: sourcing and chemistry validation

Written by the orchestrator from the loose-ends agent's working notes and tables; the agent was cut off before it wrote this section. The full sourcing table is in [../LOOSE_ENDS.md](../LOOSE_ENDS.md). Of the 35 `cf_` ranker columns, 33 are bit-identical in the rebuilt sample matrices of both regimes; the two error columns changed on purpose.

**The electron-mass switch now reaches the error features.** `compute(..., electron_offset=None, frag_offset_mda_pos=0.45)`. With `None` the errors are raw, as before. `features.tools.build_features.build_all` always passes the offset it measured from the spectra, the same value F4 gets, so training and test rows are on one scale. Only `cf_err_ppm_abs` and `cf_err_ppm_sd` move; which fragment explains a peak, and every window, still use raw m/z. On the sample with the offset applied: `cf_err_ppm_abs` auc_isomer 0.396 to 0.377 and auc_all 0.306 to 0.279 (lower is better, so stronger); `cf_err_ppm_sd` 0.401 to 0.401. Three tests were added (19 in this family). This closes the second open question above.

**Tolerance.** At 8 ppm, 33 of the 35 features change at all, in a median 3.9% of rows; no feature is better or worse by 0.005 in strength against same-formula decoys. The shared default stays at 10 ppm with a 3 mDa floor.

**Sources.**

- MetFrag's three scoring exponents were verified in Ruttkies et al. 2016. The software is LGPL and was not read.
- MAGMa's bond weights and its hydrogen-shift range were verified in its code (`pars.py`, `fragmentation_py.py`, Apache-2.0). The hydrogen-shift range is MAGMa's; one spec had attributed it to MetFrag, where it was not found. The MAGMa paper was read as an abstract only.
- Kaggle thread 743254 was read at the source. The claim that same-formula candidates are about 98% of wrong winners is there. Its comments report an ablation: down-weighting two-bond cleavages +0.030, hand-written propensity weights -0.002, allowing three-bond cleavages -0.031; and +0.065 on the tuning panel against +0.023 on held-out panels. That agrees with the direction measured here.
