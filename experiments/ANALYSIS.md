# Analysis of the 2026-10-14/15 full run

Branch `feat/feature-group-replacement`, cut from `feat/feature-ledger-harness-report` at `b27b636` on 2026-10-17.

The decision rule was committed (`b96f3ef`) before Part 1(c) was run. Everything after it was written afterwards.

## Labels and provenance

Every number carries one of three labels:

- **[measured]**: computed on 2026-10-17 on the session machine (i7-1165G7, 4 cores, 16 GB, no GPU) by a script in `experiments/analysis/`, from the outputs of the laptop run. The data and code versions are those in the next paragraph unless a line says otherwise.
- **[official]**: from the competition pages, as recorded in [competition.md](../competition.md) and [data.md](../data.md).
- **[guess]**: an estimate or extrapolation; the line says what it rests on.

**Data version.** `train.parquet` sha256 `9423f90ec08b941a…`, which matches [data-manifest.json](../data-manifest.json). COCONUT `coconut_csv-09-2026.zip` sha256 `38b8a3a73a40c902…`; PubChem `CID-SMILES.gz` sha256 `36b683a5…` and `CID-Mass.gz` sha256 `43ccb9bb…`.

**Run.** Stages ran from 2026-10-14 to 2026-10-16 on the training laptop (Core Ultra 9 275HX, RTX 5070 Ti, CUDA). The config hash is `b884506b3e` (default.yaml unchanged), split id `803a03803d` (5 cross-validation folds grouped by metric key, plus fold 0 as the final holdout, which is never scored here), and feature plan id `df34c78fc1`. The full model `full-xgb` has 426 features and seeds 11, 23, 37, 41 and 53. The ablation used seeds 11, 23 and 37, 5 folds, and 660 fits. Dependencies: Python 3.11.9, RDKit 2026.03.3, XGBoost 3.2.0, LightGBM 4.7.0, numpy 2.3.3, pandas 2.3.3.

**Code version.** The laptop copy was not a git checkout, so `env.json` holds no commit. The code version is pinned by hashes instead: the config hash, all 44 model signatures and the 426 feature names recomputed with this branch's code at `b27b636` match the run exactly ([integrity](#part-1a-integrity)).

**Scripts.** Each command below runs with `--work data/run_20261015/experiments/main --out data/run_20261015/analysis`. Outputs go to that ignored folder.

| Script | Part | Runtime on the session machine [measured] |
| --- | --- | --- |
| `integrity.py --zip <experiments.zip>` | (a) | 183 s |
| `conditions.py` | (b) | 14 s for the tables, 265 s with the three LightGBM rankers |
| `contrib.py` | (c) | 330 s (10,000 molecule resamples; 2,000 for the seed-aware check) |
| `addone_smoke.py` | (c) | 205 s |
| `diagnose.py` | (d) | about 200 s |
| `misses.py --coconut-zip <coconut zip>` | (e) | 18 s |
| `laptop_shap.py` | (d), laptop only | see [LAPTOP.md](LAPTOP.md) |

## Summary

1. **Useless (by the pre-registered rule): F1 acquisition (71 features) and F2 fragment chemistry (68).** Removing either one changes nothing that can be seen. In class 2, removing F1 changes MRR@25 by −0.008 (95% CI −0.037 to +0.022) on NP-45 and by +0.0001 (−0.0004 to +0.0005) on all molecules. For F2 the changes are +0.002 (−0.019 to +0.025) and +0.0001 (−0.0004 to +0.0005). The Holm-adjusted p is 1.0 for all four [measured]. They are **individually useless but jointly needed** (rule item 7). Removing both together (`x:level_molecule`) costs 0.012 (0.011 to 0.013, Holm p 0.003) on all molecules and 0.041 (0.004 to 0.082, Holm p 0.20) on NP-45 [measured]. Each family substitutes for the other.
2. **Redundant: none under the strict rule.** F4 (81 features) is the near case. Removing it costs 0.0023 on all molecules (0.0016 to 0.0031, Holm p 0.003, still significant under the seed-aware check), which is below the 0.005 noise floor. On NP-45 the cost is +0.019 (−0.004 to +0.045, Holm p 0.73) [measured]. So F4 is labelled "contributes (below the noise floor)": redundant on natural products and marginal everywhere else. It is not replaced.
3. **Contributes: F3 candidate descriptors, F3 in-silico fragmentation, F5 library** (remove-one Holm p 0.003 on both panels) [measured]. F3cf's and F5's remove-one effects are overstated, because 10 and 14 of the 15 fits without them stopped after one or two rounds (item 4).
4. **The add-one protocol of this run does not measure what it claims.** In every pool the truth is the first row, and XGBoost breaks score ties by row order. A barely trained model therefore looks excellent to early stopping, which then keeps it: the 12-feature base read 0.88 on early stopping against 0.12 out of fold, and stopped after one round in 11 of 15 fits [measured]. Every family's add-one arm has 14 or 15 such fits. So the rule's add-one leg could not be read from the run. With the fix (rows shuffled inside groups; on this branch), a small CPU check gives these add-one effects on NP-45 [measured, indicative]: F1 +0.0101 (−0.003 to +0.027), F2 +0.0072 (−0.003 to +0.021), F1+F2 +0.0102 (+0.001 to +0.023). On the E180 subsample all three are about −0.002. **F2 stays useless. F1 sits on the 0.01 line**; the laptop rerun decides between useless and redundant ([LAPTOP.md](LAPTOP.md), step 2).
5. **The evaluation pools are easier than the test in ways a ranker can use without spectra.**
   - In every class-2 pool, the truth is the only candidate that is both a training structure and without a visible reference spectrum: that rule alone scores MRR@25 1.000 in every stratum [measured]. `in_train` is not a ranker feature, but the priors carry part of the signal. A LightGBM ranker on the seven priors alone, with no spectrum, reaches 0.713 on all molecules and 0.369 on NP-45, against 0.980 and 0.760 for the full model [measured].
   - COCONUT membership points the wrong way during training. Truths are never in COCONUT for E180 molecules (0.02%) and always for the clean natural products (100%) [measured]. A ranker trained on COCONUT membership and library presence therefore scores 0.000 on NP-45 [measured].
   - The "all molecules" panel, 98% E180, mostly measures E180-specific structure; NP-45 is the panel to read for the test.
6. **The natural-product misses are same-formula natural-product isomers, mostly from COCONUT and mostly of the same biosynthetic pathway, but not close analogues.** Of the 45 clean natural products, 15 are not ranked first in class 2. Every one of the 15 top competitors has the truth's formula. Their median Tanimoto to the truth is 0.35; 80% come from the COCONUT tier, 80% share the truth's NPClassifier pathway and 27% have a visible reference spectrum [measured]. A feature that can split them has to compare each candidate's structure with the spectrum, which is the pair-level requirement put to Part 2.
7. **45 molecules can detect only large effects.** With 80% power at α 0.05, a remove-one effect on NP-45 must be about 0.045 for F1, 0.032 for F2 and 0.035 for F4 to be seen. That rises to 0.057 / 0.042 / 0.049 at the Holm first-step α. An add-one effect for F1 or F2 must be about 0.01 [measured by simulation from the observed per-molecule differences; the normal formula agrees within 0.003].

## Decision rule (pre-registered 2026-10-17, before Part 1(c))

**What I had seen before writing it.** The harness's own tables in `ablate/xgb/{add_one,leave_one_out,cumulative}.csv` (unadjusted 95% bootstrap intervals, 2,000 resamples, three seeds) and `eval/full-xgb/summary.csv`. The recomputation with Holm correction, the seed-aware sensitivity check and the detectable-effect calculation had not been run. The owner's rule is quoted first; the operational choices that follow are mine and are fixed here so that the results cannot choose them.

**Owner's rule (2026-10-17).** A group is useless if its remove-one effect on the 45 clean natural products and on all molecules has a 95% interval that includes 0, and its add-one effect over the 12 mass features is below 0.01. A group that helps alone but adds nothing next to the others is redundant, not useless. Redundant groups are listed and not replaced.

**Operational definitions.**

1. **Unit.** The six feature families the ablation ran on: F1 `f1_qa` (71), F2 `f2_qc` (68), F3 `f3_cs` (69), F3 `f3_cf` (35), F4 `f4_pm` (81), F5 `f5_pl` (102). The ten cross-cutting sets overlap the families; they are reported for context and get no label. The ledger's 44 groups inside the families were not ablated in this run, so they get no label either.
2. **Regime.** Labels are decided in `class2` (every molecule has it; it is how class-2 and class-3 test molecules look to a library). `class1_strict` is reported beside it. A family that is useless in `class2` but whose `class1_strict` remove-one effect is positive and survives Holm on either panel is labelled "useless in class2 only" and gets no subagent without asking the owner.
3. **Panels.** "NP-45": stratum `np`, the 45 clean natural products. "All": stratum `all`, the 10,464 clean cross-validated molecules (`np` + `e180_xref` + `e180`; the 400 development-sample molecules excluded). `np_dev` (200) is shown, flagged as an upper bound, and never decides a label.
4. **Effect.** Per molecule, reciprocal rank at 25 averaged over the ablation seeds (11, 23, 37), exactly as `experiments/evaluate.py` computes it. Remove-one: full model (426 features) minus full model without the family. Add-one: base (the 12 `pm_mass_` and `pm_iso_` features) plus the family, minus base. The effect is the mean of the per-molecule differences.
5. **Interval and test.** Paired percentile bootstrap over molecules, 10,000 resamples, fixed seed. Two-sided p = min(1, 2 · min(share of resampled means ≤ 0, share ≥ 0)), each share computed as (count + 1) / (resamples + 1). Holm correction across the 16 sets of one protocol within one (regime, panel). "The interval includes 0" means Holm-adjusted p ≥ 0.05. Unadjusted 95% intervals are reported as well; a family whose label would differ between the unadjusted and the Holm reading is marked **borderline** and both readings are given.
6. **Labels** (each family gets exactly one):
   - **useless**: remove-one includes 0 on NP-45 and on All, and the add-one point estimate is below 0.01 on NP-45 and on All.
   - **redundant**: remove-one includes 0 on both panels, and the add-one point estimate is at least 0.01 on at least one panel.
   - **contributes**: remove-one excludes 0 with a positive effect on at least one panel. If that effect is below the harness's 0.005 noise floor it is labelled "contributes (below the noise floor)".
   - **harmful**: remove-one excludes 0 with a negative effect on at least one panel and with a positive effect on none. Reported; no subagent without asking.
7. **Joint check.** If two or more families are labelled useless and the run holds a set that is exactly their union, its remove-one result is reported. If that union's removal excludes 0, the families are "individually useless, jointly needed", and every replacement must also be tested against removing the union. (`x:level_molecule` is exactly F1 + F2.)
8. **Subagents.** One per family labelled useless, and none for any other label.
9. **Smallest detectable effect.** For NP-45: (z(1 − α/2) + z(0.8)) · sd(per-molecule difference) / √45, at α = 0.05 and at the Holm first-step α = 0.05/16, using the observed spread of each family's remove-one differences; checked by simulation (shift the observed differences, count how often the bootstrap rejects).
10. **Seed-aware check (sensitivity only).** The rule's interval resamples molecules of seed-averaged scores and ignores retraining noise. A second bootstrap that also resamples the three seeds of each arm is reported beside it; it does not change a label, but a label that flips under it is flagged.

## Part 1(a): integrity

`integrity.py` ran 48 checks. 47 pass; the one that fails is that no code commit was recorded [measured]. Nothing was extracted for checks that the archive can answer: the size of each `.npy` member is compared with its header, which is streamed from the zip.

| What | Claimed | Found [measured] |
| --- | --- | --- |
| Archive | 19 GB, 2,285 entries | 19,006,886,935 bytes in 2,096 files plus 189 directory entries; the 953 `.npy` headers all agree with their member sizes |
| `library/store` | 4,619,733,451 bytes | the same |
| keys | 277,566 SMILES, 274,195 metric keys | the same |
| split | 12,703 molecules, 35,768 spectra, molecules per stratum and fold | the same; one fold per metric key; metric keys unique across molecules |
| pools | 1,366,425 rows; decoys train 346,199, COCONUT 245,358, PubChem 762,165 | the same; one truth per pool, no duplicate key, truth inside the window for every molecule |
| library | 2,539,608 rows (= `train.parquet` rows in the manifest), 274,195 structures | the same |
| features | 476 chunks, 1,633,053 rows, 15,207 groups (12,703 class2 + 2,504 class1_strict) | the same; columns are META plus this branch's 426 ranker features in build order, all float32; one truth per group; groups contiguous; class2 rows are exactly the pools; class2 truths never have a visible reference spectrum, class1_strict truths always do |
| models | 660 ablation fits plus 25 for the full model | 44 experiments, 670 parts (the 660 count includes the full model's three ablation seeds), each shaped like its fold and finite; features and signatures equal this branch's plan and code; no fit at the 2,000-round cap; every fit on `cuda:0` |
| out-of-fold scores | complete | every cross-validation row (1,397,260) scored by every seed of every model, no NaN. **10,864 molecules are scored out of fold; the other 1,839 (all E180) are the final holdout, which is never scored by design**, so "all 12,703" is not the right expectation |
| stored tables | `eval/full-xgb/per_group.parquet` and the 42 stored ablation comparisons | recomputed from the predictions: identical (largest difference 1e-16) |

**Data and code versions** are in [Labels and provenance](#labels-and-provenance). Stage runtimes on the laptop, from `stage.json` [measured on the laptop]:

| Stage | Seconds |
| --- | ---: |
| keys | 235 |
| split | 16 |
| pools | 854 |
| library | 349 |
| features (last resumed part: 263 of 476 chunks) | 7,176 |
| train | 1,294 |
| ablate | 8,841 |

Summed fit time over all 670 fits is 4.07 GPU-hours.

**Fits that did not train.** `integrity_models.csv` records each experiment's distribution of best iterations. The full model and every remove-one experiment for F1, F2 and F4 have at least 294 rounds per fit. The base model and every family add-one model have a median best iteration of 1 [measured]. Part 1(c) explains why and what it means.

## Part 1(b): evaluation conditions

**Pool composition** (class2 pools; mean decoys per pool by source tier; median mass-window sizes) [measured]:

| Stratum | Molecules | Median pool | Training | COCONUT | PubChem | Window: training / COCONUT / PubChem | Same-formula decoys |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| np (clean) | 45 | 101 | 16.6 | 23.1 | 60.0 | 17 / 48 / 5,980 | 47.6 |
| np_dev | 200 | 97 | 14.7 | 21.7 | 59.9 | 12 / 38 / 5,626 | 45.0 |
| e180_xref | 2,258 | 111 | 27.3 | 19.1 | 60.0 | 73 / 22 / 11,193 | 49.7 |
| e180 | 10,000 | 111 | 27.5 | 19.3 | 60.0 | 77 / 23 / 10,694 | 48.4 |

The pool samples 60 of a median 6,000 to 11,000 PubChem structures and takes nearly every COCONUT and training structure in the window, so COCONUT and training structures are 100 to 1,000 times over-represented relative to a real retrieval window [measured from the window sizes]. `mrr25_window_est` corrects ranks for the PubChem sampling: the full model's NP-45 class2 MRR@25 is 0.760 in the pool and an estimated 0.722 against the whole window [measured; the window figure is an extrapolation].

**Reference spectra.** In class2 the truth never has a visible reference spectrum, by construction. In class1_strict it always has one: a median of 176 visible spectra for the clean natural products and 10 for `e180_xref`. Decoys carry spectra at the same rate in both regimes: 17.0% in natural-product pools and 26.7% in E180 pools. These are the training-tier decoys (100% of them), plus 1.0 to 3.5% of COCONUT-tier and 0.2 to 0.6% of PubChem-tier decoys [measured].

**The COCONUT question** [measured]. COCONUT membership was read from the run's COCONUT index, matching each candidate's metric key and the stored InChIKey blocks. The match recovers 93.2% of the COCONUT-tier decoys, which are members by construction, so non-tier membership is undercounted by up to about 7%.

| Stratum | Truth in COCONUT | Decoys in COCONUT | COCONUT members without a reference spectrum per pool |
| --- | ---: | ---: | ---: |
| np (clean) | 100% | 27.8% | 24.5 |
| np_dev | 99.5% | 27.8% | 23.0 |
| e180_xref | 0.35% | 18.8% | 18.5 |
| e180 | 0.02% | 18.9% | 18.7 |

Two consequences:

- **Training teaches the opposite of what natural-product scoring rewards.** 98% of training groups are E180, where a COCONUT member is a decoy every time. A LightGBM ranker given only COCONUT membership and library presence (`has_ref`, `n_ref_visible`) scores 0.000 on NP-45 in class2, against 0.039 for random order [measured]. It has learnt to put COCONUT members last.
- **In natural-product pools, membership alone narrows the field.** The fixed rule "COCONUT members without a reference spectrum first" scores 0.180 on NP-45 against 0.039 for random order [measured]. The hidden test is described as natural products, analogues and nature-like synthetics [official], so its truths need not all be in COCONUT. The 100% here reflects how the 245 `enveda-np-examples` structures were chosen ("common natural products" [official]).

**Leakage test: rankers without spectra** [measured]. LightGBM lambdarank was cross-fitted on the harness folds with early stopping on the next fold, using one seed (11). Rows were shuffled inside groups so that score ties cannot favour the truth.

| Columns | NP-45, class2 | All (10,464), class2 | NP-45, class1_strict | All (1,964), class1_strict |
| --- | ---: | ---: | ---: | ---: |
| the seven priors | 0.369 (0.261–0.478) | 0.713 (0.706–0.720) | 0.783 | 0.293 |
| COCONUT membership + library presence | 0.000 | 0.039 | 0.722 | 0.247 |
| both | 0.218 | 0.739 | 0.762 | 0.301 |
| full model, 426 features, for comparison | 0.760 | 0.980 | 0.901 | 0.978 |

The class-2 pools carry a structural tell: the truth is the only candidate that is a training structure and has no visible reference spectrum. Ranking on exactly that scores 1.000 in every stratum [measured]. No ranker feature holds `in_train`. The priors still recover much of the tell on E180, without a spectrum: a structure whose many close analogues are training structures with spectra, while it has none, is the hidden truth. On NP-45 the same columns reach 0.369, and in class1_strict the truth's 176 public spectra make it stand out (0.78). Read the "all molecules" panel as an upper bound shaped by E180 library structure, not as test-like. The class-2 tell matters only if the hidden class-2 molecules lack that analogue structure, which nobody can check from here.

One prior carries most of this. Ranking each class-2 pool by `cs_prior_max_tanimoto` (Tanimoto similarity to the nearest training structure, truth hidden), with candidates that have no visible reference spectrum first, scores 0.529 on NP-45 and 0.297 on all molecules, and needs no model [measured; fixed rule, ties averaged].
- No other single prior reaches 0.09 on either panel.
- The 45 clean natural products are "common natural products" with many public relatives in the training libraries. A class-2 test molecule has, by definition, no public spectra of its own, and probably fewer relatives that do [guess]. So the priors' NP-45 remove-one value (+0.090, Holm p 0.006 [measured]) is likely an overestimate of their value on the test.

**What the full model puts above the truth** [measured, five-seed mean scores]. In NP-45 class2 pools, 1.47 decoys per molecule outrank the truth. 98.5% of those are COCONUT members: a COCONUT-tier decoy outranks the truth 5.3% of the time, a PubChem decoy 0.04%. In E180 pools 0.12 decoys per molecule outrank the truth, and 21% of those are COCONUT members.

## Part 1(c): contribution per family

All rows below are class2, with seed-averaged per-molecule differences, 10,000 paired resamples and Holm correction across the 16 sets of a protocol within each (regime, panel). The seed-aware interval also resamples each arm's three seeds, with 2,000 resamples [measured]. Full table: `contrib.csv`; rule applied in `labels.csv`.

**Remove-one** (full model minus full model without the family):

| Family | NP-45 Δ (95% CI) | Holm p | All Δ (95% CI) | Holm p | All, seed-aware CI | Untrained fits, without-arm |
| --- | --- | ---: | --- | ---: | --- | ---: |
| F1 qa (71) | −0.0081 (−0.0368, +0.0217) | 1.00 | +0.0001 (−0.0004, +0.0005) | 1.00 | (−0.0007, +0.0008) | 0 / 15 |
| F2 qc (68) | +0.0018 (−0.0191, +0.0245) | 1.00 | +0.0001 (−0.0004, +0.0005) | 1.00 | (−0.0009, +0.0010) | 0 / 15 |
| F3 cs (69) | +0.1305 (+0.0685, +0.1975) | 0.003 | +0.0289 (+0.0271, +0.0308) | 0.003 | (+0.0058, +0.0425) | 3 / 15 |
| F3 cf (35) | +0.2108 (+0.1371, +0.2868) | 0.003 | +0.1193 (+0.1156, +0.1231) | 0.003 | (+0.0489, +0.1674) | 10 / 15 |
| F4 pm (81) | +0.0188 (−0.0042, +0.0452) | 0.73 | +0.0023 (+0.0016, +0.0031) | 0.003 | (+0.0013, +0.0034) | 0 / 15 |
| F5 pl (102) | +0.4345 (+0.3473, +0.5218) | 0.003 | +0.2838 (+0.2790, +0.2887) | 0.003 | (+0.2469, +0.3064) | 14 / 15 |
| F1 + F2 (`x:level_molecule`, 139) | +0.0410 (+0.0040, +0.0819) | 0.20 | +0.0121 (+0.0112, +0.0131) | 0.003 | (+0.0004, +0.0334) | 1 / 15 |

The full model (with-arm) has no untrained fit. 0.003 is the smallest Holm p that 10,000 resamples can give across 16 tests.

**Add-one** (base of 12 mass and isotope features plus the family, minus base). As recorded in the run, every arm is untrained, so this is not a measurement of the families:

| Family | NP-45 Δ | All Δ | Untrained fits: with / base |
| --- | ---: | ---: | --- |
| F1 | −0.0009 | −0.0004 | 15 / 14 of 15 |
| F2 | −0.0006 | −0.0011 | 15 / 14 |
| F3 cs | +0.1018 | +0.0695 | 15 / 14 |
| F3 cf | +0.2013 | +0.5870 | 15 / 14 |
| F4 | +0.0935 | +0.0811 | 15 / 14 |
| F5 | +0.4729 | +0.7607 | 8 / 14 |

**Indicative add-one with the row-order fix** [measured, indicative: `addone_smoke.py`, CPU, one seed (11), 5 folds, a subsample of all 245 natural-product molecules plus 1,500 random E180 molecules (1,745 molecules, 237,132 rows), default XGBoost settings; 205 s]. Every arm trained, for 5 to 165 rounds:

| Comparison | NP-45 Δ (95% CI) | Holm p | np_dev Δ | E180 subsample Δ (95% CI) |
| --- | --- | ---: | ---: | --- |
| base + F1 | +0.0101 (−0.0029, +0.0266) | 0.32 | +0.0022 | −0.0016 (−0.0058, +0.0025) |
| base + F2 | +0.0072 (−0.0033, +0.0213) | 0.32 | +0.0003 | −0.0015 (−0.0057, +0.0026) |
| base + F1 + F2 | +0.0102 (+0.0009, +0.0228) | 0.03 | +0.0028 | −0.0006 (−0.0051, +0.0038) |

**Labels under the pre-registered rule** (Holm and unadjusted readings agree for every family; no family flips under the seed-aware check):

| Family | Label | Note |
| --- | --- | --- |
| F1 acquisition | **useless** | the rule's add-one leg is unreadable in the run; the indicative add-one is +0.0101 on NP-45, on the 0.01 line, so F1 is useless or redundant, to be settled by LAPTOP.md step 2 |
| F2 fragment chemistry | **useless** | the indicative add-one (+0.0072) is below 0.01 as well |
| F1 + F2 jointly | **individually useless, jointly needed** (item 7) | replacements must also be tested against removing both |
| F4 precursor and consistency | contributes (below the noise floor) | redundant on NP-45; +0.0023 on all molecules |
| F3 candidate descriptors | contributes | |
| F3 in-silico fragmentation | contributes | the remove-one size is overstated: 10 of 15 fits without it untrained |
| F5 library | contributes | the remove-one size is overstated: 14 of 15 fits without it untrained |

The class1_strict remove-one effects of F1 and F2 are not positive anywhere (Holm p ≥ 0.58), so neither is "useless in class2 only" [measured].

**Smallest detectable effect on NP-45** (80% power; per-molecule standard deviation of the observed remove-one differences) [measured]:

| Family | sd | Normal, α 0.05 | Normal, Holm first step (α 0.05/16) | Simulated bootstrap, α 0.05 |
| --- | ---: | ---: | ---: | ---: |
| F1 | 0.101 | 0.042 | 0.057 | 0.045 |
| F2 | 0.075 | 0.031 | 0.042 | 0.032 |
| F3 cs | 0.228 | 0.095 | 0.129 | 0.082 |
| F3 cf | 0.260 | 0.109 | 0.147 | 0.106 |
| F4 | 0.086 | 0.036 | 0.049 | 0.035 |
| F5 | 0.306 | 0.128 | 0.173 | 0.130 |

The add-one differences of F1 and F2 are tighter (sd 0.017 and 0.014), so an add-one effect of about 0.010 is detectable there; but those differences come from untrained arms. **Any replacement whose gain on natural products is under about 0.03 to 0.05 will read "unclear" on 45 molecules, however real it is.**

### Why the add-one models did not train

The pools stage writes the truth as row 0 of every group, and the feature table keeps that order: 15,207 of 15,207 groups [measured]. XGBoost's `map@25` early-stopping metric breaks score ties by row order. A model after one or two rounds gives most candidates of a pool the same score (a median of 5 distinct scores among 110 candidates for the base model), so the metric credits the truth with rank 1 in tied pools: 0.88 on early stopping for a model whose tie-aware out-of-fold MRR is 0.12 [measured]. Later rounds break the ties and the metric "falls". Early stopping keeps round 1 whenever the honest score never climbs above the inflated one, which happens for every weak feature set.

- The evaluation code (`metric.group_rr`) averages over ties and is not affected. The models themselves are.
- No feature computation depends on candidate row order: within-group views use average ranks, and every other `argsort` in `features/` orders peaks or library rows [measured by reading the code].
- **Fix on this branch.** `train.row_order: shuffled` (the new default) shuffles rows inside each group at load time with a fixed seed. A changed order changes the experiment signature, so old and new fits never mix in one directory. A fit that stops within two rounds now logs a warning. Three regression tests were added.
- Effect of the fix on synthetic data: early stopping reads 0.42 with the stored order, 0.31 shuffled, and about 0.26 for random order [measured].
- Effect on the real subsample: the base model's early-stopping reading drops from 0.88 to about 0.13, and it trains for 28 to 114 rounds [measured].
- `python -m pytest experiments features -q`: 403 passed in 28 s [measured].

## Part 1(d): why F1 and F2 are weak

Per-feature diagnostics on the class2 rows of all 12,703 molecules: `diagnose_features.csv`, with family and group summaries beside it [measured]. "AUC" is the mean over pools of P(truth > decoy), with ties counted half. "Shift" compares natural-product and E180 molecules: molecule-level features once per molecule, other features on the truth rows.

| Family | Within-pool share of variance (median) | Constant within pool | Truth AUC − 0.5, NP pools (median / max) | Same, E180 (median / max) | NaN overall / NP | Shift: abs SMD / KS (median) |
| --- | ---: | ---: | --- | --- | --- | --- |
| F1 qa | 0.000 | 100% | 0.000 / 0.000 | 0.000 / 0.000 | 10% / 14% | 0.40 / 0.22 |
| F2 qc | 0.000 | 100% | 0.000 / 0.000 | 0.000 / 0.000 | 0% / 1% | 0.28 / 0.08 |
| F3 cs | 0.891 | 1% | 0.056 / 0.405 | 0.015 / 0.291 | 0% / 0% | 0.47 / 0.21 |
| F3 cf | 0.844 | 0% | 0.255 / 0.393 | 0.420 / 0.486 | 5% / 3% | 0.55 / 0.27 |
| F4 pm | 0.601 | 58% | 0.050 / 0.279 | 0.037 / 0.259 | 0% / 0% | 0.36 / 0.16 |
| F5 pl | 0.753 | 2% | 0.001 / 0.427 | 0.000 / 0.482 | 70% / 54% | 0.37 / 0.20 |

What this says about F1 and F2:

1. **Neither can order a pool by itself.** All 139 features are constant within every pool, so their whole effect on a ranking has to come through interactions with candidate-level features. The run shows that effect is small and interchangeable between the two: each family's removal costs nothing, removing both costs 0.012 on all molecules.
2. **What they mostly encode is which library a molecule came from.** A small gradient-boosted classifier (scikit-learn HistGradientBoosting, 5-fold, one row per molecule) tells natural-product molecules from E180 ones with cross-validated AUC 0.964 from F1's 71 features and 0.933 from F2's 68 [measured]. At test time every molecule is natural-product-like and timsTOF [official], so a learnt switch between "E180 mode" and "natural-product mode" has little left to switch.
3. **Coverage is thin where F1 should help most.** F1's breakdown (11 features), agreement (4) and shape (24) groups are 50%, 52% and 49% missing overall, and 77%, 69% and 54% missing on natural products. They need several energies, several adducts or both polarities, which natural-product molecules have less often. F2's adduct (2) and energy (1) groups are 96% and 72% missing [measured].
4. **Natural products look different on these features**, with a median |SMD| of 0.40 for F1 and 0.28 for F2. The largest shifts are F2's subformula shares (`qc_sf_cho_share` SMD +1.09) and nitrogen evidence (`qc_ev_nitrogen` −0.73), and F1's collision-energy and breakdown summaries. These describe the molecule's class (CHO-only natural products against nitrogen-rich screening compounds), which the candidate's own formula already states exactly.
5. **SHAP from `full-xgb`** needs the laptop. The run saved scores, not boosters, so the model has to be retrained before it can be explained. `laptop_shap.py` retrains the five seed-11 fold models in the stored row order and reports whether they reproduce the stored scores. It then writes plain SHAP: per feature and stratum, the mean |SHAP|, the within-pool spread of SHAP and the SHAP gap between the truth and its strongest decoy. It also writes SHAP interaction values for every natural-product row plus an E180 sample, summed per family pair, with the top 15 partners and their within-pool spread for every F1 and F2 feature.
   - The script was smoke-tested end to end on the toy run on CPU (7 s).
   - On the toy run, neither the script nor the harness's own training call reproduced the stored toy scores (max difference 0.41 for the harness call), so reproduction depends on the environment. That is why the script reports it and never assumes it.

## Part 1(e): natural-product misses

The full model's five-seed mean scores were compared with each natural product's truth. "Above" means a decoy scores strictly higher than the truth. COCONUT annotations (NPClassifier pathway, superclass and class; ClassyFire superclass) are read from the local COCONUT CSV, which is CC0, by first InChIKey block. Per-molecule tables are in `np_misses.csv` and `np_molecules.csv`, git-ignored [measured].

| Panel | Molecules | Not ranked first | Rank of truth in misses (quartiles) | Truth beyond 25 |
| --- | ---: | ---: | --- | ---: |
| class2, np | 45 | 15 | 2 / 5 / 8 | 0 |
| class2, np_dev (tuned-on) | 200 | 72 | 2 / 2 / 5 | 2 |
| class1_strict, np | 45 | 7 | 2 / 3 / 5.5 | 0 |
| class1_strict, np_dev (tuned-on) | 200 | 41 | 2 / 3 / 4 | 0 |

The **top competitor** in the misses (class2, np: 15 molecules) [measured]:

- **Same formula: 15 of 15.** Every one is an isomer of the truth; in np_dev, 97%.
- **Tanimoto to the truth** (Morgan radius 2, 2,048 bits): median 0.35. 20% are 0.7 or above and 40% are below 0.3, so these are mostly not near-duplicates; np_dev median 0.50.
- **Source**: 80% COCONUT tier and 20% training tier; 100% COCONUT members; 27% have a visible reference spectrum.
- **Class**: 80% share the truth's NPClassifier pathway, 60% its superclass and 53% its class.
- **All 66 decoys above the truth** in these 15 molecules: 97% same formula, median Tanimoto 0.33, 83% COCONUT tier, 15% training tier, 1.5% PubChem.

Miss rate by the truth's NPClassifier pathway (class2, np; tiny counts) [measured]:

| Pathway | Molecules | Missed |
| --- | ---: | ---: |
| Shikimates and phenylpropanoids | 14 | 43% |
| Amino acids and peptides | 6 | 50% |
| Polyketides | 6 | 33% |
| Alkaloids | 12 | 25% |
| Terpenoids | 5 | 20% |

np_dev (200, tuned-on) misses most among shikimates and phenylpropanoids (47%) and terpenoids (43%).

**What a replacement would have to do.** Nearly all misses are same-formula natural-product isomers from the same pathway that differ in where substituents sit or which ring carries them. Formula-level and molecule-level evidence cannot separate them, by construction. What can is evidence that checks each candidate against the spectrum:

- does a diagnostic ion or neutral loss imply a substructure this candidate has;
- do the fragments this candidate can form, at the energies and adducts acquired, explain the peaks;
- is the intensity pattern of those fragments likely for this candidate's bond types.

## Reading the evidence for Part 2

- F1 and F2 go to Part 2 as useless, F1 with the add-one caveat. Each replacement must beat its old family on NP-45 in add-one and remove-one on the laptop, with the fixed harness. Because of the joint result, it must also be compared with removing F1 and F2 together.
- With an NP-45 detectable effect of about 0.03 to 0.05, the laptop comparisons can confirm only a large gain. A smaller real gain will read "unclear". The larger-pool re-score asked for in the stopping rule is the second line of evidence. The development-sample natural products (np_dev, flagged as upper bounds) are the third.
- Two open issues touch these results and are not resolved here ([OPEN_ISSUES.md](../OPEN_ISSUES.md)): the shortage of clean natural products (item 2), and the two NIST-traced constants in F5 (item 1). This analysis adds a third finding the owner may want to record there: class-2 pools let candidate priors find E180 truths without spectra, and COCONUT membership is a negative label in training and a positive one in natural-product scoring.

## Part 2: replacement groups (2026-10-17)

One subagent per useless family, each briefed with Part 1's findings for its family. Each built a pair-level group in its own directory and handed back a report, which the main session checked and filed. Neither old family is deleted or retired. Every number below is [measured] on this machine at smoke scale (CPU, one seed, subsamples) unless marked; the laptop swap test ([LAPTOP.md](LAPTOP.md), steps 5 and 6) is the measurement the owner's stopping rule asks for.

| | F1 replacement `f1_qa_v2` (`ae_`, 4 columns) | F2 replacement `f2_qc_v2` (`cl_`, 5 columns) |
| --- | --- | --- |
| Idea | learnt bond-cleavage likelihood ratio: how often each bond type's fragments appear (absent, weak, strong) when the structure is right, against a same-formula wrong isomer on the same spectrum; conditioned on energy band and ion class | learnt fragment-ion model: P(an ion from this cut is observed) = chemistry-blind null × a chemistry odds ratio learnt by XGBoost; F2's loss and ion dictionary learnt instead of written |
| Within-pool AUC against same-formula decoys, np_dev (design) | `ae_llr` 0.782 | `cl_expl` 0.834, `cl_llr` 0.719 |
| Same, NP-45 (one look each) | `ae_llr` 0.807 | `cl_expl` 0.813, `cl_llr` 0.725 |
| Reference: `cf_sc_metfrag_d1` (best F3-cf column) | np_dev 0.804; NP-45 0.800 | |
| Add-one: base + NEW minus base + OLD, NP-45 | +0.334 (0.229 to 0.443) | +0.355 (0.251 to 0.464) |
| In place of the old family, next to everything else, NP-45 class2 | +0.009 (−0.046 to +0.064) vs full − F1 | +0.024 (−0.031 to +0.082) vs full − F2; class1_strict −0.034 (−0.078 to −0.001) |
| Joint (both families out, new in), np_dev | not run | −0.016 (−0.046 to +0.013) |
| Cost per pair | 3.5 to 3.9 ms | 5.1 to 6.3 ms |
| Laptop prerequisites | outcome tables from all of `train.parquet` (5 to 9 min [guess]) | six fold models plus one inference model, 120,000 structures (20 to 30 min [guess]) |
| Licences | RDKit, numpy, pandas, pyarrow; no external data or models | the same plus XGBoost (Apache-2.0) and scikit-learn (BSD-3); no external data or models |
| Report | [features/f1_qa_v2/REPORT.md](../features/f1_qa_v2/REPORT.md) | [features/f2_qc_v2/REPORT.md](../features/f2_qc_v2/REPORT.md) |

What this suggests for the laptop run [guess, from the smoke numbers]:

- **Add-one.** Both groups should pass by a wide margin. That is expected for any pair-level spectral family over 12 mass features, so it is a weak test.
- **Remove-one.** Both are likely to read "unclear". The smoke point estimates (+0.01 and +0.02) are below the 0.03 to 0.05 that 45 molecules can detect. Next to F3-cf and F5 the new groups add little, which is consistent with their within-pool rank correlations with F3-cf: 0.5 to 0.6 for `ae_`, 0.12 to 0.17 for `cl_llr` but 0.75 for `cl_expl`.
- **Joint test.** Neither group is molecule-level context. If the joint dependency of F1 and F2 is that context, removing both old families may still cost something; F2's one-seed joint check was negative.

Why F4's interface features (`pm_ev_`) were weak, measured by the F2 subagent: they record that a group is present, and in the misses the truth and its competitor carry the same groups. In the 72 np_dev misses the truth and its top competitor differ on any per-chemistry column in at most 6% of pairs.
