# F2 replacement (`f2_qc_v2`, columns `cl_`): status

Owner of this directory: the F2-replacement subagent (Part 2), started 2026-10-17. The main session files the final
report. Labels: **[measured]** = run on the session machine (i7-1165G7, 4 cores, 16 GB, no GPU; at most 2 processes)
on the data named in the line; **[guess]** = estimate, the line says what it rests on; **[official]** = competition
pages as recorded in `competition.md`.

## Design (2026-10-17)

Old F2 is 68 molecule-level columns, constant within every pool. The natural-product misses are same-formula isomers,
so a replacement must score each candidate against the spectrum. F2's chemistry is a dictionary of neutral losses and
diagnostic ions; each entry is the product of a specific bond cleavage with the charge on a specific side. The
replacement learns that dictionary instead of writing it.

- `events.py`: every depth-1 cleavage event of a candidate (one acyclic single bond, or a ring opening = two bonds of
  one cycle class; F3-cf's definition, its `cut_classes` imported), with 52 descriptors per event side: atoms at the
  cut on both sides (element, aromatic, ring size, degree, H, O/N neighbours, C=O, aromatic and carbonyl neighbours,
  sugar-ring atom, basic N), the second cut bond of ring openings, composition of both sides.
- `slots.py`: a slot = (side, hydrogen shift h with |h| <= bonds cut, optional water loss from a side with O-H,
  carrier). m/z as F3-cf computes it; observable when 50 <= m/z < precursor - 0.5; observed when an f01 peak is within
  10 ppm / 3 mDa.
- `model.py`: logit P(observed) = logit q + f. q = chemistry-blind logistic null (m/z, mass fraction, h, water loss,
  carrier, adduct, energy, instrument, local peak density excluding the slot's own +-0.5 Da). f = XGBoost (depth 8,
  150 rounds) on the chemistry, fitted on top of q. f is the log odds ratio the candidate's chemistry adds over the
  null; it does not read the spectrum, so it is computed once per candidate and adduct class.
- `compute.py`: per spectrum, slots merge into ions (noisy-OR of routes); features are averaged over used spectra.
- Leakage: one model per harness fold, fitted without every structure that is the truth of a query in that fold;
  each group is scored with its fold's model (both regimes). The prototype model on this machine saw none of the
  12,703 query truths. No feature reads tier, is_true, in_train, has_ref, source_lib, stratum or row order.

Why not F3-cf: F3-cf matches fragments by mass with MAGMa's fixed bond costs, so any isomer that can reach a peak's
mass by some cut (with up to two hydrogen shifts) gets credit. The model says which cut is plausible and which
expected ion is missing (example in the tests: quercitrin reaches kaempferol 3-O-glucoside's Y0 ion m/z 287.055 only
through an aryl C-O cut).
Why not F5 `pl_te_`: those tables tie a peak's m/z bin to whole-molecule MACCS/Morgan bits with no notion of which
bond broke or which side kept the charge.
Why not F4 `pm_ev_`: measured below, binary group presence does not separate same-pathway isomers.

## Measured so far

**Why F4's `pm_ev_` interface features are weak** (`diag_pmev.py`, class2 pools of np_dev (200, tuned-on) and e180
(10,000), run's feature chunks; 30 s) [measured]:

- The 20 per-chemistry columns vary between the truth and its same-formula decoys in 3-37 % of np_dev pools (0.1-17 %
  of e180 pools); isomer AUC 0.49-0.53 in both.
- In the 72 np_dev misses, truth and top competitor differ on any per-chemistry column in at most 6 % of pairs; the
  summaries `pm_ev_agree_total`/`agree_share` differ in 21 % and order them right in 60 % of those.
- So: coverage is not the main problem (the detectors fire); the evidence names a group that the truth and its
  same-pathway competitor both carry (both are glycosides, both have a methoxy). Binary group counts cannot say
  where the group sits or which bond produced the ion.
- For contrast, F3-cf's best columns differ in 72-81 % of the miss pairs but order them right only 40-46 % of the
  time: in the misses the decoy explains as many peaks as the truth.

**Model fit** (held out by structure, 10 % of sampled structures) [measured]:

| Sample | Kept slots | Observed share | Log loss null / chem | AUC null / chem | Time |
| --- | ---: | ---: | --- | --- | ---: |
| 12,000 structures, 22,479 spectra | 973,714 | 0.0219 | 0.0881 / 0.0674 | 0.862 / 0.934 | 105 s |
| 36,000 structures | 2,929,751 | 0.0218 | 0.0809 / 0.0604 | 0.873 / 0.942 | 293 s |

Model choice on the 12,000-structure table (held-out log loss, single-core prediction speed): XGBoost depth 8
0.0675 at 4.5 us/row; LightGBM 63 leaves 0.0679 at 15.8 us; LightGBM 31 leaves 0.0700 at 12.2 us; XGBoost depth 6
0.0701 at 3.7 us. Collision energy as a chemistry input: 0.0674 -> 0.0665, not worth a per-energy template.

**Within-pool signal on the design set** (class2 pools, np_dev 200 tuned-on + 300 e180 random, model of 12,000
structures; `proto_eval.py`, 2 processes, 222 s, 7.9 ms per pair) [measured]. auc_iso = mean over pools of
P(truth > same-formula decoy); miss_right = share of the 72 np_dev misses' (truth, top competitor) pairs ordered
correctly (ties excluded):

| Column | np_dev auc_iso | e180 auc_iso | np_dev miss_right (n) |
| --- | ---: | ---: | --- |
| cl_llr | 0.719 | 0.943 | 0.653 (72) |
| cl_llr_obs | 0.744 | 0.930 | 0.507 (67) |
| cl_expl | 0.834 | 0.983 | 0.522 (67) |
| cl_top_absent (lower better) | 0.663 | 0.788 | 0.619 (63) |
| cl_base_expl | 0.803 | 0.965 | 0.500 (56) |
| cf_sc_metfrag_d1 (F3-cf best) | 0.804 | 0.977 | 0.397 (58) |
| cf_exp_int_d1 | 0.778 | 0.956 | 0.462 (52) |
| pl_te_morgan_frag_llr (F5) | 0.767 | 0.820 | 0.507 (71) |
| pm_ev_agree_share (F4) | 0.705 | 0.653 | 0.600 (15) |

Within-pool rank correlation with F3-cf (np_dev): cl_llr 0.12-0.17, cl_expl 0.75. cl_llr carries information the
fragmentation family does not have. Instrument class assumed at inference (np_dev only): timsTOF (read) 0.719 /
0.653, other TOF 0.731 / 0.639, Orbitrap 0.713 / 0.597 for cl_llr; the recorded instrument is kept. 36,000 training
structures instead of 12,000: np_dev cl_llr 0.727, cl_expl 0.835 (little change).

**Indicative ranker check on the design subsample** (`addone_cl.py --n-e180 800 --arms addone,removeone,joint
--tag design`, run 2026-10-17 01:59-02:27; outputs `data/run_20261015/analysis/f2_qc_v2/addone_cl_design.{csv,json}`)
[measured, indicative]. Data: the run of 2026-10-15 (split 803a03803d, its feature chunks), np_dev (200, tuned-on:
my column choice above used their AUCs, so np_dev deltas are upper bounds) plus 800 random e180 molecules of folds 1-5
(rng 20261017); no `np` row. 1,000 molecules, 1,338 groups, 139,604 rows, both regimes. cl_ from the 36,000-structure
proto model (5 columns: cl_llr, cl_llr_obs, cl_expl, cl_top_absent, cl_base_expl). Harness cross-fitting, rows
shuffled inside groups, one seed (11), five folds, default XGBoost settings, CPU 2 threads. Runtime 1,654 s (cl_ for
797 molecules 346 s; chunk loading 17 s; seven experiments 1,285 s). Paired bootstrap over molecules (10,000), Holm
within (regime, panel):

| Comparison (class2) | np_dev Δ (95% CI) | Holm p | e180 subsample Δ (95% CI) |
| --- | --- | ---: | --- |
| base + CL − base | +0.298 (+0.251, +0.345) | 0.001 | +0.725 |
| base + CL − (base + F2) | +0.297 (+0.250, +0.345) | 0.001 | +0.726 (+0.705, +0.746) |
| base + F2 − base | +0.001 (−0.005, +0.008) | 0.69 | −0.000 |
| (full − F2 + CL) − (full − F2) | **+0.033 (+0.005, +0.061)** | 0.06 | +0.002 (−0.004, +0.008) |
| (full − F1 − F2 + CL) − (full − F1 − F2) | −0.016 (−0.046, +0.013) | 0.56 | −0.004 (−0.009, +0.002) |

MRR levels (np_dev, class2): full − F2 0.716, full − F2 + CL 0.748; full − F1 − F2 0.736, + CL 0.720. class1_strict
np_dev: remove-one leg +0.015 (−0.004, +0.036). Fits: every arm trained (best iterations 2-464; one base + F2 fold
stopped at 2 rounds). Reading: with one seed the two full-model legs disagree in sign; the per-molecule sd of the
remove-one difference is 0.20 on np_dev, so at n = 45 a real +0.03 would not be detectable (see below). The joint
leg's own baseline (full − F1 − F2, 0.736) beat full − F2 (0.716) in this seed, which says the seed-to-seed noise
of these single fits is about as large as the effects.

**Laptop builder smoke test** (2026-10-17 12:34-12:38; `laptop_build.py --n-structs 1500 --learn-workers 2
--threads 2 --workers 2 --limit-chunks 4`, then `--limit-chunks 6` with the models kept; models and parts written to
the session scratchpad, not to the run) [measured]:

- Step 1, models at toy scale: 1,500 structures, 2,791 spectra, 122,604 kept slots in 18 s; seven models (fold0 to
  fold5, all), 5 to 12 s each, 64 s in total; held-out log loss null / chem 0.077 / 0.060 for every fold; excluded
  truths per fold 1,839 (fold 0) and 2,172-2,173; main-process peak 1,213 MB; 7.1 MB of models.
- Step 2: 6 chunks, 20,498 rows = 17,148 distinct (molecule, candidate) pairs, 60.5 s wall on 2 workers,
  **6.25 CPU-ms per distinct pair**, worker peak 515 MB (886 MB before the template cache was bounded), main process
  1,025 MB, output 725 KB (121 KB per part). `verify`: all 6 parts match their chunks row for row (group_id,
  cand_key, order), columns group_id, cand_key + the 5 features, float32. No row is all-NaN. class1_strict rows equal
  their class2 twins exactly (3,516 rows).
- Extrapolation to the laptop [guess, from these rates and the 36,000-structure learn run]: main run 1.37 M distinct
  pairs x 6.25 ms = 2.4 CPU-hours, about 7 to 10 minutes on 20 workers, about 10 GB of worker memory in total, about
  58 MB of output. Step 1 at 120,000 structures: about 9.8 M slots (2.4 GB), slot generation about 5 minutes on 8
  processes, seven fits of 1 to 3 minutes each, 20 to 30 minutes in all, peak about 10 GB. Larger-pool run: if only
  the 245 natural-product molecules get about 500 extra PubChem decoys, about 150 k more pairs, 15 CPU-minutes; if
  every molecule does, about 6.4 M pairs, 11 CPU-hours, 35 to 50 minutes on 20 workers. Kaggle (4 cores): 400
  molecules x 2,000 candidates = 800 k pairs, about 85 CPU-minutes, about 21 minutes.

**Design frozen 2026-10-17 12:40, before any look at the 45:** columns `cl_llr`, `cl_llr_obs`, `cl_expl`,
`cl_top_absent`, `cl_base_expl` (compute.FEATURE_NAMES); model `model_proto36k/proto` (36,000 structures, no query
truth) for the prototype; laptop models at 120,000 structures per fold. Dropped on the design set: `cl_llr_abs`
(np_dev auc_iso 0.504; it is cl_llr - cl_llr_obs), `cl_llr_per_ion` (0.695, a rescaled cl_llr), `cl_expl_lr`
(0.773), `cl_n_ions` (0.554), `cl_llr_max` (0.718); they stay in CANDIDATE_NAMES.

## Looks at the 45 clean natural products (stratum `np`)

| # | Date | What was computed |
| --- | --- | --- |
| 1 | 2026-10-17, after the freeze above | Pre-registered: (a) `proto_eval.py --strata np` with the frozen model: auc_iso, auc_all, top1_iso of the 5 columns and comparison columns, miss_right on the 15 class2 misses; (b) `addone_cl.py --with-np --n-e180 300 --arms addone,removeone --tag np45`: base, base+F2, base+CL, full−F2, full−F2+CL, one seed (11), CPU 2 threads. Nothing is changed after it. |

**Look 1 results** [measured; class2 unless stated; model `model_proto36k/proto`; 2026-10-17 12:41-12:47]

(a) `proto_eval.py --strata np` (45 molecules, 4,534 pairs, 111 spectra, 30 s, 6.15 ms per pair):

| Column | auc_iso | auc_all | top1_iso | miss_right (n of 15) |
| --- | ---: | ---: | ---: | --- |
| cl_llr | 0.725 | 0.803 | 0.200 | 0.267 (15) |
| cl_llr_obs | 0.728 | 0.818 | 0.111 | 0.286 (14) |
| cl_expl | 0.813 | 0.887 | 0.200 | 0.357 (14) |
| cl_top_absent (lower better) | 0.711 | 0.779 | 0.067 | 0.727 (11) |
| cl_base_expl | 0.808 | 0.857 | 0.156 | 0.300 (10) |
| cf_sc_metfrag_d1 | 0.800 | 0.876 | 0.178 | 0.273 (11) |
| cf_exp_int_d1 | 0.761 | 0.840 | 0.133 | 0.200 (10) |
| pl_te_morgan_frag_llr | 0.794 | 0.901 | 0.133 | 0.429 (14) |
| pl_ana_prop_max | 0.928 | 0.932 | 0.533 | 0.643 (14) |

On the 45 the columns separate the truth from same-formula isomers about as well as on np_dev (cl_expl 0.813 against
0.834), but on the 15 misses only `cl_top_absent` orders truth over top competitor more often than not (8 of 11);
`cl_llr`, which did so in 65 % of the np_dev misses, does in 4 of 15.

(b) `addone_cl.py --with-np --n-e180 300 --arms addone,removeone --tag np45`: 545 molecules (45 np, 200 np_dev,
300 e180 of folds 1-5), 837 groups, 85,759 rows, seed 11, five folds, CPU 2 threads, 318 s; every fit trained
(best iterations 3-304):

| Comparison | NP-45 class2 Δ (95% CI), Holm p | np_dev class2 Δ | e180 class2 Δ | NP-45 class1_strict Δ |
| --- | --- | --- | --- | --- |
| base + CL − (base + F2) | **+0.355 (+0.251, +0.464), 0.001** | +0.315 | +0.748 | +0.355 |
| base + F2 − base | −0.003 (−0.016, +0.008), 0.81 | +0.005 | −0.001 | −0.003 |
| (full − F2 + CL) − (full − F2) | +0.024 (−0.031, +0.082), 0.81 | +0.019 (−0.006, +0.045) | +0.001 | −0.034 (−0.078, −0.001), 0.07 |

MRR levels, NP-45 class2: base 0.099, base + F2 0.096, base + CL 0.451; full − F2 0.788, full − F2 + CL 0.812.
Per-molecule sd of the remove-one difference on NP-45: 0.197 (one seed), so the 80 %-power detectable effect of this
single-seed check is (1.96 + 0.84) x 0.197 / sqrt(45) = 0.082; Part 1 measured 0.032 for F2's three-seed remove-one.

## Reading

- The add-one leg of the owner's rule is passed by a wide margin, as it must be for pair features against a family
  that is constant within pools: base + CL beats base + F2 by +0.355 on NP-45.
- The remove-one leg is unclear on 45 molecules. The point estimates in class2 are positive in all three panels
  (+0.024 NP-45, +0.019 / +0.033 np_dev in two subsamples, +0.001 / +0.002 e180), none survives Holm, and the
  class1_strict NP-45 estimate is negative (−0.034, Holm p 0.07). A gain of +0.02 to +0.03 is below what 45 molecules
  can detect (0.03 with three seeds, 0.08 with one).
- The joint leg (full − F1 − F2 + CL against full − F1 − F2) was −0.016 on np_dev in the design run, one seed, with a
  baseline that itself beat full − F2. Pair-level cl_ cannot supply the molecule-level context F1 and F2 shared.

## Open

- Laptop: `laptop_build.py --work data\experiments\main --workers 20` (models at 120,000 structures per fold, then the
  parts), then the main session's swap test. Nothing at full scale has been run.
- Not measured: SHAP; three-seed GPU results; the larger-pool re-score; models at 120,000 structures (only 12,000 and
  36,000 here; held-out log loss 0.0674 -> 0.0604, np_dev auc_iso barely moved).
- Risks: instrument mix of the learning sample (51 % Orbitrap/FT, 32 % timsTOF, mostly Enveda-180); fold-level
  exclusion is a superset of the harness's per-group rule and differs from test time, where the 'all' model has seen
  every library structure; the class1_strict NP-45 estimate is negative in the one look.
- The joint F1 + F2 question is for the main session: cl_ is pair-level and does not restore molecule-level context.

## Licences and provenance (checked 2026-10-17)

- Code: own. Event definition and `cut_classes` from F3-cf (this repository). XGBoost 3.2.0 (Apache-2.0), scikit-learn
  1.9.1 LogisticRegression (BSD-3-Clause), RDKit 2026.03.3 (BSD-3-Clause), numpy, pandas, pyarrow (BSD / Apache-2.0).
  LightGBM (MIT) was used only to compare models and is not a dependency.
- Data: train.parquet only (competition data, CC BY-NC 4.0, read in place, nothing derived is committed; models and
  slot tables live under the git-ignored data/ folder). No external spectra, no NIST data or NIST-trained model, no
  pretrained MS model. Methods taken as ideas: MAGMa / ms-pred depth-1 events via F3-cf; Bernoulli peak-match
  likelihood ratios in the spirit of proteomics scoring (no code).
