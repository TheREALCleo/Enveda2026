# F2 replacement (`f2_qc_v2`, columns `cl_`): report

This is the hand-back report of the F2-replacement subagent, 2026-10-17, filed by the main session. The subagent's running log, with every command, runtime and the look log, is [STATUS.md](STATUS.md). Its proposed ledger rows are in [ledger_rows.csv](ledger_rows.csv); they are not in `features/LEDGER.csv`, because the harness treats every row there that is not `interface` or `dropped` as a ranker column.

**Checked by the main session, 2026-10-17 [measured]:**

- `python -m pytest features/f2_qc_v2 -q`: 22 passed.
- The builder rebuilt at toy scale (1,500 training structures, chunks 0 and 1 of the run): 74 s, 5.08 CPU ms per distinct pair, worker peak 437 MB.
  - Parts match their chunks row for row.
  - Five float32 columns, no NaN.
  - class1_strict rows equal their class2 twins.
- Toy integration test: both groups' real builders, then `experiments/analysis/swap_test.py`, on the toy run end to end: 73 s, every experiment trained. The toy numbers are not results.

## Bottom line

- **The family.** Five pair-level columns that check each candidate's bond cleavages against the spectrum, with a learnt model of which cleavages are plausible. F2's chemistry was a hand-written dictionary of neutral losses and diagnostic ions. Each entry is one bond cleavage with the charge on one side, so the replacement learns that dictionary from the training library.
- **Add-one: a wide pass.** On NP-45, base + CL minus base + F2 is +0.355 (95% CI +0.251 to +0.464, Holm p 0.001) [measured, smoke: CPU, seed 11, 545 molecules].
- **Remove-one: unclear.**
  - (full − F2 + CL) − (full − F2) is +0.024 in class2 (CI −0.031 to +0.082, Holm p 0.81).
  - It is −0.034 in class1_strict (CI −0.078 to −0.001, Holm p 0.07), which is a risk to watch.
  - On np_dev, the design set, it was +0.033 (+0.005 to +0.061).
  - The subagent reads the real class2 gain as about +0.02 to +0.03 [guess], below what 45 molecules can detect, so it expects "unclear" on the laptop.
- **The joint leg is negative so far.** (full − F1 − F2 + CL) − (full − F1 − F2) is −0.016 on np_dev, from one seed. Pair-level columns may not restore the molecule-level context F1 and F2 shared.

## How it works

- **Events** (`events.py`): every depth-1 event of a candidate (one acyclic single bond or a ring opening), as F3-cf defines it; `cut_classes` is imported. Each side of an event gets 52 descriptors: the atoms at the cut on both sides, the second bond of a ring opening, and the composition of both sides.
- **Slots** (`slots.py`): one side, a hydrogen shift (|h| ≤ bonds cut), an optional water loss and a carrier. A slot is observed when an f01 peak lies within 10 ppm / 3 mDa.
- **Model** (`model.py`): logit P(observed) = logit q + f.
  - q is a chemistry-blind logistic null over m/z, mass fraction, h, water loss, carrier, adduct, energy, instrument and local peak density.
  - f is XGBoost (depth 8, 150 rounds) on the chemistry, fitted on top of q.
  - f is the log odds ratio that the bond chemistry adds. It does not read the spectrum, so it is computed once per candidate and adduct class.
- **Example** (from the tests): quercitrin can reach kaempferol 3-O-glucoside's Y0 ion (m/z 287.055) only through an aryl C–O cut; the glucoside reaches it through the O–C(anomeric) bond. F3-cf credits both equally; this model does not.
- **Leakage.** One model per harness fold, fitted without every structure that is the truth of a query in that fold. Each group is scored with its fold's model, in both regimes. Nothing reads tier, is_true, in_train, has_ref, source_lib, stratum or row order.
  - At test time, the `all` model has seen every library structure. Fold-level exclusion is a superset of the harness's per-group rule.
  - Training-tier decoys are in-sample for their fold's model, as training structures are at test time. That keeps the evaluation consistent with the test (main-session review).

| Column | Definition | Addresses |
| --- | --- | --- |
| `cl_llr` | Σ over the candidate's ions of [y ln(P/Q) + (1 − y) ln((1 − P)/(1 − Q))] | which cleavages are plausible and which expected ions are missing; within-pool rank correlation with F3-cf only 0.12–0.17 |
| `cl_llr_obs` | the observed part only | support from plausible cleavages |
| `cl_expl` | Σ √I · B_k / Σ √I, where B_k is the best P among the candidate's ions matching peak k | plausibility-weighted explained intensity |
| `cl_top_absent` | the largest P among unobserved ions; lower is better | the strongest expected ion that is absent |
| `cl_base_expl` | the mean B_k over the three strongest peaks | the closest analogue of a diagnostic ion |

- **Within-pool variance share** on design rows: 0.54–0.82; old F2 was 0.
- **NaN**: 0.01% of rows.
- **Cost**: 6.15–6.25 CPU ms per distinct (molecule, candidate) [measured].

## Why F4's `pm_ev_` interface features are weak

Measured with `diag_pmev.py` on np_dev and E180 class2 pools [measured]:

- The 20 per-chemistry columns vary between the truth and its same-formula isomers in only 3–37% of np_dev pools, with isomer AUC 0.49–0.53.
- In the 72 np_dev misses, the truth and its top competitor differ on any per-chemistry column in at most 6% of pairs.
- The cause: the evidence names a group that both same-pathway isomers carry (both are glycosides, both have a methoxy). Binary group counts cannot say where the group sits or which bond broke.
- For contrast, F3-cf's best columns differ in 72–81% of miss pairs but order them correctly only 40–46% of the time, because the decoy explains as many peaks as the truth.

## Measured numbers (session machine, at most 2 processes)

**Model fit**, held out by structure; both samples exclude all 12,703 query truths:

| Training sample | Kept slots | Log loss null / chem | AUC null / chem | Time |
| --- | ---: | --- | --- | ---: |
| 12,000 structures | 974k | 0.0881 / 0.0674 | 0.862 / 0.934 | 105 s |
| 36,000 structures | 2.93M | 0.0809 / 0.0604 | 0.873 / 0.942 | 293 s |

XGBoost was chosen over LightGBM at similar log loss: 4.5 against 15.8 µs per row.

**Design-set within-pool signal** (np_dev 200 plus 300 E180, class2, 12,000-structure model):

| Column | np_dev auc_iso | E180 auc_iso | np_dev misses ordered right |
| --- | ---: | ---: | ---: |
| `cl_expl` | 0.834 | 0.983 | 52% |
| `cl_llr` | 0.719 | 0.943 | 65% |
| `cf_sc_metfrag_d1` (F3-cf best) | 0.804 | 0.977 | 40% |

**Design ranker check** (`addone_cl.py`; np_dev plus 800 E180, 1,000 molecules, 139,604 rows; harness cross-fitting with rows shuffled; seed 11; CPU, 2 threads; 1,654 s):

| Comparison | np_dev class2 Δ (95% CI), Holm p | E180 |
| --- | --- | --- |
| base + CL − (base + F2) | +0.297 | +0.726 |
| (full − F2 + CL) − (full − F2) | +0.033 (+0.005, +0.061), 0.06 | +0.002 |
| (full − F1 − F2 + CL) − (full − F1 − F2) | −0.016 (−0.046, +0.013) | |

**The one look at NP-45.** The design was frozen at 12:40 local before the look: the five columns and the 36,000-structure model.

- **Within-pool signal** (30 s):
  - auc_iso: `cl_expl` 0.813, `cl_base_expl` 0.808, `cl_llr` 0.725, `cl_top_absent` 0.711; `cf_sc_metfrag_d1` 0.800.
  - On the 15 misses, only `cl_top_absent` orders the truth above its top competitor more often than not (8 of 11). `cl_llr` does so in 4 of 15, against 65% on np_dev.
- **Indicative add-one and remove-one** (545 molecules: 45 np + 200 np_dev + 300 E180; 85,759 rows; seed 11; 318 s):

| Comparison | NP-45 class2 Δ (95% CI), Holm p | np_dev class2 Δ | NP-45 class1_strict Δ |
| --- | --- | --- | --- |
| base + CL − (base + F2) | +0.355 (+0.251, +0.464), 0.001 | +0.315 | +0.355 |
| base + F2 − base | −0.003 | +0.005 | −0.003 |
| (full − F2 + CL) − (full − F2) | +0.024 (−0.031, +0.082), 0.81 | +0.019 | −0.034 (−0.078, −0.001), 0.07 |

The per-molecule standard deviation on NP-45 is 0.197, so this single-seed check can detect about 0.082. Part 1 measured 0.032 for F2's three-seed remove-one.

## Laptop commands

```powershell
& $py -I features\f2_qc_v2\laptop_build.py --work data\experiments\main --workers 20
& $py -I features\f2_qc_v2\laptop_build.py --work data\experiments\largepool --workers 20 --models data\experiments\main\extra\f2_qc_v2_models
```

- **Step 1: models.** Fits one model per harness fold, leaving out every truth of that fold, plus an `all` model for Kaggle, on 120,000 structures. Resumable per model. 20–30 min, about 10 GB peak [guess].
- **Step 2: features.** Writes `<work>/extra/f2_qc_v2/part-XXXXXX.parquet` row for row with each chunk, then verifies every part. Resumable; prints rate and time left.
  - Main run: 1.37 M distinct pairs, about 2.4 CPU-hours, so 7–10 min on 20 workers; about 0.5 GB per worker; about 58 MB of output [guess].
  - Larger pools for the 245 natural products: about 15 CPU-minutes [guess]. They reuse the main run's fold models, which is valid because `large_pool_prep.py` copies the main split.
- **Kaggle.** 400 molecules × 2,000 candidates: about 21 min on 4 cores [guess].

## Licences and provenance

- **Code**: the subagent's own; the event definition and `cut_classes` come from F3-cf.
- **Dependencies**: XGBoost 3.2.0 (Apache-2.0), scikit-learn (BSD-3-Clause), RDKit 2026.03.3 (BSD-3-Clause), numpy, pandas, pyarrow. LightGBM (MIT) was used only for the model comparison.
- **Data**: `train.parquet` only, which is competition data under CC BY-NC 4.0. Models and slot tables stay in git-ignored `data/`.
- **Excluded**: no external data, no NIST material, no pretrained MS model.

## Risks and open questions

- **Joint F1 + F2 test.** Negative so far, from one seed. Keeping a few molecule-level context columns may be needed; that is the owner's decision after the swap test.
- **Instrument mix.** The learning sample is 51% Orbitrap/FT and 32% timsTOF, the timsTOF part mostly Enveda-180. Natural-product chemistry on timsTOF is extrapolated.
- **class1_strict sign.** The class1_strict remove-one estimate is negative on NP-45.
- **Not run here**: SHAP, three-seed GPU results, the 120,000-structure models, and the larger-pool re-score.
- **Not ranker features**: `addone_cl.py` and `proto_eval.py` are diagnostic tools, and `CANDIDATE_NAMES` keeps five dropped diagnostic columns that are not ranker features.
