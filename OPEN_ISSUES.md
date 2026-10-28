# Open issues

Decisions the owner has deliberately left open. Each entry says what the issue is, where it lives in the code, what the options are, and what would close it. Do not resolve one of these in passing: ask the owner first, then record the decision here with its date.

Opened 2026-10-12.

## 1. Two constants in the library features trace to NIST-related work

**Status:** open. The owner chose on 2026-10-12 to keep it open.

**Why it matters.** The hosts have ruled that NIST spectra, and any model or dataset trained on or derived from them, disqualify a solution ([competition.md](competition.md#host-clarification-read-on-2026-10-08)). No NIST spectrum, library or model is used anywhere in this repository. Two published constants and one quoted statistic do trace back to work that used NIST material, and whether that counts is a judgement the owner or the hosts must make.

| Item | Where | Origin |
| --- | --- | --- |
| The 1.6 Da precursor guard: peaks at or above precursor m/z minus 1.6 Da are not treated as fragments | `PRECURSOR_GUARD_DA` in [features/f5_pl/similarity.py](features/f5_pl/similarity.py); it affects every `pl_` feature that compares spectra | `ms_entropy` and Li and Fiehn 2023, who say they took the value from the settings of the NIST MS Search 3.0 software |
| The weighting in entropy similarity: intensity to the power 0.25 + 0.25 S when the spectral entropy S is below 3 | `entropy_weight` in the same file; it affects the `pl_` features built on the weighted kernel (names containing `entw`) and the margins and votes derived from them | Li et al. 2021, who chose the constants on a benchmark that included NIST20. Enveda's own TIMS-Bench uses the same similarity |
| A rationale that quotes "about 15% false discoveries at a 0.9 threshold" | text in [features/f5_pl/specs.py](features/f5_pl/specs.py) | A figure Li et al. 2021 measured on NIST20. It is text only; nothing computes from it |

The sourcing check behind this table is in [features/LOOSE_ENDS.md](features/LOOSE_ENDS.md), under "Licence flags for the owner".

**Options.**

1. Keep both as they are, on the reading that a published constant is not a dataset or a model.
2. Replace the guard with a value chosen on our own data. The fragmentation family already uses 0.5 Da for the same purpose.
3. Replace the weighted kernel with the unweighted entropy similarity, which exists in the library family as dropped columns, or refit the two weighting constants on `train.parquet`.
4. Ask the hosts on the competition forum. Posting is the owner's call; no agent posts.

**What closing it takes.** A decision. For options 2 and 3: change the constants, rerun `python -m pytest features experiments -q`, rebuild the sample matrices with `python -m features.tools.build_features` in both regimes, rerun `python -m features.tools.audit`, and note the change in [features/LEDGER.md](features/LEDGER.md) and in the library family's report. The library family's verified numbers would all move.

## 2. Few clean natural-product molecules are left for validation

**Status:** open. The owner chose on 2026-10-12 to keep it open. On 2026-10-28 the owner chose option 3: measure the difference first. The measurement is part of step 2 in [experiments/LAPTOP.md](experiments/LAPTOP.md); the mode decision waits for its result.

**Why it matters.** The hidden test is natural-product-like. Training has 250 timsTOF natural-product structures, 245 of them usable as queries, and 200 of those are in the 400-molecule development sample that the feature families used to choose matching settings and prune features. Only 45 usable natural-product structures have never been looked at. With 45 molecules most natural-product comparisons cannot reach a verdict.

**What the harness does today.** `split.dev_sample: score_flagged` in [experiments/default.yaml](experiments/default.yaml) is the default. The 400 development-sample molecules are cross-validated like the others but reported only in their own strata, `np_dev` and `e180_dev`, never mixed into the clean results. A gain seen only there is an upper bound; no gain even there is good evidence that a feature set does not help. [experiments/README.md](experiments/README.md), section "The development sample", has the details.

**The cost of that default.** A clean natural-product number then comes from models trained on about 187 natural-product molecules, where `train_only` would train on about 227. That is less training data, not contamination, and early stopping never reads a development-sample molecule. Its size at full scale is not measured. On a toy run with tiny models the class-2 natural-product number was 0.09 lower under the default; treat that as a warning, not an estimate.

**Related limits that share the cause.**

- The final holdout holds no natural products by default, so it cannot confirm a natural-product claim.
- The evidence-map weights in the consistency family were measured on a carrier set that includes every natural-product structure, so `pm_ev_` results on natural products are slightly optimistic.
- Class-1 strict training rows teach the ranker that a candidate whose only references are Enveda-180 spectra is not the answer. That holds at test time only if no hidden molecule is in Enveda-180, which rests on a participant's claim that could not be found at its source.

**Options.**

1. Keep `score_flagged` and read the `_dev` rows as upper bounds.
2. Switch to `train_only` and accept that most natural-product rows will read "unclear".
3. Measure the difference first: after `train`, run step 10a of the runbook (`train --dev-sample train_only --name full-xgb-trainonly`, then `evaluate --compare full-xgb-trainonly full-xgb`). It trains 25 more fits and rebuilds nothing.
4. Find more clean timsTOF natural-product queries. [external-data.md](external-data.md) lists the external spectra held locally; none has been evaluated for this purpose.

**What closing it takes.** A full-scale run on the training laptop through step 10a, then a decision on the mode, recorded here with the measured difference.
