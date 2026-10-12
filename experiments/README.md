# Experiment harness

Tests whether the engineered features in `features/` improve molecule-level MRR@25, in sets, on held-out molecules. Written on 2026-10-11 by the harness agent; this runbook is its hand-back text, filed by the orchestrator.

Run every stage as `python -m experiments <stage>`. Each stage has `--help`, and every setting is documented in `experiments/default.yaml`. To override settings, pass the same `--config my.yaml` to every stage. Outputs go to `data/experiments/main/`, which git ignores.

**What was and was not run.** On the development machine (4 cores, 16 GB, no NVIDIA GPU): 400 tests pass, and `smoke` runs every stage end to end at toy scale and passes its nine checks in about four minutes. Nothing was run at full scale and nothing was trained on a GPU. Every time, disk and memory figure for the laptop below is an estimate scaled from toy runs; each stage prints its real rate and time left.

## What to copy to the training laptop

`data/fe_sample` is not needed: the 400 development-sample keys are re-derived from `train.parquet`.

| What | Size | Where |
| --- | ---: | --- |
| The repository (`features/`, `experiments/`, `data-manifest.json`, the `.md` files) | a few MB | anywhere; keep it private |
| `train.parquet` | 3,033,286,496 bytes | `<repo>\data\raw\` or `ENVEDA_RAW_DIR` |
| `test.parquet`, `sample_submission.csv` (optional; `doctor` warns if absent) | 4.8 MB, 44 kB | same |
| `CID-SMILES.gz`, `CID-Mass.gz`, `source_manifest.json` | 1,486,837,335 and 1,391,793,064 bytes | `<repo>\data\pubchem\` or `ENVEDA_PUBCHEM_DIR` |
| `coconut_csv-09-2026.zip`, `source_manifest.json` | 247,982,286 bytes | `<repo>\data\coconut\` or `ENVEDA_COCONUT_DIR` |

Free disk needed besides the 6.2 GB of inputs: about 12 GB for the candidate index and about 9 GB of outputs.

## Environment

Python 3.11. Install the full `xgboost` wheel on the laptop, not `xgboost-cpu`, and never both. RDKit must report 2026.03.3 (PyPI names it 2026.3.3).

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install numpy==2.3.3 pandas==2.3.3 pyarrow==25.0.1 scipy==1.16.2 rdkit==2026.3.3 scikit-learn==1.9.1 lightgbm==4.7.0 xgboost==3.2.0 PyYAML==6.0.3 psutil==7.1.0 pytest==8.4.2 tqdm==4.70.1 joblib==1.6.0
$py = ".venv\Scripts\python.exe"
```

Licences of the model libraries: XGBoost Apache-2.0, LightGBM MIT, scikit-learn BSD-3-Clause.

## Commands, in order

| # | Command | Produces | Time (estimate) | Disk; memory (estimate) |
| --- | --- | --- | --- | --- |
| 0 | `& $py -m pytest features experiments -q` | the test suite | about 20 s | |
| 1 | `& $py -m experiments smoke` | a toy run of everything in `data\experiments\smoke`; must end `ALL PASSED` | 4 min measured on the development machine | 0.3 GB |
| 2 | `& $py -m experiments doctor` | `env.json`; every line should be OK, including "GPU training" | 1 min | |
| 3 | `& $py -m experiments keys` | `keys\train_keys.parquet`: key, canonical tautomer, scaffold for 277,566 SMILES | 2 to 3 min on 23 workers | 30 MB; 0.2 GB per worker |
| 4 | `& $py -m experiments split` | `split\`: about 12,700 pseudo-molecules, folds, `queries.parquet`. The 400 development-sample molecules sit in folds 1 to 5 under the strata `np_dev` and `e180_dev`; none is in the holdout. | 2 to 3 min | 0.5 GB; 3 GB |
| 5 | `& $py -m experiments pools` | `data\experiments\cand_db\` (PubChem and COCONUT index) and `pools\pools.parquet` (about 1.4 M candidate rows) | 20 to 30 min: the index takes 10 to 15 min on one core and is not resumable | 12 GB index; 8 GB while indexing |
| 6 | `& $py -m experiments library` | `library\store\` (memory-mapped F5 library), `priors.pkl` | 20 min: the build takes 14 min on one core and is not resumable | 5.5 GB; peak 13 GB |
| 7 | `& $py -m experiments features` | `features\chunks\`: about 1.65 M pair rows by 426 features, both regimes; resumable per chunk | 1 to 1.5 h on 17 to 20 workers | 1.5 GB; 0.5 to 1 GB private per worker plus 5.5 GB shared |
| 8 | `& $py -m experiments train` | `models\full-xgb\`: 25 fits (5 folds by 5 seeds), out-of-fold scores for the clean molecules and, apart, for the development sample | 10 to 25 min on the GPU (a guess; nothing measured) | about 1 GB on the card |
| 9 | `& $py -m experiments train --model lgb`, then `--model hgb` | the two cross-check models | 30 to 75 min and 30 to 50 min on the CPU (guesses) | |
| 10 | `& $py -m experiments evaluate` | `eval\`: MRR@25 by regime and stratum with intervals (clean strata and `all`, then `np_dev` and `e180_dev`, flagged), model comparisons, class blends; `experiments.csv` | 1 to 2 min | |
| 10a | optional: `& $py -m experiments train --dev-sample train_only --name full-xgb-trainonly`, then `evaluate --compare full-xgb-trainonly full-xgb` | the clean numbers as `train_only` gives them, and their paired difference from the default; nothing is rebuilt | as step 8 | |
| 11 | `& $py -m experiments ablate --plan` | fit counts, short timed fits on the real matrix, projected total time | 2 to 5 min | |
| 12 | `& $py -m experiments ablate --quick` | a first look: 24 experiments, 48 fits | see `--plan --quick` | |
| 13 | `& $py -m experiments ablate` | `ablate\xgb\{add_one,leave_one_out,cumulative,views}.csv`: 44 experiments, 660 fits | 4 to 11 h (a guess; `--plan` measures it) | |
| 14 | `& $py -m experiments ablate --model lgb --sets families --protocols add_one leave_one_out` | an independent check of the family verdicts | see `--plan --model lgb` | |
| 15 | `& $py -m experiments report` | `report\report.html` and every table as CSV | seconds | |
| 16 | once, when every choice is frozen: `train --final`, `evaluate --final --exp full-xgb`, `report` | final-holdout scores; each use is logged in `holdout_log.json` | as step 8 | |

- If `doctor` says GPU training is not available it prints the reason. Training then uses the CPU histogram trainer on 24 threads: the same model, far slower. In that case run `ablate --quick` and use `--model lgb` for the rest.
- `ablate --sets families cross groups` adds the 44 ledger groups: 130 experiments, 1,950 fits. `ablate --list-sets` prints all 61 sets.
- In `add_one`, the two molecule-level families are a negative control. They cannot rank candidates alone, so a clear gain there would mean a leak.

## The ranker

Primary: XGBoost LambdaMART (`rank:ndcg`, top-25 pair method, early stopping on MAP@25, which equals MRR@25 when one candidate is relevant), trained on the GPU behind a tiny-model probe with a fallback to all CPU cores. Cross-checks behind the same interface: LightGBM lambdarank and scikit-learn `HistGradientBoosting` (pointwise), both on the CPU.

Why this choice: boosted trees over engineered columns are what every public pipeline at 0.40 and above uses in this competition (four LightGBM boosters over 160 features; `HistGradientBoosting` classifiers in the second engine; one notebook's XGBoost LambdaRank truncated at 25), as recorded in the earlier research notes, and XGBoost is the one with a CUDA trainer in its Windows wheel. The settings (`train.xgb`: depth 6, eta 0.05, up to 2,000 rounds, stop after 100) are untuned defaults.

## How the harness handles "Before the expensive runs" in `features/LEDGER.md`

| # | Item | Where |
| --- | --- | --- |
| 1 | Pools need structures without reference spectra | `pools.py`, `candidates.py`: three tiers per pool (training, COCONUT, PubChem). In the two toy runs 67% and 72% of decoys had no reference spectrum. `pool_stats.parquet` records `n_with_reference_spectra`; feature rows carry `has_ref` and `n_ref_visible`. |
| 2 | Set `exclude` for every training row | `features.py`: `exclusion()` has no unexcluded regime, and `check_groups` refuses a chunk whose truth rows are visible where they should not be. `priors.py` applies the class-2 exclusion to the F3 prior tables too. |
| 3 | Electron-mass offset decided from the spectra | `features.decide_electron_offset`: measured once from all query spectra without labels, printed, passed to every `build_all` call, stored in `features/meta.json`. `features.electron_offset` overrides it. |
| 4 | Rebuild the count tables on the full training file | `keys.py` and `library.py`: the F5 library over all of `train.parquet` and the F3 prior tables over all structures, saved once and memory-mapped by workers. |
| 5 | Trust the natural-product numbers | Strata in every table of `evaluate`, `ablate` and `report`: `np`, `e180_xref`, `e180`, and the flagged `np_dev` and `e180_dev`; `train.stratum_weight` tests the Enveda-180 dominance. |
| 6 | Matching settings were tuned on the sample | `split.py`: see "The development sample" below. |
| 7 | Tolerance | `tolerance:` in the config goes to `build_all`. A changed value changes the plan id, and `features` then asks for `--fresh`. |
| 8 | Merged spectra | Left to the families, as designed. `split` records `n_merged_spectra` and `merged_only` per molecule. |
| 9 | Rare chemistry validated on other instruments only | Nothing to build. Ablation rows for sets containing `pm_ev_` columns carry a caveat. |
| 10 | Tautomer form | `chem.representation: canonical` (default): candidates, library descriptors and prior tables all use the metric's canonical tautomer. `stored` keeps each source's SMILES. |
| 11 | Ablate the seven priors as one group | Set `x:priors` in `sets.py`; it is in `add_one` and `leave_one_out` by default. |
| 12 | F4 evidence weights are measured constants | Not refitted per fold; caveat column in the ablation tables. |

Two things the harness found that the ledger did not know:

- **F3's prior tables leak in class-2 rows if used directly.** Decoys count the true structure in their neighbour statistics and the truth does not count itself. `experiments/priors.py` hides the truth's row, tested equal to tables built without it. Anyone calling `PriorTables.features` outside the harness must do the same.
- **Mixed SMILES conventions across candidate sources can mark the truth.** Training structures, COCONUT and PubChem draw the same molecule differently, so every candidate is written as the metric's canonical tautomer. One in 2,000 canonical SMILES re-keys differently, so identity stays the key of the original string.

## Decisions you may want to overrule

1. **Pool policy** (`pools.*`): the truth, plus up to 30 training, 30 COCONUT and 60 PubChem structures within 10 ppm of the mass estimated from the spectra. Sampling is uniform and never uses the true formula, so formula-share features stay honest. Pools are samples, so `mrr25` is easier than a full mass window: in the first 2% of PubChem alone the median window held 195 distinct structures. `mrr25_window_est` extrapolates with the sampling weights and is an estimate.
2. **Canonical tautomer for every candidate.** It removes "drawn the way training draws it" as a tell, but the features were audited on stored SMILES and the two forms were not compared.
3. **Query set** (`queries.*`): 10,000 random Enveda-180 structures, all 2,258 with spectra in another library, and all usable natural products. Spectra per molecule are drawn from a fixed distribution with median 3. Feature time grows linearly with molecules.
4. **Regime mix**: class 2 for every molecule, class-1 strict only where the truth has another source, equal group weights. Two side effects:
   - About 98% of training molecules are Enveda-180 chemistry, so candidate descriptors learn that prior.
   - Class-1 strict rows teach that a candidate whose only references are Enveda-180 spectra is not the answer. That holds at test time only if no hidden molecule is in Enveda-180, which is a participant's claim that could not be found at its source.
5. **Cross-fitting**: 5 folds, early stopping on the clean molecules of the next fold and never on the scored one. Training rows whose candidate is a held-out truth are dropped (`train.drop_heldout_candidates`).
6. **Verdict rule** (`evaluate.*`): the interval excludes zero, the effect is at least 0.005, and it exceeds twice the seed spread; no verdict under 30 molecules.
7. **Decoy filters**: net-charged, multi-component and isotope-labelled records, and elements outside C H N O P S F Cl Br I B Si Se, are dropped (counts in each index's `meta.json`). The truth is exempt.
8. **F4 evidence weights** were measured on a carrier set that includes all natural-product structures. The harness does not exclude them, since that would leave no natural-product panel, so `pm_ev_` results on natural products are slightly optimistic.
9. **Class 3** (structures in no database) scores zero here by construction; `evaluate` shows how the score blends at assumed class-1 shares of 10, 25 and 40 percent.

## The development sample

Training has 250 timsTOF natural-product structures. 245 are usable as queries, and 200 of those are in the 400-molecule development sample (200 natural products, 200 Enveda-180) that the feature families used to choose matching settings and prune features. No model was ever fitted to those molecules, but the features have seen their answers in diagnostics. Only 45 usable natural-product structures are outside it.

`split.dev_sample` decides how the 400 are treated. They always carry their own strata, `np_dev` and `e180_dev`.

- `score_flagged` (default): they are dealt into the cross-validation folds like every other molecule, one fold per metric key, and scored out of fold. They are reported only as `np_dev` and `e180_dev`, after the clean strata, and are never part of `np`, `e180`, `e180_xref` or `all`.
- `train_only`: fold -1. Every model trains on them and none scores them.

**Reading the `_dev` rows.** A gain seen only there is an upper bound, because the features were tuned on those molecules. No gain even there is good evidence that a set does not help. Their verdicts say so ("gain on tuned-on molecules: upper bound", "no gain even on tuned-on molecules") and never read "helps". Every CSV has a `stratum_note` column with the reason on those rows, and the report tints them.

**What the default does to the clean numbers.**

- Early stopping never reads a development-sample molecule. Each fit stops on the clean molecules of the next fold, the same rows in both modes.
- The final holdout never holds one, and the final-holdout fits are identical in both modes.
- A cross-validated clean number does differ between the modes. Under `score_flagged` its model has not trained on the development-sample molecules of the scored fold: one fifth of them (80 of 400, 40 of them natural products), plus the decoy rows whose candidate is one of their structures. A clean `np` number therefore comes from about 187 natural-product training molecules where `train_only` has about 227. That is less training data, not contamination; its size at full scale is not measured. On a toy run with tiny models the class-2 `np` number was 0.09 lower under the default, which is a warning and not an estimate.
- To measure it, or to get the `train_only` numbers without rebuilding, run step 10a. A table built with `train_only` cannot be scored later without rerunning `split` and `features --fresh`.

**The holdout has no natural products** by default (`split.holdout_fraction.np: 0.0`). With 45 clean structures a holdout share would be about 7 molecules and would cost the cross-validation a sixth of its power. All 45 are cross-validated, and the holdout (Enveda-180 only) cannot confirm a natural-product claim.

With `split.group_by: scaffold`, a development-sample molecule takes the fold of its scaffold; one whose scaffold fell into the holdout stays train-only.
