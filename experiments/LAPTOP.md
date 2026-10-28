# Laptop runbook: feature-group replacement (branch `feat/feature-group-replacement`)

What to run on the training laptop after [ANALYSIS.md](ANALYSIS.md), in order. Every script is resumable: rerun the same command after an interruption.

## Before you start

**Time and disk.** Times marked [guess] are scaled from the 2026-10-15 run's own stage times; every script prints its real rate and time left.

**Paths.** Everything runs from the repository root with the laptop's environment (`$py = ".venv\Scripts\python.exe"`, see [README.md](README.md)). `data\experiments\main` is the 2026-10-15 run's work directory. If it lives elsewhere, set `$main` accordingly.

**Isolated mode.** Use `-I` for the analysis scripts as written. They put the repository root on the import path themselves.

```powershell
$py = ".venv\Scripts\python.exe"
$main = "data\experiments\main"
```

## Steps

| # | What | Command | Time | Peak memory; disk |
| --- | --- | --- | --- | --- |
| 0 | Tests on the laptop | `& $py -m pytest experiments features -q` | 30 s [measured on the session machine: 403 passed in 28 s] | |
| 1 | Keep the 2026-10-15 models, made with the truth-first row order, out of the way | see [Step 1](#step-1) | seconds | |
| 2 | Rerun the full model, evaluation and ablation on the fixed harness, then apply the pre-registered rule | see [Step 2](#step-2) | 5 to 8 h [guess] | as the 2026-10-15 run |
| 3 | SHAP and SHAP interactions of the 2026-10-15 full model | see [Step 3](#step-3) | 20 to 60 min [guess] | about 9 GB; under 200 MB |
| 4 | Larger pools for the natural-product molecules | see [Step 4](#step-4) | 45 to 60 min [guess] | as the main run's features stage; 4.6 GB library plus about 0.3 GB |
| 5 | Build the replacement groups on the main and the larger pools | see [Step 5](#step-5) | F1: 10 to 15 min; F2: 30 to 45 min; both larger-pool runs a few minutes [guess] | F1 table fit about 13 GB, F2 model fit about 10 GB; about 1 GB of tables and models, 0.1 GB of features |
| 6 | The swap test: do the new groups beat the old ones? | see [Step 6](#step-6) | 2 to 2.5 h for both groups [guess] | about 10 GB; under 300 MB |

Steps 2 and 3 do not depend on each other, and neither depends on steps 4 to 6. All of them use the GPU, so run them one after another, not side by side.

### Step 1

The fix changes the experiment signature, so the harness would refuse to mix old and new fits in one directory. Rename the old folders; nothing is deleted.

```powershell
Rename-Item "$main\models" "models_stored_order_20261015"
Rename-Item "$main\eval" "eval_stored_order_20261015"
Rename-Item "$main\ablate" "ablate_stored_order_20261015"
```

Step 3 reads the old full model's stored parts from the renamed folder (`--stored-parts`).

### Step 2

```powershell
& $py -m experiments train
& $py -m experiments evaluate
& $py -m experiments train --dev-sample train_only --name full-xgb-trainonly
& $py -m experiments evaluate --compare full-xgb-trainonly full-xgb
& $py -m experiments ablate --plan
& $py -m experiments ablate
& $py -I experiments\analysis\contrib.py --work $main --out "$main\analysis_fixed"
```

- **Train.** The 2026-10-15 train took 22 min; expect about the same.
- **Development-sample mode.** The second `train` and `evaluate` measure what `score_flagged` costs the clean natural-product numbers against `train_only` ([OPEN_ISSUES.md](../OPEN_ISSUES.md), issue 2; README step 10a). 25 more fits, about as long as the first train; nothing is rebuilt. Send me `eval\compare__full-xgb-trainonly__vs__full-xgb.csv`; it holds no structures.
- **Ablate.** `ablate --plan` prints a measured projection; trust it over this table. The 2026-10-15 ablate took 2.5 h, but most of its add-one and cumulative fits stopped after one round. With the fix they train for hundreds of rounds, so expect 5 to 7 h [guess].
- **Check.** Any fit that stops within two rounds now logs `WARNING`. A few such warnings on genuinely weak sets are possible. Many of them mean something is wrong: stop and report.
- **Result.** `contrib.py` applies the pre-registered rule to the fixed run, and its `labels.csv` settles whether F1 is useless or redundant. Send me `analysis_fixed\contrib.csv`, `labels.csv` and `mde.csv`; they hold no structures.

### Step 3

```powershell
& $py -I experiments\analysis\laptop_shap.py --work $main --out "$main\shap" `
    --stored-parts "$main\models_stored_order_20261015\full-xgb\parts"
```

Before Step 1, leave out `--stored-parts`: the parts are still in `$main\models\full-xgb\parts`.

- **What it does.** The script retrains the five seed-11 fold models in the stored row order.
- **Reproduction check.** `reproduction.json` says whether they reproduce the run's scores: a max difference near 0 means they do, and the Spearman correlation says how close they are if not. On the toy run, even the harness's own training call did not reproduce the stored toy scores, so reproduction is checked, not assumed.
- **Outputs to send me.** `shap_features.csv`, `shap_families.csv`, `shap_interactions_family.csv`, `shap_interactions_pairs.csv`, `reproduction.json`. They hold no structures.

### Step 4

```powershell
& $py -I experiments\analysis\large_pool_prep.py --main $main --out data\experiments\largepool
& $py -m experiments pools --config data\experiments\largepool\large_pool.yaml
& $py -m experiments library --config data\experiments\largepool\large_pool.yaml
& $py -m experiments features --config data\experiments\largepool\large_pool.yaml --workers 20
```

- **What you get.** The 245 natural-product molecules (45 clean, 200 development-sample) with the same spectra and folds as the main run, but pools of up to 100 training, 300 COCONUT and 500 PubChem structures: about 570 per molecule, against 101 in the main run.
- **Reuse.** The candidate index is reused from the main run, not rebuilt.
- **Time.** The library is rebuilt in the new folder: 6 min, 4.6 GB. The features stage costs about 157 ms per pair on one core, so about 280,000 pair rows take 30 to 45 min on 20 workers [guess].
- **Toy check.** Measured end to end on the toy run in 73 s.

### Step 5

Each replacement group ships `features\<group>_v2\laptop_build.py`. It writes one parquet part per feature chunk under `<work>\extra\<group>_v2\`. Run each builder on both work directories:

```powershell
& $py -I features\f1_qa_v2\laptop_build.py --work $main --workers 20
& $py -I features\f1_qa_v2\laptop_build.py --work data\experiments\largepool --workers 20
& $py -I features\f2_qc_v2\laptop_build.py --work $main --workers 20
& $py -I features\f2_qc_v2\laptop_build.py --work data\experiments\largepool --workers 20
```

Each group's report has the details: [features/f1_qa_v2/REPORT.md](../features/f1_qa_v2/REPORT.md) and [features/f2_qc_v2/REPORT.md](../features/f2_qc_v2/REPORT.md).

**F1 replacement (`ae_`, 4 columns).**

- **Main run, first call.** It fits the outcome tables on all of `train.parquet` (about 1.7 M spectra, min(workers, 12) processes): 5 to 9 min, about 13 GB across the fit workers, 0.7 GB of tables in `$main\extra\f1_qa_v2_tables`. This step is not resumable [guess]. It then builds the features: 4 to 6 min on 20 workers plus about 1.5 min of loading, about 160 MB per worker, about 50 MB of output; resumable [guess].
- **Larger-pool run.** Reuse the main tables, so only the feature step runs:
  ```powershell
  & $py -I features\f1_qa_v2\laptop_build.py --work data\experiments\largepool --workers 20 --tables "$main\extra\f1_qa_v2_tables"
  ```
- **Smoke-tested on this machine:** 1.9 to 2.7 CPU ms per row, worker peak 143 to 163 MB, parts matching their chunks [measured].

**F2 replacement (`cl_`, 5 columns).**

- **Main run, first call.** It fits one fragment-ion model per harness fold, leaving out that fold's truths, plus an `all` model for inference. The fit uses 120,000 training structures: 20 to 30 min, about 10 GB peak, into `$main\extra\f2_qc_v2_models`; resumable per model [guess]. It then builds the features: 1.37 M distinct pairs at about 6 CPU ms each, 7 to 10 min on 20 workers, about 0.5 GB per worker, about 58 MB of output. It verifies every part at the end [guess].
- **Larger-pool run.** Reuse the main fold models (valid because `large_pool_prep.py` copies the main split):
  ```powershell
  & $py -I features\f2_qc_v2\laptop_build.py --work data\experiments\largepool --workers 20 --models "$main\extra\f2_qc_v2_models"
  ```
  About 15 CPU-minutes [guess].
- **Smoke-tested on this machine:** 5.1 to 6.3 CPU ms per distinct pair, worker peak 437 to 515 MB, parts matching their chunks [measured].

**Toy integration test** [measured]: both builders, then `swap_test.py`, end to end on the toy run in 73 s, every experiment trained.

### Step 6

```powershell
& $py -I experiments\analysis\swap_test.py --work $main --out "$main\swap" `
    --extra f1_qa_v2="$main\extra\f1_qa_v2" --extra f2_qc_v2="$main\extra\f2_qc_v2" `
    --large data\experiments\largepool `
    --large-extra f1_qa_v2=data\experiments\largepool\extra\f1_qa_v2 `
    --large-extra f2_qc_v2=data\experiments\largepool\extra\f2_qc_v2 --plan
```

Run it once with `--plan` to see the 13 experiments and 195 fits, then again without `--plan`.

- **What it fits.** Every fit is cross-fitted like `train`, on the fixed harness. Each fit scores its own fold of the main run and the same molecules' larger pools.
- **What it writes.**
  - `swap_results.csv`: every comparison, with intervals and Holm p, per regime and panel.
  - `swap_results_large_pools.csv`: the same comparisons on the larger pools.
  - `swap_verdict.csv`: the stopping rule, read out per group (NEW against OLD on the 45 clean natural products: add-one, remove-one, and both again on the larger pools).
  - `swap_fits.csv`: every fit's rounds; check that none stopped within two rounds.
- **Reading the verdict.** With 45 molecules, a gain below about 0.03 to 0.05 will read "ahead, not significant" however real it is (ANALYSIS.md, smallest detectable effect).
- **One group only.** If only one group is ready, pass only its `--extra` and `--large-extra`; the joint experiments are skipped.
- **Toy check.** Measured end to end on the toy run, with two fake groups and larger pools, in 19 s.

## What nothing here does

Nothing here submits to Kaggle, deletes or retires an old family, or edits `features/LEDGER.csv`. It also does not resolve the two decisions in [OPEN_ISSUES.md](../OPEN_ISSUES.md).
