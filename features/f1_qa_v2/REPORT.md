# F1 replacement (`f1_qa_v2`, prefix `ae_`): report

This is the hand-back report of the F1-replacement subagent, 2026-10-17, filed by the main session. The subagent's running log, with every command and runtime, is [STATUS.md](STATUS.md). Its proposed ledger rows are in [ledger_rows.csv](ledger_rows.csv); they are not in `features/LEDGER.csv`, because the harness treats every row there that is not `interface` or `dropped` as a ranker column.

**Checked by the main session, 2026-10-17 [measured]:**

- `python -m pytest features/f1_qa_v2 -q`: 18 passed.
- The builder's smoke parts for chunks 0, 1, 200 and 475:
  - rows and their order match the chunks;
  - four float32 columns, no NaN;
  - class2 and class1_strict rows of each molecule are identical, as designed.

## Bottom line

- **The family.** Four pair-level features from one idea: a learnt bond-cleavage likelihood ratio, conditioned on acquisition (energy band and ion class). For each depth-1 cleavage of a candidate, it compares how often that bond type's pieces show up (absent / weak / strong) when the structure is right against when a same-formula isomer is scored against the same spectrum.
- **Add-one beats old F1 clearly** [measured, smoke: CPU, seed 11, subsample of all natural products plus 1,500 E180]. On NP-45, base+AE minus base+F1 is +0.334 (95% CI 0.229 to 0.443); base+F1 minus base is −0.009. This is large mainly because the 12 base features cannot order same-formula isomers at all, so any pair-level spectral family gains here.
- **No visible gain next to the full model** [measured, smoke: 245 natural products plus 500 E180, seed 11].
  - full−F1+AE minus full−F1 is +0.009 (CI −0.046 to +0.064).
  - full−F1+AE minus full is +0.050 (CI −0.007 to +0.114), but mostly because `full` scored below `full−F1` in this small single-seed sample (−0.042).
- **Expected laptop result.** Remove-one on NP-45 is probably "unclear". The smoke spread gives a smallest detectable effect of about 0.078, and perhaps 0.04 with three seeds [guess]. The prototype suggests the true increment over the other families is near 0. The larger-pool re-score is untested.
- **The acquisition conditioning adds nothing measurable.** Pooling over energy bands or over everything gives the same same-formula AUC on design data [measured]. The signal is the learnt bond-type ratio.
- **Two acquisition ideas failed and were dropped before any look at NP-45:**
  - precursor survival against predicted lability: AUC about 0.5 on natural products;
  - the worst-spectrum LLR: Spearman 0.93 with `ae_llr`.
- **Old F1 against the 0.01 add-one line.** The subagent's smoke gave base+F1 −0.009 (CI −0.022 to +0.003); Part 1's indicative run gave +0.0101 on the same subsample with 4 threads instead of 2. The line sits inside run-to-run noise, and LAPTOP.md step 2 settles it.

## Features

All four are pair level and float32. They are NaN when no spectrum is usable, the SMILES cannot be parsed, or the candidate has more than 120 heavy atoms. Definitions are in [ledger_rows.csv](ledger_rows.csv).

- **Events.** Depth-1 events as F3-cf defines them: one acyclic single-bond cut, or two bonds of one cycle class, at most 60 per class. Each is typed by the two atoms' element, aromaticity, ring membership, degree, H count, heteroatom neighbours and carbonyl flag.
- **Outcome per spectrum.** 0 absent, 1 weak (< 10% of base peak), 2 strong, from the better of the event's two pieces. Matching uses F3-cf's carriers and water rules and the shared 10 ppm / 3 mDa window.
- **The ratio.** LLR_e = log p_true(o | type, condition) − log p_decoy(o | type, condition), over 12 conditions (4 energy bands × 3 ion classes). Probabilities are shrunk fine type → coarse type → condition with 20 pseudo-counts.
- **Cost.** 3.5–3.9 CPU ms per pair [measured].

| Name | What | Why it should beat old F1 on natural products |
| --- | --- | --- |
| `ae_llr` | mean over spectra of Σ_e LLR_e | scores each candidate against "a wrong isomer of the same formula", which is what all 15 NP-45 misses are; old F1 is constant within a pool |
| `ae_llr_hit` | the same sum over events seen | evidence from present pieces, weighted by how specific that bond type's sighting is |
| `ae_llr_miss` | the same sum over events not seen | predicted-but-absent penalty; the least correlated with F3-cf (Spearman 0.36–0.39 on NP-45); puts the truth above the full model's top competitor in 63% of the 15 NP-45 misses |
| `ae_lab_top_int` | intensity of the pieces of the candidate's most labile event at that spectrum's condition | the weakest bond at this energy and ion type should give a visible fragment |

**Leakage.** Every structure's contributions are stored and removed exactly at lookup:

- the candidate itself, for every pair (a training-tier decoy is scored like a COCONUT one);
- the group's true structure, in both regimes;
- decoy-table records in which a hidden structure served as the decoy (a gap the subagent's own audit found after look 2; fixing it moved AUCs by ≤ 0.001, and it is now tested);
- every query structure, from the survival fit.

Nothing reads tier, in_train, is_true, has_ref, stratum, source_lib or row order.

## Licences and provenance (checked 2026-10-17)

- RDKit 2026.03.3 (BSD-3), numpy and pandas (BSD-3), pyarrow (Apache-2.0); XGBoost (Apache-2.0) for evaluation only; psutil (BSD-3), optional.
- The tables are fitted from `train.parquet` (CC BY-NC 4.0, training data under the rules). They are derived data and stay under ignored `data/`.
- No NIST data, no external spectra or structures, no pretrained models.
- The event definition follows F3-cf's own code (MAGMa, Apache-2.0, and ms-pred, MIT, cited for the method only).

## Measured numbers

Common to everything below: run `data/run_20261015/experiments/main` (config b884506b3e, split 803a03803d); session machine with 2 processes. Tables are the prototype fit `tables_proto2`: 710,129 spectra of 54,003 structures, every non-E180 row plus 5% of E180 structures; 414 s to fit, 165 MB.

**Design data** (class2, np_dev plus 300 E180, sample seed 20261017, 51,903 pairs). Within-pool AUC, all decoys / same-formula decoys:

| Column | np_dev | E180 |
| --- | --- | --- |
| `ae_llr` | 0.869 / 0.782 | 0.970 / 0.973 |
| `ae_llr_hit` | 0.813 / 0.750 | |
| `ae_llr_miss` | 0.813 / 0.736 | |
| `ae_lab_top_int` | 0.792 / 0.714 | |
| reference `cf_exp_int_d1` | 0.860 / 0.778 | |
| reference `cf_sc_metfrag_d1` | 0.886 / 0.804 | |

**Builder smoke tests:**

- 2.66 ms per row on four chunks, worker peak 163 MB.
- End to end with the table step on two row groups at full density: fit of 90,361 spectra in 70 s with a fit-worker peak of 1,119 MB; tables 58 MB; features 1.90 ms per row with a worker peak of 143 MB.
- Contract verified.

**Tests.** 18 passed in `features/f1_qa_v2`; 443 across `features` and `experiments`.

## Looks at NP-45 (logged in STATUS.md; UTC times on 2026-10-16)

1. **20:12, within-pool AUC**, before the decoy-table fix:
   - `ae_llr` 0.868 / 0.807, against `cf_exp_int_d1` 0.840 / 0.761 and `cf_sc_metfrag_d1` 0.876 / 0.800.
   - Truth above the full model's top competitor in the 15 misses: 0.57 for `ae_llr`, 0.63 for `ae_llr_miss`. In np_dev's 72 misses: 0.45 / 0.52, essentially chance.
2. **20:12–20:24, add-one before the fix.** Superseded: base+AE minus base +0.312.
3. **20:29–20:41, add-one with the fix.** 1,745 molecules, 237,132 rows, seed 11, 5 folds, CPU, 2 threads; 12 min.
   - NP-45 MRR: base 0.092, base+F1 0.083, base+AE 0.417, base+F1+AE 0.445.
   - base+AE − base +0.325 (0.221 to 0.434); base+AE − base+F1 +0.334 (0.229 to 0.443).
   - np_dev +0.202; E180 +0.668.
4. **20:41–20:55, context arms.** 745 molecules, 111,498 rows, seed 11; 13 min 49 s.
   - NP-45 MRR: full 0.754, full−F1 0.796, full−F1+AE 0.804.
   - full−F1+AE − full−F1 +0.009 (−0.046 to +0.064); full − full−F1 −0.042 (−0.103 to +0.017); full−F1+AE − full +0.050 (−0.007 to +0.114).
   - np_dev −0.003 / −0.012 / +0.009; E180 +0.001 / +0.006 / −0.004.

## Laptop commands

```powershell
& $py -I features\f1_qa_v2\laptop_build.py --work data\experiments\main --workers 20
& $py -I features\f1_qa_v2\laptop_build.py --work data\experiments\largepool --workers 20 --tables data\experiments\main\extra\f1_qa_v2_tables
```

- **Step 1: table fit.** Runs automatically when the tables folder is empty: `fit_tables.py` on all of `train.parquet`, with min(workers, 12) processes. Exclusion happens per group at lookup, not at fit. About 1.7 M spectra; 3–6 min to fit plus 2–3 min of survival fit and assembly; about 13 GB across the fit workers; 0.7 GB of tables; not resumable [guess].
- **Step 2: features.** About 80 CPU-min, so 4–6 min on 20 workers plus about 1.5 min to load inputs; worker peak about 160 MB plus the memory-mapped tables; about 50 MB of output; resumable [guess].
- **Kaggle.** 2 M pairs (400 molecules × 5,000 candidates) is about 2 CPU-hours, i.e. 30–40 min on 4 cores, with about 0.7 GB of bundled tables [guess].

## Risks and open questions

- **The increment may be near zero.** The features correlate 0.5–0.6 with `cf_` features, and the context arms see nothing, so the group may read "unclear" in remove-one and fail the larger-pool test.
- **It may not cover the joint F1+F2 dependency.** The group is not molecule-level context; the joint test in the swap test covers this.
- **The prototype tables are a subsample.** The full fit adds mostly E180 rows. Shrinkage of 80 pseudo-counts scored 0.010 higher on np_dev but was left at 20 deliberately.
- **Shared tables for the larger pools.** The larger-pool run reuses the main tables. Exclusion is per group at lookup, so this is valid when the larger-pool molecules are a subset of the main run's. `large_pool_prep.py` guarantees that by copying the main split.
