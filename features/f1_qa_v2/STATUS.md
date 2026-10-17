# F1 replacement (`f1_qa_v2`, prefix `ae_`): status

Owner: the F1-replacement subagent. Started 2026-10-17 (all clock times below are UTC; local time is UTC+5:30). Branch `feat/feature-group-replacement`; nothing committed by this agent.

Labels: **[measured]** = run on the session machine (i7-1165G7, 4 cores, 16 GB, shared with the F2 agent; at most 2 processes); **[guess]** = estimate, with what it rests on; **[official]** = competition pages.

Data for every measurement: run `data/run_20261015/experiments/main` (config `b884506b3e`, split `803a03803d`, 5 CV folds, pools as built on 2026-10-14/15); `train.parquet` sha256 `9423f90ec08b941a…` (data-manifest.json). Python 3.11, RDKit 2026.03.3, numpy 2.3.3, pandas 2.3.3, pyarrow, XGBoost 3.2.0 (xgboost-cpu). Tables used for every NP-45 number: `data/f1_qa_v2/tables_proto2` (a subsample fit, item 5), not the full fit the laptop will make.

## Brief, as understood

Old F1 (`qa_`, 71 molecule-level features) is "useless" under the owner's rule (remove-one NP-45 −0.008, CI −0.037 to +0.022) and jointly needed with F2 (removing both costs 0.041 on NP-45). Every `qa_` feature is constant within a pool. The 15 NP-45 misses all lose to same-formula, same-pathway COCONUT isomers with median Tanimoto 0.35 to the truth. The replacement must vary within a pool: turn acquisition context (collision energy, adduct, polarity, several spectra, precursor survival) into per-candidate checks.

## Design (2026-10-17, fixed before any look at NP-45)

**An acquisition-conditioned bond-cleavage likelihood ratio.**

- Every candidate is cut once (depth-1 events: one acyclic single bond, or two bonds of one cycle class), as in F3-cf, but each event keeps a **bond type**: the two atoms' element, aromaticity, ring membership, degree, H count, heteroatom neighbours, carbonyl flag (`events.py`). Ring events are capped at 60 per cycle class.
- Each event's outcome in a spectrum: absent, weak (< 10% of base peak) or strong, from the better of its two pieces matched as ions with |h| <= bonds cut, F3-cf's carriers and in-source water rules, preset f01, the shared 10 ppm / 3 mDa window (`observe.py`).
- From labelled training spectra (`fit_tables.py`), two count tables per (bond type, condition), condition = energy band (< 30, 30 to 50, >= 50 eV, merged) x ion class (protonated incl. NH4 and in-source water loss; Na/K; negative):
  - `true`: outcomes of the events of the spectrum's own structure S;
  - `decoy`: outcomes of the events of one same-formula training isomer D of S (hash-chosen) against the same spectrum.
  - Shrinkage fine type -> coarse type (element + aromaticity) -> condition, 20 pseudo-counts (`tables.py`).
- Per candidate and spectrum: LLR = sum over events of log p_true(o) − log p_decoy(o), i.e. P(observation | candidate right) / P(observation | a wrong isomer of the same formula).
- **Leakage.** Tables keep every structure's contribution and remove it exactly at lookup. For every pair the candidate's own records are removed (self-exclusion: a training-tier decoy is scored like a COCONUT one), and so are the group's true structure's (the harness's class2 rule, all rows of the truth's metric key in every library; applied to both regimes, so class2 and class1_strict rows are identical). Since 2026-10-16 20:3x UTC hiding a structure also removes every decoy-table record in which it served as the decoy D (fix found by audit, see "Leak audit"). The survival model's fit leaves out every query structure of the run. Nothing reads `tier`, `in_train`, `is_true`, `has_ref`, `stratum`, `source_lib` or row order; `is_true` is read only by the evaluation scripts.

## Final feature set (chosen on design data: np_dev and E180 only)

| Feature | What | Kept because |
| --- | --- | --- |
| `ae_llr` | mean over spectra of the summed event LLR | strongest single column |
| `ae_llr_hit` | the LLR over events whose pieces are seen | evidence part; Spearman 0.54 with `cf_sc_metfrag_d1` on np_dev |
| `ae_llr_miss` | the LLR over events not seen (predicted-but-absent) | least correlated with F3-cf (0.21 to 0.33) |
| `ae_lab_top_int` | intensity of the pieces of the candidate's most labile bond at that energy and ion type | interpretable lability check |

Dropped on design data (still computed with `extra=True` as `ae_x_*`, status `dropped` in `specs.py`): `ae_llr_min` (worst spectrum; Spearman 0.93 with `ae_llr`, lower AUC) and `ae_surv_absz` (precursor survival against predicted lability; no signal).

## Licences (checked 2026-10-17)

- RDKit 2026.03.3: BSD-3-Clause (already a pipeline dependency). numpy (BSD-3), pandas (BSD-3), pyarrow (Apache-2.0), XGBoost (Apache-2.0, evaluation only): already dependencies. psutil (BSD-3), optional, memory printout only.
- Training spectra: competition data (CC BY-NC 4.0), used under the competition rules as training data, as F5 does; the fitted tables are derived data (like model weights), stay under ignored `data/`, and would go to Kaggle only as a private dataset attached to the submission notebook.
- No external model, no NIST data or NIST-derived model, no pretrained weights, no external spectra or structures. The event definition follows F3-cf (`features/f3_cf/fragmenter.py`, own code that cites MAGMa, Apache-2.0, and ms-pred, MIT, for the method only); `cut_classes` and `largest_part` are imported from it, `ion_setup` from `features/f3_cf/compute.py`.

## Measured

1. **Prototype tables `tables_proto`** [measured, 2026-10-16 ~19:50]: `fit_tables.py --frac-e180 0.03 --frac-other 0.25 --shards 1 --workers 2`: 190,364 spectra of 16,496 structures, 1,416 fine and 35 coarse event types; 141 s for the tables; survival fit on 91,994 spectra of 8,000 structures; 3 min 5 s in all. Fitted survival slope on log1p(lability): −1.63 for protonated < 30 eV, −0.71 negative < 30 eV, between −0.23 and +0.39 elsewhere.
2. **Design data, class2 pools** [measured; `proto_eval.py --strata np_dev,e180 --n-e180 300 --tag design`, sample seed 20261017; 51,903 pairs; 3.80 CPU ms per pair; `tables_proto`]. Within-pool AUC of the truth against all decoys / same-formula decoys ("iso"); in the 72 np_dev misses of the full model, the share where the feature puts the truth above the full model's top competitor:

   | Feature | np_dev all | np_dev iso | E180 all | E180 iso | np_dev misses: truth above top competitor |
   | --- | ---: | ---: | ---: | ---: | ---: |
   | `ae_llr` | 0.856 | 0.772 | 0.964 | 0.969 | 0.42 |
   | `ae_llr_hit` | 0.797 | 0.740 | 0.977 | 0.967 | 0.41 |
   | `ae_llr_miss` | 0.807 | 0.723 | 0.749 | 0.866 | 0.54 |
   | `ae_lab_top_int` | 0.791 | 0.711 | 0.913 | 0.897 | 0.51 |
   | `ae_llr_min` (dropped) | 0.852 | 0.765 | 0.945 | 0.957 | 0.49 |
   | `ae_surv_absz` (dropped) | 0.476 | 0.518 | 0.581 | 0.543 | 0.39 |
   | reference: `cf_exp_int_d1` | 0.860 | 0.778 | 0.971 | 0.956 | |
   | reference: `cf_sc_metfrag_d1` | 0.886 | 0.804 | 0.986 | 0.977 | |
   | reference: `pm_ev_agree_total` | 0.772 | 0.679 | 0.612 | 0.596 | |

   Median within-pool Spearman on np_dev: `ae_llr` with `cf_exp_int_d1` 0.47, with `cf_sc_metfrag_d1` 0.50, with `pm_ev_agree_total` 0.33 (`compare_existing.py`). Among the ae_ columns: `ae_llr` with `ae_llr_min` 0.93, with `ae_llr_hit` 0.63, with `ae_llr_miss` 0.71, with `ae_lab_top_int` 0.44.
3. **Design variants of `ae_llr`** [measured, `design_variants.py`, same pools, `tables_proto`; np_dev iso AUC]: shrinkage 5 / 20 / 80 pseudo-counts 0.767 / 0.772 / 0.782; without aromatic ring openings 0.754; acyclic cuts only 0.756; **conditions pooled over energy bands 0.763, pooled over everything 0.771** (E180 iso: 0.969 conditioned, 0.971 and 0.975 pooled). The energy and ion-type conditioning adds nothing measurable on design data; the signal is the learnt bond-type likelihood ratio. Share of spectra with LLR > 0: 0.707; spread of per-spectrum LLR: 0.482. Kept: 20 pseudo-counts, all events, the conditioning (costs nothing; whether it helps with the full table is not shown). 92 to 106 s per run.
4. **Builder smoke test** [measured]: `laptop_build.py --chunks 0,1,200,475 --workers 2` with `tables_proto`: 11,012 rows in 19 s, 2.66 CPU ms per row (class2 and class1_strict rows share one computation), worker peak 163 MB; parts match their chunks row for row; class2 and class1_strict values identical.
5. **Larger prototype tables `tables_proto2`** [measured, 2026-10-16 ~20:05]: `fit_tables.py --frac-e180 0.05 --frac-other 1.0 --shards 1 --workers 2`: 710,129 spectra of 54,003 structures, 1,690 fine and 40 coarse types, 370 s for the tables, survival fit on 103,479 spectra, 414 s in all, 165 MB on disk. Design data with these tables (pools and seed of item 2): `ae_llr` np_dev 0.869 all / 0.781 iso (was 0.856 / 0.772), E180 0.970 / 0.973; `ae_llr_hit` 0.813 / 0.750; `ae_llr_miss` 0.813 / 0.734; `ae_lab_top_int` 0.792 / 0.714; dropped `ae_x_surv_absz` 0.496 / 0.487. More training spectra help a little; the laptop fit uses all rows.
6. **Leak audit and fix** (2026-10-16 ~20:25, prompted by the size of the add-one effect in look 2). Hiding a structure removed its own records but not the decoy-table records in which it had been the decoy D of another structure's spectra. So a training structure's rare bond types got decoy rates from its own use as a decoy, which COCONUT and PubChem candidates never get, and in validation the truth is always a training structure. Fixed in `tables.py` (`hidden_owners`) with the decoy of every owner stored in `contrib_decoy_dkeys.npy`; test `test_hiding_removes_records_where_structure_was_the_decoy`. Effect [measured, same design pools, `tables_proto2`]: `ae_llr` np_dev 0.869 / 0.782 (was 0.869 / 0.781), `ae_llr_miss` 0.813 / 0.736 (was 0.734), others unchanged to 0.001; NP-45 unchanged to 0.001 (look 3). 47,541 structures served as a decoy, median 1 and at most 5 owners each.
7. **Add-one subsample, design strata** [measured with the fix, `proto_eval.py --molecule-list addone_mols.txt`, 184,895 pairs, 3.87 CPU ms per pair, 6 min 20 s]: E180 (1,238) 0.970 / 0.968, e180_xref (262) 0.961 / 0.968, np_dev 0.869 / 0.782; `ae_llr_miss` E180 0.749 / 0.847.
8. **Table step at full density, end-to-end smoke** [measured, 2026-10-17 07:06]: `laptop_build.py --tables data/f1_qa_v2/tables_smokefit --fit-row-groups 3,20 --fit-surv-structures 2000 --chunks 0,475 --workers 2`, i.e. fit_tables on one whole Enveda-180 row group plus enveda-np-examples at frac 1.0, shards 4, then two chunks: 90,361 spectra of 19,801 structures in 78 s (1.7 CPU ms per spectrum including reads); worker peak 2,149 MB. After reading the peak lists in 4,096-row batches (`fit_tables.py`, same counts to the last digit): 70 s, worker peak **1,119 MB**; tables 58 MB on disk. Build of the two chunks: 4,091 rows, 1.90 CPU ms per row, worker peak 143 MB, contract checked (rows and order match, float32, class2 = class1_strict). Whole command 1 min 38 s.
9. **Tests**: `python -m pytest features/f1_qa_v2 -q`: 18 passed in 0.9 s; `python -m pytest features experiments -q`: 443 passed in 27 s [measured 2026-10-17].

## Looks at NP-45 (log)

Every look makes the laptop comparison on NP-45 more optimistic. No threshold, variant or feature was chosen after a look; the leak fix (item 6) was a correctness change and moved no NP-45 AUC by more than 0.001.

1. **2026-10-16 20:12 UTC.** Within-pool signal on the class2 pools of the 45 clean natural products (4,534 pairs, 111 spectra), `proto_eval.py --strata np --misses np_misses.csv --tag np45` with `tables_proto2` (before the fix), then `compare_existing.py`. 11 s. Results [measured]:

   | Feature | NP-45 all | NP-45 iso | 15 misses: truth above the full model's top competitor |
   | --- | ---: | ---: | ---: |
   | `ae_llr` | 0.868 | 0.807 | 0.57 |
   | `ae_llr_hit` | 0.837 | 0.785 | 0.57 |
   | `ae_llr_miss` | 0.829 | 0.760 | 0.63 |
   | `ae_lab_top_int` | 0.843 | 0.793 | 0.33 |
   | reference `cf_exp_int_d1` | 0.840 | 0.761 | |
   | reference `cf_sc_metfrag_d1` | 0.876 | 0.800 | |
   | reference `cf_ce_low_d1` (31 pools) | 0.872 | 0.771 | |
   | reference `pm_ev_agree_total` | 0.770 | 0.712 | |

   Median within-pool Spearman of `ae_llr` with `cf_exp_int_d1` 0.56 and `cf_sc_metfrag_d1` 0.60; of `ae_llr_miss` with them 0.36 and 0.39. 3.46 CPU ms per pair.
2. **2026-10-16 ~20:12 to 20:24 UTC.** Indicative CPU add-one, before the fix (`data/f1_qa_v2/addone`): ae_ features for the addone_smoke subsample (every np and np_dev molecule plus 1,500 E180 with fold >= 1, the same rule and seed as `experiments/analysis/addone_smoke.py`; 1,745 molecules, 2,252 groups, 237,132 rows; 3.51 CPU ms per pair, 5 min 41 s), then `addone_ae.py`: harness cross-fitting, rows shuffled inside groups, seed 11, 5 folds, default XGBoost, CPU 2 threads, 5 min 47 s. Superseded by look 3; class2 NP-45: base+AE − base +0.312 (0.209 to 0.417), base+F1 − base −0.009 (−0.022 to +0.003).
3. **2026-10-16 ~20:29 to 20:41 UTC.** The same with the fix (`data/f1_qa_v2/addone2`; features 6 min 20 s, fits 5 min 42 s; fit seconds: base 34, base+F1 81, base+AE 77, base+F1+AE 129; best iterations base 3 to 160, base+AE 38 to 320). NP-45 within-pool AUC recomputed on the way: `ae_llr` 0.868 / 0.807, `ae_llr_hit` 0.839 / 0.787, `ae_llr_miss` 0.830 / 0.761, `ae_lab_top_int` 0.843 / 0.793; truth above the full model's top competitor in the 15 NP-45 misses: 0.57, 0.57, 0.63, 0.33 (median difference truth − competitor in `ae_llr` +0.09 nats); in the 72 np_dev misses 0.45, 0.45, 0.52, 0.47. Add-one, class2, paired bootstrap over molecules (10,000), Holm within (regime, panel) [measured]:

   | Comparison | NP-45 Δ (95% CI) | sd | np_dev Δ (95% CI) | E180 subsample (1,500) Δ (95% CI) |
   | --- | --- | ---: | --- | --- |
   | base+F1 − base | −0.009 (−0.022, +0.003) | 0.044 | −0.001 (−0.009, +0.006) | +0.000 (−0.003, +0.004) |
   | base+AE − base | **+0.325 (+0.221, +0.434)** | 0.366 | +0.202 (+0.158, +0.247) | +0.668 (+0.651, +0.684) |
   | base+F1+AE − base | +0.352 (+0.242, +0.463) | 0.381 | +0.205 (+0.162, +0.250) | +0.672 (+0.656, +0.688) |
   | base+AE − base+F1 | +0.334 (+0.229, +0.443) | 0.365 | +0.203 (+0.159, +0.247) | +0.667 (+0.651, +0.683) |
   | base+F1+AE − base+F1 | +0.361 (+0.249, +0.473) | 0.387 | +0.206 (+0.163, +0.250) | +0.672 (+0.656, +0.688) |

   MRR@25 NP-45: base 0.092, base+F1 0.083, base+AE 0.417, base+F1+AE 0.445. Holm p 0.001 (the floor) for every AE row. class1_strict NP-45 rows equal class2 (no family in these arms depends on the regime). This is the add-one the rule asks for, and it is large because the 12 base features cannot order same-formula isomers at all: any pair-level spectral family gains here (F3-cf's untrained-run add-one was +0.20).
4. **2026-10-16 20:41 to 20:55 UTC.** Context arms, the remove-one question at smoke scale (`data/f1_qa_v2/context`, `addone_ae.py --arms context --e180-keep 500`): the 245 natural products plus 500 of the 1,500 E180 (seeded), 745 molecules, 1,083 groups, 111,498 rows; seed 11, 5 folds, CPU 2 threads; 13 min 49 s (fit seconds: full−F1 265, full−F1+AE 237, full 304). Class2 [measured]:

   | Comparison | NP-45 Δ (95% CI) | sd | Holm p | np_dev Δ (95% CI) | E180 (500) Δ (95% CI) |
   | --- | --- | ---: | ---: | --- | --- |
   | full−F1+AE − full−F1 | +0.009 (−0.046, +0.064) | 0.186 | 0.73 | −0.003 (−0.030, +0.023) | +0.001 (−0.006, +0.009) |
   | full − full−F1 (old F1 back) | −0.042 (−0.103, +0.017) | 0.208 | 0.34 | −0.012 (−0.030, +0.005) | +0.006 (+0.000, +0.011) |
   | full−F1+AE − full | +0.050 (−0.007, +0.114) | 0.209 | 0.27 | +0.009 (−0.014, +0.032) | −0.004 (−0.012, +0.003) |

   MRR@25 NP-45: full 0.754, full−F1 0.796, full−F1+AE 0.804. class1_strict NP-45: full−F1+AE − full−F1 −0.015 (−0.045, 0.000), full−F1+AE − full +0.001 (0.000, +0.003). Read: next to the other 355 features the ae_ columns add nothing that this sample can see; the +0.050 against `full` comes from `full` itself scoring below `full−F1` in this small single-seed population (the laptop run measured −0.008 for removing F1). Smallest effect detectable at 80% power with this sd: 2.8 x 0.186 / sqrt(45) = 0.078 (single seed); with the laptop's three seeds the sd should fall towards F1's 0.101 [guess], i.e. about 0.04.

## Cost

- Per pair [measured]: 3.5 to 3.9 CPU ms in `proto_eval` (one process per task, cache per worker), 1.9 to 3.1 ms per chunk row in `laptop_build` (both regimes from one computation). Fragmenting a 33-atom glycoside: 1.4 ms; matching one spectrum: 0.08 ms.
- Kaggle [guess, from those rates]: a real retrieval window of 5,000 candidates for 400 molecules is 2 M pairs, about 2 CPU-hours, 30 to 40 minutes on the notebook's 4 cores; tables about 0.7 GB, memory-mapped.

## Laptop commands

```powershell
# main run: fits the tables first if <work>\extra\f1_qa_v2_tables is empty, then one part per chunk
& $py -I features\f1_qa_v2\laptop_build.py --work data\experiments\main --workers 20
# larger-pool run, same tables
& $py -I features\f1_qa_v2\laptop_build.py --work data\experiments\largepool --workers 20 --tables data\experiments\main\extra\f1_qa_v2_tables
```

Estimates [guess, scaled from items 5 and 8]: table step 1.7 M spectra of about 230 k structures, 30 to 45 CPU-minutes, 3 to 6 minutes on 12 fit workers plus 2 to 3 minutes of survival fit and assembly; fit worker peak 1.1 GB (13 GB for 12), main process 2 to 4 GB; tables about 0.7 GB. Feature step for the main run: 1,633,053 rows x about 3 ms = about 80 CPU-minutes, 4 to 6 minutes on 20 workers plus about 1.5 minutes of input loading; worker peak about 160 MB plus the memory-mapped tables; outputs about 50 MB in `<work>\extra\f1_qa_v2`. Resumable per chunk; the table step is not resumable (rerun it whole).

## Open

- The laptop rerun decides; at smoke scale AE replaces old F1's add-one role (+0.33 against −0.01) but shows no increment next to the other families (look 4).
- Whether energy conditioning helps with the full table (item 3 says no on the subsample).
- Whether the largepool run's molecules are the same structures as the main run's (needed for sharing one table fit; otherwise let it fit its own).
- F2 interaction: the joint test (full − F1 − F2 + both replacements) is the main session's; not run here.
