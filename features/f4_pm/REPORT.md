# F4 report (`pm_`): label-free consistency between a molecule's spectra and a candidate

Written 2026-10-09 by the F4 agent; filed by the orchestrator from the agent's hand-back text, unedited. Everything here was run on the 400-molecule local sample (`features.common.sample`, 1,876 spectra, 10,693 candidate pairs, 1,199 distinct (molecule, formula) units) with the **real** outputs of F1 (`qa_`, 73 columns), F2 (`qc_`, 110 columns), F3 (`cs_`, 109 columns) and F1's `calibration.json`. Sample diagnostics are not MRR@25, and the decoys are training structures within 10 ppm, not a PubChem pool.

## What was built

| Item | Count |
| --- | ---: |
| Ranker features, all `verified_local` | 81 |
| Interface-only columns | 0 |
| Dropped rows kept in the ledger with reasons | 50 |
| Tests (`python -m pytest features/f4_pm/tests -q`) | 71 passed |
| Entries in `vocab.EVIDENCE_TO_SUBSTRUCTURE` | 80 (45 losses, 35 ions) |

The ceiling was 105. The family stops at 81 because the remaining candidates either showed no signal or fired on a handful of sample molecules; they are listed under "Tried and dropped".

Live features by group: mass 8, isotope 4, formula-level explanation 24, evidence against groups 33, adducts against sites 9, candidate pool 3.

Files:

- `specs.py`: definitions, worked examples, mechanisms. `status.py`: status and measured notes per feature. Both import-safe without RDKit.
- `compute.py`: `compute(spectra, pairs, tol, qc, cs, calibration, qa, params, include_dropped)`, `FEATURE_NAMES`, `RANKER_FEATURES`, `Params`, `detect_electron_offset`.
- `subformula.py`: the sub-formula engine (heavy-atom grid, hydrogen solved per peak).
- `evmap.py`: the evidence-to-substructure map with weights, and the chemistries built on it.
- `diagnose_f4.py`: reproduces every number below (`python -m features.f4_pm.diagnose_f4 [--fresh] [--all]`).

`compute` needs RDKit only to turn a SMILES into element counts; when `pairs` has a `formula` column it is used instead. `qc`, `cs`, `qa` are optional: a missing frame or column gives NaN in the features that read it and never raises.

## Cost

Six runs on the shared machine (2 BLAS threads): 2.4 to 3.9 ms per pair, 21.5 to 34.9 ms per (molecule, formula) unit; the last run was 25.7 s for 10,693 pairs. Everything formula-level is computed once per (molecule, formula) and copied to the isomers, so cost scales with the number of distinct formulas in a pool, not with its size. All features are `low`. The whole placeholder test (400 molecules, 5 dummy candidates each, real F1/F2/F3 frames) ran in 5.2 s.

## Diagnostics

`auc_all` and `auc_isomer` are the shared `pair_report` columns. Three columns were added in `diagnose_f4.py` because `auc_all` mixes two questions on this pool (7,613 of 10,293 decoys share the true formula and tie with the truth on every formula-level feature):

- `auc_formula`: truth against decoys of a **different** formula only.
- `n_var`: molecules in which the feature takes at least two values over the truth and its same-formula decoys.
- `auc_var_iso`: `auc_isomer` on those molecules only. A sparse detector scores 0.5 wherever it is silent.

An AUC under 0.5 means lower is better. `cov` is the share of pairs with a finite value, `zero` the share of finite values that are 0, `ks` the Kolmogorov-Smirnov distance between natural-product and Enveda-180 queries.

**Which features do what.** `pm_mass_*`, `pm_iso_*`, `pm_fx_*`, `pm_pool_*`, `pm_ad_ion_impossible`, `pm_ev_loss_formula_conflict`, `pm_ev_ion_formula_conflict` and `pm_ev_floor_deficit` read only the candidate's formula: they have signal in `auc_formula` and exactly 0.500 in `auc_isomer`, by construction. The other `pm_ev_*` and `pm_ad_*` features read F3's structure counts and are the ones that move `auc_isomer`.

| feature | cov | zero | auc_all | auc_formula | auc_isomer | n_var | auc_var_iso | ks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pm_mass_ppm` | 1.00 | 0.00 | 0.507 | 0.501 | 0.500 | 0 |  | 0.170 |
| `pm_mass_ppm_raw` | 1.00 | 0.00 | 0.507 | 0.501 | 0.500 | 0 |  | 0.255 |
| `pm_mass_abs_z` | 1.00 | 0.00 | 0.354 | 0.052 | 0.500 | 0 |  | 0.175 |
| `pm_mass_z_max` | 1.00 | 0.00 | 0.355 | 0.054 | 0.500 | 0 |  | 0.210 |
| `pm_mass_frac_within` | 1.00 | 0.21 | 0.629 | 0.892 | 0.500 | 0 |  | 0.160 |
| `pm_mass_abs_z_pos` | 0.95 | 0.00 | 0.360 | 0.062 | 0.500 | 0 |  | 0.175 |
| `pm_mass_abs_z_neg` | 0.46 | 0.00 | 0.341 | 0.078 | 0.500 | 0 |  | 0.201 |
| `pm_mass_pol_agree` | 0.40 | 0.34 | 0.642 | 0.872 | 0.500 | 0 |  | 0.224 |
| `pm_iso_m2_err` | 0.84 | 0.52 | 0.515 | 0.560 | 0.500 | 0 |  | 0.169 |
| `pm_iso_heavy_match` | 0.84 | 0.05 | 0.565 | 0.699 | 0.500 | 0 |  | 0.208 |
| `pm_iso_frag_heavy_net` | 1.00 | 0.91 | 0.508 | 0.519 | 0.500 | 0 |  | 0.045 |
| `pm_iso_heavy_missing` | 0.84 | 0.96 | 0.491 | 0.467 | 0.500 | 0 |  | 0.040 |
| `pm_fx_int_share` | 1.00 | 0.00 | 0.535 | 0.608 | 0.500 | 0 |  | 0.210 |
| `pm_fx_peak_share` | 1.00 | 0.00 | 0.523 | 0.564 | 0.500 | 0 |  | 0.145 |
| `pm_fx_soft_share` | 1.00 | 0.00 | 0.620 | 0.853 | 0.500 | 0 |  | 0.210 |
| `pm_fx_soft_share_min` | 1.00 | 0.01 | 0.609 | 0.816 | 0.500 | 0 |  | 0.180 |
| `pm_fx_soft_share_pos` | 0.95 | 0.00 | 0.616 | 0.866 | 0.500 | 0 |  | 0.149 |
| `pm_fx_soft_share_neg` | 0.46 | 0.00 | 0.616 | 0.772 | 0.500 | 0 |  | 0.226 |
| `pm_fx_ee_share` | 1.00 | 0.00 | 0.554 | 0.632 | 0.500 | 0 |  | 0.180 |
| `pm_fx_oe_share` | 1.00 | 0.08 | 0.474 | 0.442 | 0.500 | 0 |  | 0.150 |
| `pm_fx_sensible_loss_share` | 1.00 | 0.00 | 0.573 | 0.707 | 0.500 | 0 |  | 0.245 |
| `pm_fx_max_unexpl` | 1.00 | 0.22 | 0.447 | 0.341 | 0.500 | 0 |  | 0.160 |
| `pm_fx_n_unexpl_strong` | 1.00 | 0.60 | 0.459 | 0.377 | 0.500 | 0 |  | 0.190 |
| `pm_fx_top5_unexpl` | 1.00 | 0.59 | 0.447 | 0.339 | 0.500 | 0 |  | 0.085 |
| `pm_fx_abs_ppm` | 1.00 | 0.00 | 0.417 | 0.273 | 0.500 | 0 |  | 0.170 |
| `pm_fx_abs_mda` | 1.00 | 0.00 | 0.382 | 0.158 | 0.500 | 0 |  | 0.330 |
| `pm_fx_mda_mad` | 1.00 | 0.00 | 0.426 | 0.281 | 0.500 | 0 |  | 0.325 |
| `pm_fx_chance_share` | 1.00 | 0.00 | 0.452 | 0.340 | 0.500 | 0 |  | 0.400 |
| `pm_fx_excess_share` | 1.00 | 0.00 | 0.602 | 0.803 | 0.500 | 0 |  | 0.330 |
| `pm_fx_n_expl_per_peak` | 1.00 | 0.00 | 0.452 | 0.312 | 0.500 | 0 |  | 0.255 |
| `pm_fx_int_share_hi` | 0.99 | 0.01 | 0.533 | 0.617 | 0.500 | 0 |  | 0.206 |
| `pm_fx_rdbe_over_share` | 1.00 | 0.45 | 0.459 | 0.368 | 0.500 | 0 |  | 0.275 |
| `pm_fx_need_hetero_share` | 0.90 | 0.00 | 0.538 | 0.619 | 0.500 | 0 |  | 0.326 |
| `pm_fx_need_n_share` | 0.89 | 0.00 | 0.516 | 0.560 | 0.500 | 0 |  | 0.262 |
| `pm_fx_need_sp_share` | 0.22 | 0.10 | 0.529 | 0.634 | 0.500 | 0 |  | 0.141 |
| `pm_fx_need_halogen_share` | 0.24 | 0.07 | 0.542 | 0.592 | 0.500 | 0 |  | 0.146 |
| `pm_ev_hexose_net` | 1.00 | 0.94 | 0.513 | 0.544 | 0.501 | 11 | 0.531 | 0.070 |
| `pm_ev_hexose_miss` | 1.00 | 0.99 | 0.504 | 0.515 | 0.499 | 10 | 0.455 | 0.085 |
| `pm_ev_sugar_other_net` | 1.00 | 0.78 | 0.518 | 0.542 | 0.506 | 15 | 0.657 | 0.200 |
| `pm_ev_sugar_other_miss` | 1.00 | 0.98 | 0.510 | 0.522 | 0.497 | 20 | 0.451 | 0.175 |
| `pm_ev_acyl_net` | 1.00 | 0.78 | 0.511 | 0.515 | 0.508 | 15 | 0.700 | 0.215 |
| `pm_ev_sp_oxo_net` | 1.00 | 0.96 | 0.505 | 0.511 | 0.504 | 4 | 0.831 | 0.025 |
| `pm_ev_carboxyl_net` | 1.00 | 0.89 | 0.523 | 0.549 | 0.510 | 53 | 0.570 | 0.105 |
| `pm_ev_carbonyl_net` | 1.00 | 0.97 | 0.511 | 0.529 | 0.505 | 12 | 0.639 | 0.105 |
| `pm_ev_aryl_methoxy_net` | 1.00 | 0.91 | 0.524 | 0.536 | 0.517 | 36 | 0.672 | 0.085 |
| `pm_ev_methanol_net` | 1.00 | 0.97 | 0.511 | 0.514 | 0.512 | 14 | 0.810 | 0.025 |
| `pm_ev_ethyl_net` | 1.00 | 0.92 | 0.508 | 0.504 | 0.509 | 12 | 0.762 | 0.040 |
| `pm_ev_acetyl_net` | 1.00 | 0.91 | 0.511 | 0.522 | 0.508 | 38 | 0.579 | 0.125 |
| `pm_ev_acetyl_miss` | 1.00 | 0.97 | 0.486 | 0.480 | 0.486 | 118 | 0.456 | 0.240 |
| `pm_ev_ammonia_net` | 1.00 | 0.95 | 0.512 | 0.507 | 0.512 | 22 | 0.693 | 0.065 |
| `pm_ev_alkylamine_net` | 1.00 | 0.92 | 0.518 | 0.516 | 0.517 | 26 | 0.747 | 0.015 |
| `pm_ev_indole_net` | 0.95 | 0.78 | 0.508 | 0.508 | 0.508 | 26 | 0.603 | 0.103 |
| `pm_ev_amine_ion_net` | 0.95 | 0.86 | 0.528 | 0.528 | 0.524 | 45 | 0.682 | 0.126 |
| `pm_ev_prenyl_net` | 1.00 | 0.96 | 0.508 | 0.506 | 0.507 | 11 | 0.737 | 0.010 |
| `pm_ev_water_net` | 1.00 | 0.73 | 0.539 | 0.573 | 0.524 | 78 | 0.611 | 0.190 |
| `pm_ev_aryl_oxy_net` | 1.00 | 0.76 | 0.532 | 0.555 | 0.519 | 85 | 0.581 | 0.250 |
| `pm_ev_agree_total` | 1.00 | 0.72 | 0.683 | 0.756 | 0.648 | 231 | 0.734 | 0.480 |
| `pm_ev_conflict_total` | 1.00 | 0.26 | 0.343 | 0.255 | 0.391 | 231 | 0.327 | 0.260 |
| `pm_ev_conflict_max` | 1.00 | 0.26 | 0.370 | 0.307 | 0.401 | 175 | 0.293 | 0.260 |
| `pm_ev_n_conflict` | 1.00 | 0.53 | 0.373 | 0.293 | 0.415 | 156 | 0.301 | 0.205 |
| `pm_ev_n_agree` | 1.00 | 0.82 | 0.643 | 0.708 | 0.610 | 158 | 0.757 | 0.410 |
| `pm_ev_agree_share` | 0.81 | 0.66 | 0.712 | 0.808 | 0.665 | 227 | 0.723 | 0.316 |
| `pm_ev_miss_total` | 1.00 | 0.70 | 0.480 | 0.506 | 0.466 | 265 | 0.452 | 0.150 |
| `pm_ev_loss_formula_conflict` | 1.00 | 0.88 | 0.454 | 0.363 | 0.500 | 0 |  | 0.145 |
| `pm_ev_ion_formula_conflict` | 1.00 | 0.85 | 0.472 | 0.419 | 0.500 | 0 |  | 0.095 |
| `pm_ev_water_chain_deficit` | 1.00 | 0.79 | 0.458 | 0.429 | 0.471 | 86 | 0.376 | 0.120 |
| `pm_ev_sugar_mass_gap` | 1.00 | 0.95 | 0.479 | 0.452 | 0.495 | 26 | 0.425 | 0.130 |
| `pm_ev_floor_deficit` | 0.98 | 0.93 | 0.482 | 0.447 | 0.500 | 0 |  | 0.136 |
| `pm_ev_terpenoid_fsp3` | 0.92 | 0.62 | 0.572 | 0.581 | 0.553 | 132 | 0.634 | 0.207 |
| `pm_ad_cat_noh_base` | 0.16 | 0.97 | 0.493 | 0.481 | 0.502 | 1 | 0.650 | 0.062 |
| `pm_ad_deprot_acid_gap` | 0.40 | 0.18 | 0.389 | 0.318 | 0.416 | 129 | 0.397 | 0.425 |
| `pm_ad_anion_noh_acid` | 0.08 | 0.96 | 0.482 | 0.493 | 0.467 | 10 | 0.372 | 0.232 |
| `pm_ad_anion_no_donor` | 0.08 | 0.80 | 0.441 | 0.443 | 0.480 | 14 | 0.444 | 0.583 |
| `pm_ad_dehyd_site_deficit` | 0.03 | 0.33 | 0.277 | 0.109 | 0.382 | 12 | 0.343 |  |
| `pm_ad_ion_impossible` | 1.00 | 0.99 | 0.498 | 0.488 | 0.500 | 0 |  | 0.030 |
| `pm_ad_neg_seen_base_only` | 0.46 | 0.89 | 0.460 | 0.432 | 0.480 | 57 | 0.437 | 0.253 |
| `pm_ad_neg_absent_acid` | 0.54 | 0.86 | 0.444 | 0.447 | 0.449 | 92 | 0.398 | 0.288 |
| `pm_ad_pos_absent_base` | 0.05 | 0.85 | 0.442 | 0.368 | 0.488 | 9 | 0.469 | 0.467 |
| `pm_pool_log_size` | 1.00 | 0.00 | 0.500 | 0.500 | 0.500 | 0 |  | 0.565 |
| `pm_pool_n_formulas` | 1.00 | 0.00 | 0.500 | 0.500 | 0.500 | 0 |  | 0.145 |
| `pm_pool_formula_share` | 1.00 | 0.00 | 0.510 | 0.670 | 0.500 | 0 |  | 0.145 |

No pair of live features reaches an absolute Spearman of 0.97 (`redundancy.csv` is empty).

### Reading the table

- **Mass.** `pm_mass_abs_z` puts the truth ahead of 94.8% of other-formula decoys. The pooling unit is the adduct, not the spectrum: precursor m/z within one adduct of one molecule spreads by 0.2 ppm, between molecules by 1.3 ppm, and the errors of two adducts are nearly independent (correlation 0.20 for [M+H]+ against [M+Na]+, 0.00 between polarities). `pm_mass_ppm` and `pm_mass_ppm_raw` are signed and have no direction on their own.
- **Isotopes.** The precursor M+1 ratio carries no usable signal here: measured/theoretical runs from 0.40 to 1.12 (10th to 90th percentile) because the isolation window clips it, and no assumed transmission between 0.8 and 1.0 rescued it. Only the A+2 window (Cl, Br, S) survives; `pm_iso_heavy_match` reaches 0.79 on the 123 molecules where formulas disagree about it.
- **Formula-level explanation.** The plain explained-intensity share is weak (0.608) because the shared window (10 ppm with a 3 mDa floor) is about six times wider than the instrument's fragment error at low m/z. Weighting each explanation by a calibrated error model (`pm_fx_soft_share`) lifts it to 0.853; `pm_fx_abs_mda` alone reaches 0.842.
- **Evidence against groups.** The per-chemistry columns are sparse (most are 0 for over 90% of pairs), so their pool-wide AUCs sit near 0.5; where they vary among isomers most reach 0.60 to 0.83, on 4 to 85 molecules each, which is too few to rank them. The bounded summaries over the whole map are the strongest isomer features of the family: `pm_ev_agree_share` 0.665, `pm_ev_agree_total` 0.648, `pm_ev_n_agree` 0.610, `pm_ev_conflict_total` 0.391 (0.609 inverted).
- **Adducts against sites.** `pm_ad_deprot_acid_gap` (0.416, i.e. 0.584 inverted) and `pm_ad_neg_absent_acid` (0.449) are the usable ones. The rest fire on few molecules.
- **Source shift.** `pm_ev_agree_total`, `pm_ev_n_agree`, `pm_ad_deprot_acid_gap`, `pm_ad_anion_no_donor`, `pm_ad_pos_absent_base` and `pm_pool_log_size` differ most between natural-product and Enveda-180 queries (KS 0.41 to 0.58). Natural products show more of the mapped chemistry; that is expected, and the hidden test is natural-product-like.

## Facts measured on the way

1. **Fragment error is constant in Da below m/z 300, not in ppm.** True-formula assignments sit +0.5 mDa high in positive mode (6.7 ppm below m/z 100, 1.7 ppm at 200-300) and at about 0 in negative mode, with a MAD of 0.35 to 0.6 mDa up to m/z 200. F2 confirmed +0.44 mDa and found the spread depends on raw counts; F5 measured timsTOF fragments 0.55 mDa above Orbitrap references. The value is the electron mass.
2. **The hosts say the rerun test was corrected for an electron-mass error** (discussion 746954, reported by F2; not read by the F4 agent). So the positive-mode offsets seen in the sample may be absent in the hidden test. `Params.electron_offset` switches both the precursor and the fragment offset; `compute.detect_electron_offset(spectra)` decides label-free from molecules seen in both polarities (+0.547 mDa on the sample, n = 175; +0.347 mDa on the placeholder, n = 97). **It has to be called on the hidden `test.parquet` at run time and passed to `compute`; nothing calls it automatically.**
3. **Radical fragments are real on this instrument.** About 10% of true-formula fragment intensity is explained only by odd-electron sub-formulas, with mass errors as tight as the even-electron ones. SIRIUS's list of eight allowed radical losses covers 0.3% of it, so the list was not used.
4. **13C satellites are 13.5% of fragment peaks** (6% of intensity) at the 1% floor and only 54% of them find a sub-formula by chance; they are removed before explanation.
5. **A fragment lock mass does not work.** The precursor residual and the median fragment residual of the same spectrum correlate at 0.05 (positive) and 0.14 (negative), so fragments cannot recalibrate the precursor.
6. **Hexose evidence is clean where it exists.** With a detector at strength 0.3 or more, the true structure agrees in 17 molecules and conflicts in 6; decoys agree in 37 pairs and conflict in 241.

## Tried and dropped (50 rows, reasons in `status.py`)

- **Redundant, absolute Spearman 0.97 or more (8):** `pm_mass_abs_ppm`, `pm_mass_chi2`, `pm_mass_abs_z_core`, `pm_iso_m1_abs_logratio`, `pm_iso_m2_abs_err`, `pm_iso_m2m1_err`, `pm_fx_int_share_min`, `pm_ev_loss_formula_share`.
- **A constant multiple of another feature within a molecule (2):** `pm_mass_n_within`, `pm_pool_formula_count`.
- **No signal (9):** `pm_iso_m1_err`, `pm_iso_m1_abs_err`, `pm_iso_pattern_dist`, `pm_ev_sugar_type_gap`, `pm_ev_co_chain_deficit`, `pm_ev_peptide_net`, `pm_ad_cat_ratio_base`, `pm_ad_polarity_ratio_site`, `pm_iso_c_est_abs_err`.
- **Mechanism contradicted by the data (2):** `pm_ad_cat_no_chelate` (41 of 67 truths with a sodium or potassium adduct have no O-C-C-O pair), `pm_ev_aromatic_net` (wrong direction: C7H7+ and C6H5+ also form from alicyclic polyenes).
- **Input dropped by its owner (3):** `pm_ad_anion_ratio_acid` (F1), `pm_iso_c_est_err` and `pm_ev_sugar_chain_gap` (F2; the latter replaced by `pm_ev_sugar_mass_gap`).
- **Per-chemistry columns folded or cut (26):** chemistries that vary among isomers in fewer than about 10 sample molecules were folded into `sugar_other`, `acyl` and `sp_oxo`, or cut as columns (`n_arom`, `halogen`, `thio`); reverse ("miss") columns without signal were cut (`methyl_rad`, `so2`, `indole`, `carboxyl`). Every entry of the map still feeds the bounded summaries.

Not implemented after a check: a fragment lock mass (fact 5); adduct-reconciled masses (the hosts cleaned adduct labels); loss plausibility by a fragmentation tree (a formula-level tree adds nothing once a peak is explained: if A is explained and B = A - H2O exists, B is explained too); a CH2-ladder against rotatable bonds (wrong direction).

## Dependence on other families

All 81 features ran on real inputs. Columns read, all present in the owners' `FEATURE_NAMES` on 2026-10-09:

- F1: `qa_cmp_has_{mh,mnh4,mna,mk,mh_neg,mfa,mcl}`, `qa_cmp_n_pos`, `qa_cmp_n_neg`; `calibration.json` (`offset_ppm`, `mad_ppm`, `n`, `reliable`).
- F2: `qc_nl_<id>` and `qc_ion_<id>` for the 80 mapped ids, `qc_iso_m1_ratio`, `qc_iso_m2_ratio`, `qc_iso_frag_m2`, `qc_chain_h2o_n`, `qc_chain_sugar_mass`, `qc_sf_min_n`, `qc_sf_min_o`, `qc_ev_terpenoid`.
- F3: `cs_n_<id>` for 65 substructure ids, `cs_ion_n_basic_n`, `cs_ion_acid_class`, `cs_ion_n_hbd`, `cs_sk_fsp3`, `cs_f_n_n`, `cs_f_n_o`.

The five features that read F2 columns outside the charter's interface list (`pm_iso_frag_heavy_net`, `pm_ev_water_chain_deficit`, `pm_ev_sugar_mass_gap`, `pm_ev_floor_deficit`, `pm_ev_terpenoid_fsp3`) go NaN if F2 stops returning those columns; the request to keep them is in CLAIMS.md.

## Sources and licences

No code was copied. Ideas, with the licence of the source:

- MIST sub-formula labelling, Goldman et al. 2023, `samgoldman97/mist`, MIT: cross product of element counts with an RDBE filter, nearest-mass assignment. The engine here differs (heavy-atom grid, hydrogen solved per peak).
- SIRIUS fragmentation-tree scoring, Böcker and Dührkop 2016, J. Cheminform. 8:5, CC BY 4.0: loss plausibility rules (carbon-only, nitrogen-only, C2O, C4O, C3H2, C5H2, C7H2), the mass-deviation weight, the fragment RDBE prior.
- Seven Golden Rules, Kind and Fiehn 2007, BMC Bioinformatics 8:105: isotope-pattern check.
- msbuddy (Apache-2.0) and MetFrag (LGPL per the research notes, not verified by the F4 agent): considered for scoring terms; nothing adopted beyond what the two sources above already give.
- Electrospray adduct rules: Cech and Enke 2001; Sugimura et al. 2015 (nitrogen-oxygen rule); Costalunga et al. 2024 (sodium adduct prediction); Cai and Cole 2002 (anion adducts). Fragmentation rules for the map: the references listed in `evmap.py`. These were cited from memory and from search summaries; the papers were not opened, so page-level claims should be checked before they are quoted anywhere.

## Open questions and things not verified

1. **Weights in `evmap.py` are defaults, not measurements.** F2's report has detector lifts; the weights should be refitted from them or learned by the ranker through the per-chemistry columns.
2. **Rare chemistries are untested by data.** Sulfate, phosphate, HexNAc and malonyl never vary among isomers on the sample; they are verified by synthetic tests only and enter through `pm_ev_sp_oxo_net`, `pm_ev_sugar_other_net`, `pm_ev_acyl_net` and the summaries.
3. **Small-n AUCs.** Every per-chemistry `auc_var_iso` rests on 4 to 85 molecules. None of them is a reason to prefer one chemistry over another.
4. **The pool is not the hidden pool.** Decoys are training structures within 10 ppm (median 12 same-formula decoys). `pm_pool_*` and the absolute level of every AUC will differ against PubChem or COCONUT pools; `pm_pool_formula_share` is flagged `prior=True` and should be ablated with the priors.
5. **Calibration at run time** (fact 2) is the largest risk to the mass features: an unremoved or wrongly removed 2 ppm offset is more than two sigmas.
6. **F2's M+2 pooling** takes the maximum over positive, non-potassium spectra; `pm_iso_heavy_missing` gates on the M+1 of possibly another spectrum. The gate follows F2's own finding but was not checked per spectrum.

## Addendum 2026-10-11: sourcing and chemistry validation

Written by the orchestrator from the loose-ends agent's working notes and tables; the agent was cut off before it wrote this section. The full sourcing and chemistry tables are in [../LOOSE_ENDS.md](../LOOSE_ENDS.md). Of the 81 `pm_` ranker columns, 61 are bit-identical in the rebuilt sample matrices; 20 `pm_ev_` columns changed on purpose.

**The evidence map was revised on real carriers, and its weights are now measured.** Carriers of each group were drawn from all training structures (6,721 pseudo-molecules, 42,169 spectra, seed 20261010; mostly other high-resolution instruments, because training has almost no timsTOF carriers of the rare groups). Membership was revised (members were removed from 18 entries, and 4 entries were added for F2's new hydroxycinnamoyl ions; 84 entries now), and default weights were replaced by measured log-likelihood ratios (`fit_weights.py`, `validation_weights.csv`, `measured_weights.py`; `USE_MEASURED_WEIGHTS = True` in `evmap.py`). This answers open question 1 above.

Effect on the sample, auc_isomer, before to after: `pm_ev_agree_share` 0.665 to 0.676; `pm_ev_agree_total` 0.648 to 0.648; `pm_ev_conflict_total` 0.391 to 0.365; `pm_ev_conflict_max` 0.401 to 0.385; `pm_ev_n_conflict` 0.415 to 0.396 (lower is better for the three conflict columns); `pm_ev_n_agree` 0.610 to 0.610. With the revised membership and the old default weights the first three were 0.673, 0.647 and 0.369, so membership moved the numbers and the measured weights added about 0.003. The weights are constants derived from labels of training structures; they are not fitted per fold.

`pm_ev_agree_total` and `pm_ev_agree_share` now correlate at 0.974 on the sample (0.968 before). Both are kept and each says why in its note.

**One mapping the data do not support.** The formaldehyde loss is mapped to aryl methyl ethers and methylenedioxy groups, but on timsTOF it fires for 2.0% of those carriers against 3.4% of controls. It does track a primary alcohol, for which F3 has no id. The entry keeps its membership at the floor weight.

**Rare chemistries.** Sulfate, phosphate, N-acetylhexosamine and malonyl paths are now measured on real carriers from other instruments. They are still unmeasured on timsTOF, so open question 2 is narrowed, not closed.

**Sources corrected.** Sugimura et al. is Eur J Mass Spectrom 2015, 21(5):725-731. Costalunga et al. is Anal Chim Acta 2022, 1204:339402, not 2024. The reference list in `evmap.py` was rewritten with verified bibliographic data, and entries read only as abstracts are marked so. Thread 746954 is a Kaggle staff post, not a post by the hosts.

**Tolerance.** At 8 ppm, 44 of the 81 features change, in a median 0.05% of rows. Four formula-level shares gain about 0.01 in auc_all and none loses 0.005. The shared default stays at 10 ppm with a 3 mDa floor because F2 loses evidence at 8 ppm.
