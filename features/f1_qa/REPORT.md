# F1 (`qa_`) report: acquisition, precursor, spectrum shape, energy series

Written 2026-10-09. Every number below was run on the 400-molecule local sample (`features.common.sample`, build seed 20261009: 200 `enveda-np-examples` and 200 `enveda-180` pseudo-molecules, 1,876 spectra) unless another set is named. They are sample diagnostics, not MRR@25, and two Enveda sources inside `train.parquet` are not the hidden test. Python 3.11, numpy, pandas, scipy; RDKit 2026.03.3 only in `validate.py`.

## Status

| | |
| --- | --- |
| Returned columns (`FEATURE_NAMES`) | 73: 71 ranker features (`RANKER_FEATURES`, all `verified_local`: ran on the sample, tests pass) and 2 `interface` columns for F4 (`qa_cmp_has_mk`, `qa_cmp_has_mcl`) |
| Dropped rows kept in `specs.py` | 26, each with its reason in `notes` |
| By group | composition 18 (2 of them interface), precursor 6, signal 10, shape 24 (12 per polarity), breakdown 11, agreement 4 |
| Tests | 62 pass (`python -m pytest features/f1_qa/tests -q`) |
| Cost | 2.3 to 6.4 ms per molecule, one core, on a machine shared with four other agents (`low`); 4.5 ms on the placeholder test |
| Placeholder test | `compute` runs unchanged: 400 x 73, no infinities, no all-NaN column |
| Inputs | eight test columns only; no candidate, library, label or RDKit |

Files: `specs.py` (ledger rows and the shared vocabulary in its docstring), `compute.py`, `calibrate.py` with `calibration.json` and `calibration_detail.json`, `validate.py` (diagnostics; the only file that reads labels besides `calibrate.py`), `tests/test_f1_qa.py`.

Log:

- `specs.py` written with 93 planned features and claimed in the ledger and CLAIMS.md.
- `calibration.json` written first, for F4.
- `compute.py`, tests, first diagnostics pass.
- After diagnostics: 26 rows dropped, three slopes redefined on a fixed energy pair, six features added (`survival_low` for both polarities, `protonated_share`, `wmz_low`, `entropy_low`, `cos_mid_high`).
- After the charter added the `interface` status: `qa_cmp_has_mk` and `qa_cmp_has_mcl` moved to it; `RANKER_FEATURES` added to `compute.py`.

## What the data look like (checked before designing)

1. **Energies.** `enveda-180`: single spectra at 20, 40, 60 eV plus a merged 20/40/60. `enveda-np-examples`: singles at 20, 35, 40, 50, 60, 80 (one at 15) and merged sets 20/50 (174 spectra), 20/40/60/80 (82), 20/40/60 (58), 0/20/40/60/80 (11). 62 of the 200 natural-product molecules have merged spectra only, mostly a lone 20/50; 97 of 200 have no adduct with two single energies. The hosts describe that source as processed like the test, so energy-series features must expect about half coverage.
2. **A merged spectrum is the raw-count sum of its single-energy spectra.** For the 218 merged spectra whose energies all exist as singles of the same adduct, the cosine between the merged spectrum and the sum of (normalised intensity x `base_peak_intensity`) over those singles has median 1.000 (10th percentile 0.999 for `enveda-180`, 0.965 for `enveda-np-examples`). The enveda-180 extraction code sums intensity per m/z across energies. Pooling a merged spectrum with its singles counts the same ions twice; `qa_cmp_n_independent` counts spectra without such "redundant merged" rows.
3. **Raw peak count measures signal, floored counts do not.** The weakest recorded peak sits near 9 raw counts in both sources (1st percentile 9, median 24 to 28), so the number of peaks with no floor follows `base_peak_intensity` (Spearman 0.67 and 0.61 per source), while the count at 1% of base peak does not (-0.04, -0.01). Hence the raw count is a signal feature and shape features use the 1% and 5% floors. Where the 9-count threshold comes from is not documented in the code read.
4. **Precursor survival saturates above 20 eV.** Survival yield at 20 eV has median 0.12 for `[M+H]+` and a maximum of 0.47; at 40 eV the median is 0.00. No sample molecule keeps half of its precursor at 20 eV, so the characteristic energy (the 50% crossing) lies below the lowest energy measured and cannot be bracketed.
5. **The MS2 precursor peak agrees with the `precursor_mz` column**: median difference -0.3 ppm; 96.5% of precursor peaks at or above 1% intensity lie within 10 ppm and 98.5% within 20 ppm. The precursor window is therefore twice the fragment window.
6. **Polarities are different measurements.** For one molecule at one energy, `[M+H]+` against `[M-H]-`: Spearman 0.59 for survival, 0.52 for the weighted mean m/z, 0.25 for entropy, 0.30 for peak count (214 pairs). Shape features are split by polarity instead of pooled.
7. **Replicates do not occur**: one molecule of 400 has two spectra of the same adduct and energy. No replicate-consistency feature was built.

## Precursor calibration (for F4)

`python -m features.f1_qa.calibrate` writes `calibration.json` and `calibration_detail.json`. Labels are used here only; feature code never reads them. Unit: one (molecule, adduct) pair, represented by the median precursor m/z of its spectra, because spectra of one pair share nearly the same precursor value. Error = observed minus theoretical (`chem.ion_mz` of the label formula mass).

| Adduct | offset ppm | MAD ppm | offset mDa | MAD mDa | n pairs | n spectra | reliable (n >= 20) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `[M+H]+` | +2.112 | 0.600 | +0.700 | 0.202 | 351 | 1111 | yes |
| `[M+NH4]+` | +1.084 | 0.917 | +0.554 | 0.452 | 33 | 90 | yes |
| `[M+Na]+` | +1.551 | 0.687 | +0.609 | 0.235 | 65 | 89 | yes |
| `[M-H2O+H]+` | +2.363 | 0.812 | +0.595 | 0.145 | 17 | 19 | no |
| `[M-2H2O+H]+` | +2.192 | 1.119 | +0.611 | 0.192 | 6 | 7 | no |
| `[M+K]+` | +0.690 | 1.227 | +0.345 | 0.547 | 16 | 19 | no |
| `[M-H]-` | +0.606 | 0.757 | +0.202 | 0.263 | 169 | 418 | yes |
| `[M+CH2O2-H]-` | +0.304 | 0.903 | +0.123 | 0.503 | 45 | 115 | yes |
| `[M+Cl]-` | -0.237 | 0.790 | -0.112 | 0.450 | 5 | 7 | no |
| `[M-H2O-H]-` | -5.012 | 0 | -0.752 | 0 | 1 | 1 | no |
| positive, all | +2.011 | 0.680 | +0.667 | 0.229 | 488 | | |
| negative, all | +0.510 | 0.793 | +0.176 | 0.292 | 220 | | |

`calibration.json` is `{adduct: {offset_ppm, mad_ppm, n, offset_mda, mad_mda, p05_ppm, p95_ppm, n_spectra, reliable}}`; its top-level keys are adducts only. For the five adducts with fewer than 20 pairs use the polarity row.

Findings:

1. **The positive-mode error is constant in Da, not in ppm.** By precursor m/z tercile (134-315, 315-385, 385-1127) the positive offset is +0.61, +0.75, +0.69 mDa, while in ppm it falls 2.36, 2.12, 1.50 (Spearman of ppm with m/z -0.36, of mDa with m/z +0.10). Negative mode shows no drift (+0.16, +0.20, +0.18 mDa). For positive adducts `offset_mda` is the better correction.
2. **The positive-negative difference is the electron mass, and it can be measured without labels.** For the 175 sample molecules seen in both polarities, neutral mass from positive adducts minus neutral mass from negative adducts has median +0.547 mDa (MAD 0.36; +0.447 on `enveda-180`, +0.565 on `enveda-np-examples`). The electron mass is 0.5486 mDa. `calibrate.polarity_gap(spectra)` computes this on any test-schema frame.
3. **Both sources agree**: positive +0.698 mDa (`enveda-180`) and +0.629 (`enveda-np-examples`); negative +0.235 and +0.140.
4. **Fragments carry the same shift**, since the MS2 precursor peak agrees with the `precursor_mz` column. F2 owns the fragment calibration.

Caveat, stated plainly: this is 400 molecules from two Enveda sources inside `train.parquet`. Kaggle staff fixed an electron-mass error in the rerun test data (thread 746954), and nothing says `train.parquet` was corrected. If the fix covers precursors, the hidden test's positive offset would be near the negative one (about +0.18 mDa, +0.5 ppm at m/z 350), not +2.1 ppm. Run `polarity_gap` on the hidden test inside the notebook and choose the positive offset from its result: about +0.55 mDa means use this table, about 0 means use the negative-mode value for both polarities. A public notebook hard-codes a -1.5 ppm correction; that is neither value measured here.

`MassTol` has one `precursor_offset_ppm`. `qa_prec_neutral_mass` honours it (divides the precursor m/z by 1 + offset), but one ppm number cannot express a per-polarity Da offset; see "Shared code".

## Design

The vocabulary is defined once in the `specs.py` docstring. The choices that matter:

- **Independent spectra**: all spectra minus redundant merged ones (finding 2).
- **Body of a spectrum**: peaks read with preset `raw`, cut at precursor m/z + 2 fragment windows (the isotope region above the precursor is F2's), renormalised, then floored at 1% or 5%. The floor is applied after summation so that a composite is floored as one spectrum.
- **Primary ion per polarity**: `[M+H]+`, else `[M+NH4]+`, the water-loss ions, `[M+Na]+`, `[M+K]+`; `[M-H]-`, else `[M-H2O-H]-`, formate, chloride. Shape features describe the primary ion and exist once per polarity (finding 6).
- **Composite**: one energy-integrated spectrum per adduct: the merged spectrum with most energies if there is one, else the raw-count sum of the adduct's spectra. Every molecule gets shape features this way, including the merged-only ones. `qa_shp_*_ce_mean` records which energies went in.
- **Reference series**: the adduct with the most distinct single energies. Breakdown features read it at three fixed bands, low (nearest 20 eV in [10, 25]), mid (nearest 40 in (25, 45]) and high (nearest 60 in (45, 70]), so a value means the same energy for every molecule. `qa_brk_ref_pos` and `qa_brk_ref_protic` say which kind of ion it is.
- **Survival near 20 eV** (`qa_shp_{pos,neg}_survival_low`) has two routes: a single-energy spectrum, or a merged spectrum whose lowest energy is near 20 eV, corrected by the summed ion current. Derivation and check are under "Targeted validation".
- One energy only: levels at that band are defined, slopes and `cos_mid_high` are NaN. Merged only: the breakdown group is NaN except `qa_brk_n_energies = 0`; the shape group and `survival_low` still work.

## Diagnostics

`python -m features.f1_qa.validate` (writes `data/fe_sample/cache_f1/diagnostics.csv`, `property_correlations.csv`, `redundancy_090.csv`). Columns:

- **KS source**: `diagnose.source_shift`, natural-product against Enveda-180 queries.
- **Nearest**: the other `qa_` column (live or dropped) with the highest absolute Spearman, at least 25 molecules in common. No two live columns reach 0.97; the highest live pairs are `n_spectra` / `n_independent` 0.966 (they differ exactly for molecules with redundant merged spectra, which is the point), `shp_pos_n_peaks_f05` / `shp_pos_entropy` 0.942, `shp_pos_n_peaks_f05` / `shp_pos_top1_share` 0.926.
- **Drop-one**: Spearman across molecules between the feature on all spectra and on all but one random spectrum (molecules with two or more spectra, seed 0).
- **Split-half**: Spearman between the feature on two disjoint random halves of a molecule's spectra (seed 0), with the number of molecules where both halves give a value. The halves usually hold different energies and often different adducts, so this is a hard test of "molecule, not acquisition". It is not meaningful for counts and energy context (`cmp` group, `*_ce_mean`, `brk_n_energies`), which describe the acquisition by design, and it cannot be computed for features that need a mid and a high energy in each half (blank or n under 20).
- **Best label property**: the structure property, out of 37 computed from the label SMILES and formula (element counts and ratios, rings plus double bonds, aromatic rings and atom share, fraction sp3, rotatable bonds, sugar rings, acid, amine, ester and similar group counts), with the largest absolute Spearman averaged within source; then the same correlation after removing rank dependence on mass. Within-source averaging matters because the two sources differ in chemistry. With 37 properties tried, an absolute value under about 0.2 is not evidence.

| Feature | Coverage | Unique | KS source | Nearest qa_ column (abs rho) | Drop-one | Split-half (n) | Best label property (rho within source / partial on mass) |
| --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| **composition** | | | | | | | |
| `qa_cmp_n_spectra` | 1.000 | 15 | 0.28 | `cmp_n_independent` (0.97) | 1.00 | 0.88 (374) | n_o (+0.25 / +0.07) |
| `qa_cmp_n_independent` | 1.000 | 14 | 0.28 | `cmp_n_spectra` (0.97) | 0.96 | 0.88 (374) | n_o (+0.23 / +0.09) |
| `qa_cmp_n_adducts` | 1.000 | 7 | 0.26 | `cmp_both_polarities` (0.83) | 0.87 | 0.75 (374) | n_amine_aliph (-0.28 / -0.25) |
| `qa_cmp_n_pos` | 1.000 | 11 | 0.35 | `cmp_n_spectra` (0.78) | 0.96 | 0.43 (374) | has_basic_n (-0.13 / -0.03) |
| `qa_cmp_n_neg` | 1.000 | 8 | 0.17 | `cmp_both_polarities` (0.80) | 0.96 | 0.62 (374) | o_per_c (+0.35 / +0.34) |
| `qa_cmp_both_polarities` | 1.000 | 2 | 0.15 | `cmp_n_adducts` (0.83) | 0.85 | 0.69 (374) | o_per_c (+0.29 / +0.30) |
| `qa_cmp_has_mh` | 1.000 | 2 | 0.12 | `cmp_pos_no_protonated` (1.00) | 0.78 | 0.40 (374) | n_sugar (-0.31 / -0.26) |
| `qa_cmp_has_mnh4` | 1.000 | 2 | 0.15 | `sig_protonated_share` (0.60) | 0.88 | 0.70 (374) | has_n (-0.32 / -0.38) |
| `qa_cmp_has_mna` | 1.000 | 2 | 0.18 | `sig_protonated_share` (0.69) | 0.82 | 0.21 (374) | n_amine_aliph (-0.12 / -0.11) |
| `qa_cmp_has_mk` (interface) | 1.000 | 2 | 0.06 | `sig_logratio_na_h` (0.62) | 0.93 | 0.10 (374) | n_carbonyl (+0.17 / +0.18) |
| `qa_cmp_has_mh_neg` | 1.000 | 2 | 0.10 | `cmp_neg_no_deprotonated` (1.00) | 0.92 | 0.56 (374) | has_acid (+0.39 / +0.41) |
| `qa_cmp_has_mfa` | 1.000 | 2 | 0.12 | `cmp_neg_no_deprotonated` (0.81) | 0.93 | 0.69 (374) | n_sugar (+0.28 / +0.18) |
| `qa_cmp_has_mcl` (interface) | 1.000 | 2 | 0.03 | `cmp_has_mk` (0.32) | 0.77 | 0.35 (374) | n_oh_aliph (+0.16 / +0.15) |
| `qa_cmp_n_dehydrated` | 1.000 | 4 | 0.09 | `sig_protonated_share` (0.38) | 0.97 | 0.47 (374) | rdbe (-0.18 / -0.12) |
| `qa_cmp_n_merged` | 1.000 | 8 | 0.21 | `cmp_n_adducts` (0.71) | 0.83 | -0.16 (374) | n_carbonyl (+0.16 / +0.11) |
| `qa_cmp_merged_only` | 1.000 | 2 | 0.30 | `shp_neg_ce_mean` (0.68) | 0.97 | 0.80 (374) | has_sugar (-0.21 / -0.00) |
| `qa_cmp_ce_min` | 1.000 | 6 | 0.14 | `cmp_n_merged` (0.56) | 0.80 | 0.11 (374) | has_n (-0.17 / -0.20) |
| `qa_cmp_ce_max` | 1.000 | 5 | 0.45 | `shp_pos_ce_mean` (0.92) | 0.96 | 0.55 (374) | rings (+0.27 / +0.14) |
| **precursor** | | | | | | | |
| `qa_prec_neutral_mass` | 1.000 | 400 | 0.36 | `prec_kmd_ch2` (0.70) | 1.00 | 1.00 (374) | mass (+1.00 / ) |
| `qa_prec_mass_spread_ppm` | 0.515 | 206 | 0.23 | `cmp_n_adducts` (0.33) | 0.90 | 0.66 (120) | has_sugar (-0.19 / -0.10) |
| `qa_prec_parity_odd` | 1.000 | 2 | 0.20 | `shp_neg_n_peaks_f01` (0.26) | 1.00 | 1.00 (374) | n_odd (+1.00 / +1.00) |
| `qa_prec_mass_defect` | 1.000 | 394 | 0.28 | `prec_rmd_ppm` (0.84) | 1.00 | 1.00 (374) | n_h (+0.90 / +0.91) |
| `qa_prec_rmd_ppm` | 1.000 | 400 | 0.12 | `prec_mass_defect` (0.84) | 1.00 | 1.00 (374) | h_frac_mass (+0.94 / +0.95) |
| `qa_prec_kmd_ch2` | 1.000 | 400 | 0.18 | `prec_neutral_mass` (0.70) | 1.00 | 1.00 (374) | mass (+0.69 / ) |
| **signal** | | | | | | | |
| `qa_sig_log_bpi_max` | 1.000 | 400 | 0.24 | `sig_log_tic_max` (0.94) | 0.93 | 0.68 (374) | o_per_c (-0.27 / -0.34) |
| `qa_sig_log_bpi_min` | 1.000 | 399 | 0.26 | `cmp_n_adducts` (0.57) | 0.93 | 0.65 (374) | has_basic_n (+0.32 / +0.36) |
| `qa_sig_log_tic_pos` | 0.935 | 374 | 0.22 | `sig_log_tic_max` (0.98) | 0.95 | 0.80 (315) | o_per_c (-0.27 / -0.29) |
| `qa_sig_log_tic_neg` | 0.502 | 201 | 0.15 | `sig_logratio_neg_pos` (0.61) | 0.97 | 0.74 (121) | n_sugar (-0.24 / -0.18) |
| `qa_sig_logratio_neg_pos` | 0.438 | 175 | 0.31 | `sig_log_tic_neg` (0.61) | 0.93 | 0.76 (93) | has_n (-0.25 / -0.31) |
| `qa_sig_protonated_share` | 0.935 | 80 | 0.39 | `sig_logratio_na_h` (0.86) | 0.92 | 0.58 (315) | has_n (+0.36 / +0.44) |
| `qa_sig_logratio_na_h` | 0.142 | 57 | 0.34 | `sig_protonated_share` (0.86) | 0.99 |  | arom_atom_frac (-0.40 / -0.18) |
| `qa_sig_log_floor_counts` | 1.000 | 158 | 0.10 | `shp_neg_ce_mean` (0.38) | 0.89 | 0.63 (374) | has_n (-0.17 / -0.12) |
| `qa_sig_dyn_range_max` | 1.000 | 400 | 0.27 | `sig_log_bpi_max` (0.82) | 0.94 | 0.65 (374) | has_n (+0.37 / +0.39) |
| `qa_sig_n_peaks_raw_max` | 1.000 | 340 | 0.18 | `sig_dyn_range_max` (0.61) | 0.92 | 0.63 (374) | rings (+0.39 / +0.23) |
| **shape** | | | | | | | |
| `qa_shp_pos_ce_mean` | 0.935 | 7 | 0.49 | `cmp_ce_max` (0.92) | 0.91 | 0.36 (315) | rings (+0.18 / +0.15) |
| `qa_shp_pos_n_peaks_f05` | 0.935 | 55 | 0.31 | `shp_pos_entropy` (0.94) | 0.92 | 0.62 (315) | has_n (-0.34 / -0.34) |
| `qa_shp_pos_entropy` | 0.935 | 374 | 0.37 | `shp_pos_n_peaks_f01` (0.98) | 0.94 | 0.72 (315) | has_n (-0.29 / -0.33) |
| `qa_shp_pos_top1_share` | 0.935 | 374 | 0.32 | `shp_pos_n_peaks_f05` (0.93) | 0.91 | 0.59 (315) | has_n (+0.30 / +0.32) |
| `qa_shp_pos_wmz_frac` | 0.935 | 374 | 0.14 | `brk_wmz_low` (0.81) | 0.82 | 0.25 (315) | n_sugar (-0.39 / -0.19) |
| `qa_shp_pos_band_lo` | 0.935 | 357 | 0.18 | `brk_wmz_mid` (0.64) | 0.92 | 0.65 (315) | n_h (+0.47 / +0.31) |
| `qa_shp_pos_band_mid` | 0.935 | 372 | 0.29 | `shp_pos_band_hi` (0.60) | 0.93 | 0.65 (315) | n_h (-0.18 / -0.14) |
| `qa_shp_pos_band_hi` | 0.935 | 284 | 0.24 | `shp_pos_max_gap_frac` (0.73) | 0.95 | 0.70 (315) | n_sugar (-0.28 / -0.08) |
| `qa_shp_pos_min_mz` | 0.935 | 355 | 0.32 | `shp_pos_band_lo` (0.48) | 0.91 | 0.47 (315) | rdbe (+0.33 / +0.32) |
| `qa_shp_pos_max_gap_frac` | 0.935 | 374 | 0.25 | `shp_pos_band_hi` (0.73) | 0.93 | 0.62 (310) | has_sugar (+0.23 / +0.05) |
| `qa_shp_pos_survival_low` | 0.810 | 288 | 0.26 | `shp_pos_survival` (0.97) | 0.93 | 0.50 (142) | has_basic_n (+0.31 / +0.35) |
| `qa_shp_pos_grass_share` | 0.935 | 366 | 0.17 | `sig_n_peaks_raw_max` (0.48) | 0.93 | 0.49 (315) | rings (+0.30 / +0.24) |
| `qa_shp_neg_ce_mean` | 0.502 | 9 | 0.39 | `cmp_merged_only` (0.68) | 0.94 | 0.29 (121) | n_sugar (+0.33 / +0.19) |
| `qa_shp_neg_n_peaks_f05` | 0.502 | 28 | 0.27 | `shp_neg_entropy` (0.92) | 0.96 | 0.58 (121) | n_s (+0.18 / +0.03) |
| `qa_shp_neg_entropy` | 0.502 | 201 | 0.31 | `shp_neg_n_peaks_f01` (0.93) | 0.96 | 0.68 (121) | n_s (+0.18 / +0.01) |
| `qa_shp_neg_top1_share` | 0.502 | 201 | 0.24 | `shp_neg_entropy` (0.87) | 0.95 | 0.56 (121) | n_s (-0.22 / -0.06) |
| `qa_shp_neg_wmz_frac` | 0.502 | 201 | 0.21 | `shp_neg_bp_mz_frac` (0.74) | 0.96 | 0.46 (121) | has_sugar (-0.18 / -0.06) |
| `qa_shp_neg_band_lo` | 0.502 | 162 | 0.11 | `shp_neg_wmz_frac` (0.59) | 0.99 | 0.75 (121) | mass (+0.32 / ) |
| `qa_shp_neg_band_mid` | 0.502 | 190 | 0.25 | `shp_neg_band_hi` (0.58) | 0.97 | 0.73 (121) | fsp3 (-0.23 / -0.19) |
| `qa_shp_neg_band_hi` | 0.502 | 155 | 0.20 | `shp_neg_max_gap_frac` (0.58) | 0.96 | 0.69 (121) | has_sugar (-0.19 / -0.09) |
| `qa_shp_neg_min_mz` | 0.502 | 200 | 0.19 | `shp_neg_band_lo` (0.58) | 0.97 | 0.61 (121) | n_c (+0.29 / +0.12) |
| `qa_shp_neg_max_gap_frac` | 0.497 | 199 | 0.19 | `shp_neg_band_hi` (0.58) | 0.93 | 0.64 (120) | has_sugar (+0.26 / +0.06) |
| `qa_shp_neg_survival_low` | 0.350 | 114 | 0.11 | `shp_neg_survival` (0.96) | 0.99 | 0.62 (36) | rings (+0.24 / +0.29) |
| `qa_shp_neg_grass_share` | 0.502 | 187 | 0.13 | `sig_log_tic_neg` (0.42) | 0.97 | 0.63 (121) | rings (+0.23 / +0.17) |
| **breakdown** | | | | | | | |
| `qa_brk_n_energies` | 1.000 | 6 | 0.47 | `cmp_n_ce_distinct` (0.99) | 0.90 | 0.36 (374) | n_sugar (+0.22 / +0.07) |
| `qa_brk_ref_pos` | 0.843 | 2 | 0.09 | `cmp_has_mh` (0.71) | 0.76 | 0.23 (303) | n_o (-0.17 / -0.21) |
| `qa_brk_ref_protic` | 0.843 | 2 | 0.15 | `cmp_pos_no_protonated` (0.70) | 0.91 | 0.52 (303) | n_sugar (-0.34 / -0.30) |
| `qa_brk_wmz_low` | 0.495 | 198 | 0.23 | `shp_pos_wmz_frac` (0.81) | 0.97 |  | n_sugar (-0.44 / -0.23) |
| `qa_brk_wmz_mid` | 0.825 | 330 | 0.28 | `brk_wmz_slope` (0.68) | 0.98 | 0.53 (61) | rdbe_per_c (+0.37 / +0.30) |
| `qa_brk_wmz_slope` | 0.743 | 297 | 0.21 | `brk_cos_mid_high` (0.72) | 0.90 |  | rot_per_heavy (+0.20 / +0.20) |
| `qa_brk_entropy_mid` | 0.825 | 330 | 0.35 | `shp_pos_n_peaks_f01` (0.88) | 0.97 | 0.60 (61) | fsp3 (+0.22 / +0.18) |
| `qa_brk_entropy_low` | 0.495 | 198 | 0.39 | `shp_pos_top1_share` (0.79) | 0.95 |  | has_n (-0.26 / -0.25) |
| `qa_brk_entropy_slope` | 0.743 | 297 | 0.10 | `brk_npeaks_slope` (0.73) | 0.95 |  | has_cooh (-0.21 / -0.19) |
| `qa_brk_tic_slope` | 0.743 | 297 | 0.21 | `cmp_n_pos` (0.38) | 0.90 |  | mass (+0.35 / ) |
| `qa_brk_cos_mid_high` | 0.743 | 297 | 0.27 | `brk_cos_adjacent` (0.73) | 0.95 |  | n_sugar (+0.19 / +0.02) |
| **agreement** | | | | | | | |
| `qa_agr_corrob_frac` | 0.770 | 114 | 0.16 | `sig_log_bpi_min` (0.47) | 0.60 | 0.21 (231) | has_n (+0.46 / +0.32) |
| `qa_agr_xadduct_modcos` | 0.223 | 84 | 0.33 | `agr_min_sibling_sim` (0.68) | 0.87 | 0.82 (25) | rings (+0.23 / +0.17) |
| `qa_agr_min_sibling_sim` | 0.877 | 345 | 0.25 | `agr_xadduct_modcos` (0.68) | 0.60 | 0.17 (245) | has_basic_n (+0.22 / +0.27) |
| `qa_agr_xpol_nl_cos` | 0.345 | 123 | 0.25 | `shp_neg_band_mid` (0.27) | 0.99 | 0.85 (66) | has_sugar (+0.48 / +0.41) |

## Targeted validation

Label properties are used here to check that a feature measures what its spec says. None of this is ranking performance.

**Precursor algebra.**

- `qa_prec_parity_odd` equals the parity of the nitrogen count for all 400 labels (AUC 1.000). The nominal-mass estimate round(M x (1 - 0.00045)) is right for 99.98% of the 273,258 training structures between 150 and 1200 Da; plain rounding is right for 97.07% and for 48%, 21% and 29% in the 600-800, 800-1000 and 1000-1200 Da bins. The factor is the median mass excess per Da of those structures (451 ppm).
- `qa_prec_rmd_ppm`: Spearman 0.94 with the hydrogen mass fraction, 0.65 with fraction sp3, -0.64 with rings plus double bonds per carbon; AUC 0.17 for heavy halogens and 0.21 for sulfur (that is, low values mark them).
- `qa_prec_mass_defect`: Spearman 0.91 with hydrogen count.
- `qa_prec_kmd_ch2`: Spearman 0.60 with rings plus double bonds and 0.52 with oxygen count, where the plain defect has -0.05 and RMD -0.38 with rings plus double bonds. Given the mass it is the same information as the defect (a rotated axis); it is kept because it puts unsaturation on one axis that a tree can split.
- `qa_prec_neutral_mass` against the label: median +1.6 ppm, MAD 0.8, 95th percentile of the absolute error 3.7, maximum 8.7 (uncalibrated; the positive offset dominates).
- `qa_prec_mass_spread_ppm`: median 2.0, 99th percentile 9.6, maximum 24.7 ppm; Spearman 0.25 with the absolute error of the consensus mass (206 molecules). Weak: the hosts already removed spectra whose precursor disagreed with the structure.

**Which ions a molecule forms.**

| Feature | Label property | Rate with flag | Rate without | AUC |
| --- | --- | ---: | ---: | ---: |
| `qa_cmp_has_mnh4` | contains nitrogen | 0.12 (n 33) | 0.79 (n 367) | 0.37 |
| `qa_cmp_has_mh` | contains nitrogen | 0.78 (n 351) | 0.41 (n 49) | 0.60 |
| `qa_cmp_has_mh_neg` | has a carboxylic acid, phenol or sulfate | 0.49 (n 169) | 0.12 (n 231) | 0.73 |
| `qa_cmp_has_mfa` | has a sugar ring | 0.31 (n 45) | 0.07 (n 355) | 0.65 |
| `qa_cmp_has_mna` | contains nitrogen | 0.55 (n 65) | 0.77 (n 335) | 0.43 |

`qa_sig_protonated_share` reaches AUC 0.74 for "contains nitrogen" and 0.69 for "has a basic nitrogen", against 0.60 for the `[M+H]+` flag alone; split-half 0.58. `qa_sig_logratio_neg_pos`: AUC 0.31 for nitrogen (bases ionise better in positive mode) but only 0.58 for an acidic group. `qa_sig_logratio_na_h` exists for 57 molecules: drop-one 0.99, Spearman -0.25 with "contains nitrogen" and -0.40 with the aromatic atom share within source; 0.86 with `protonated_share` on those 57.

**Survival near 20 eV from a merged spectrum.** A merged spectrum is a sum (finding 2), and above 20 eV the precursor is gone (finding 4), so its precursor peak comes from the lowest energy: SY_low = SY_merged x (summed ion current / ion current at the lowest energy). The ion current falls by a median 0.09 log10 units per 10 eV (301 series), which gives k_eff = sum over the merged energies of 10^(-0.09 (E - E_low) / 10): 2.10 for 20/40/60, 2.39 for 20/40/60/80, 1.54 for 20/50. Check on the 240 adducts (197 molecules) that have both a 20 eV single and a merged spectrum: Spearman 0.970 between the two routes, median ratio 1.01 (interquartile range 0.83 to 1.29), median absolute difference 0.017; by merged size, ratio 1.01 for three energies (n 193) and 1.00 for four (n 44). Multiplying by the plain number of energies instead gives ratios 1.45 and 1.67. For two-energy merged spectra only 3 pairs exist (ratio 1.63), so the 20/50 case, which is the common merged-only case, is not verified. The feature has split-half 0.50 in positive mode (n 142) where the composite's survival, which it replaces, had -0.12.

**Shape.** For `[M+H]+` singles of one molecule, the rank correlation of a statistic between energies shows how much of it is the molecule. Between 20 and 40, 40 and 60, 20 and 60 eV (167 molecules): low band share 0.74, 0.89, 0.52; high band share 0.82, 0.76, 0.49; entropy 0.60, 0.79, 0.33; weighted mean m/z 0.52, 0.83, 0.27; largest gap 0.57, 0.66, 0.36; base-peak m/z 0.22, 0.54, 0.11 (dropped); spread of m/z 0.13, 0.50, -0.07 (dropped). Property checks: `qa_shp_pos_entropy` AUC 0.26 for "contains nitrogen" (nitrogen localises the charge and gives fewer peaks); `qa_shp_pos_band_lo` Spearman 0.47 with hydrogen count, 0.31 after mass; `qa_shp_pos_wmz_frac` AUC 0.22 for a sugar ring (33 glycosides) and `qa_brk_wmz_low` 0.33 (19); `qa_brk_wmz_mid` Spearman 0.37 with rings plus double bonds per carbon, 0.30 after mass.

**Agreement.** `qa_agr_xpol_nl_cos` has AUC 0.89 for a sugar ring, on 11 glycosides among the 138 molecules that have both `[M+H]+` and `[M-H]-` (a glycoside loses the same sugar in both polarities); split-half 0.85, drop-one 0.99. `qa_agr_corrob_frac` and `qa_agr_min_sibling_sim` are much less stable (drop-one 0.60, split-half 0.21 and 0.17) because one spectrum more or less changes them by construction.

## Most and least convincing

Most convincing:

1. `qa_prec_parity_odd`: nitrogen parity for 400 of 400 labels; nominal mass right for 99.98% of 273,258 structures.
2. `qa_prec_rmd_ppm`: Spearman 0.94 with hydrogen mass fraction.
3. `qa_prec_mass_defect`: Spearman 0.91 with hydrogen count.
4. `qa_prec_kmd_ch2`: Spearman 0.60 with rings plus double bonds.
5. `qa_cmp_has_mnh4`: 12% of molecules with the ammonium adduct contain nitrogen, 79% of the rest.
6. `qa_cmp_has_mh_neg`: 49% acidic with the flag, 12% without.
7. `qa_sig_protonated_share`: AUC 0.74 for nitrogen, split-half 0.58, coverage 93.5%.
8. `qa_agr_xpol_nl_cos`: AUC 0.89 for a sugar ring (11 positives), split-half 0.85.
9. `qa_shp_pos_survival_low`: the two routes agree at Spearman 0.970, ratio 1.01; AUC 0.71 for a basic nitrogen.
10. `qa_cmp_n_independent`: a counting fact (merged = sum of singles, cosine 1.000) that changes how every family should pool.

Least convincing:

1. `qa_brk_wmz_slope`, `qa_brk_entropy_slope`, `qa_brk_cos_mid_high`: best absolute label correlations 0.20, 0.21, 0.19 out of 37 tried; split-half cannot be computed (16 molecules). Well-defined measurements, no evidence yet that they carry chemistry.
2. `qa_agr_min_sibling_sim`: drop-one 0.60, split-half 0.17, best label correlation 0.22.
3. `qa_cmp_n_dehydrated`: non-zero for 4.2% of molecules; AUC 0.53 for an aliphatic hydroxyl.
4. `qa_sig_log_floor_counts`: best label correlation -0.17; it describes the acquisition floor, and nothing shows the ranker can use it.
5. `qa_prec_mass_spread_ppm`: Spearman 0.25 with the mass error; the hosts' cleaning removed the cases it was meant to catch.

Also weak: `qa_cmp_has_mna` (0.55 against 0.77 nitrogen rate, the smallest contrast of the adduct flags). `qa_cmp_has_mk` and `qa_cmp_has_mcl` fire for 4.0% and 1.2% of molecules and are not validated; they are `interface` columns, returned for F4 and left out of `RANKER_FEATURES`.

## Dropped

| Dropped feature | Reason |
| --- | --- |
| `qa_cmp_pos_no_protonated` | Redundant, |Spearman| 1.000 with qa_cmp_has_mh (it is 1 - has_mh wherever a positive spectrum exists; qa_cmp_n_pos = 0 marks the rest). |
| `qa_cmp_neg_no_deprotonated` | Redundant, |Spearman| 1.000 with qa_cmp_has_mh_neg (same construction; qa_cmp_n_neg = 0 marks the rest). |
| `qa_cmp_n_ce_distinct` | Redundant, Spearman 0.993 with qa_brk_n_energies. |
| `qa_prec_within_adduct_spread_ppm` | Source artefact, KS 0.64 between the two sources: enveda-180 stores one precursor value per adduct (spread exactly 0 for 42% of molecules that have the feature), np-examples one per spectrum. It measures the file format, not the molecule. |
| `qa_sig_log_tic_max` | Redundant, Spearman 0.981 with qa_sig_log_tic_pos. |
| `qa_sig_logratio_nh4_h` | Coverage 4.0% (16 molecules): too few to validate. qa_sig_protonated_share carries the same contrast for 93.5% of molecules. |
| `qa_sig_logratio_fa_mh` | Coverage 3.2% (13 molecules): too few to validate. |
| `qa_sig_logratio_dehyd_h` | Coverage 3.8% (15 molecules): too few to validate. qa_cmp_n_dehydrated keeps the presence signal. |
| `qa_shp_pos_n_peaks_f01` | Redundant with qa_shp_*_entropy: Spearman 0.979 (positive), 0.934 (negative). |
| `qa_shp_pos_entropy_norm` | Nothing beyond its neighbours: Spearman 0.94 with n_peaks_f05 and 0.92 with entropy (positive). |
| `qa_shp_pos_wmz_sd_frac` | Energy-driven: split-half 0.005 (positive) and 0.20 (negative); rank correlation between the 20 and 60 eV spectra of one [M+H]+ ion -0.07. |
| `qa_shp_pos_bp_mz_frac` | Energy-driven: split-half 0.25 (positive) and 0.30 (negative); 20-against-60 eV rank correlation 0.11; Spearman 0.79 with wmz_frac. |
| `qa_shp_pos_survival` | Replaced by qa_shp_*_survival_low: the composite's survival depends on whether a low energy went into the composite (split-half -0.12 positive, 0.02 negative) and is 0.970 / 0.962 rank-correlated with survival_low where both exist. |
| `qa_shp_neg_n_peaks_f01` | Redundant with qa_shp_*_entropy: Spearman 0.979 (positive), 0.934 (negative). |
| `qa_shp_neg_entropy_norm` | Nothing beyond its neighbours: Spearman 0.94 with n_peaks_f05 and 0.92 with entropy (positive). |
| `qa_shp_neg_wmz_sd_frac` | Energy-driven: split-half 0.005 (positive) and 0.20 (negative); rank correlation between the 20 and 60 eV spectra of one [M+H]+ ion -0.07. |
| `qa_shp_neg_bp_mz_frac` | Energy-driven: split-half 0.25 (positive) and 0.30 (negative); 20-against-60 eV rank correlation 0.11; Spearman 0.79 with wmz_frac. |
| `qa_shp_neg_survival` | Replaced by qa_shp_*_survival_low: the composite's survival depends on whether a low energy went into the composite (split-half -0.12 positive, 0.02 negative) and is 0.970 / 0.962 rank-correlated with survival_low where both exist. |
| `qa_brk_sy_low` | Replaced by qa_shp_{pos,neg}_survival_low, the same number for the primary ion that also covers merged-only molecules (coverage 81% positive against 49.5%). |
| `qa_brk_ce50_ev` | Not measurable here: survival yield is below 0.5 at 20 eV for every sample molecule ([M+H]+ maximum 0.47, n 168), so the crossing is never bracketed by two measurements. The anchored interpolation is a monotone transform of survival at the first energy (Spearman 0.996 with qa_brk_sy_low) and returns 20 eV for any series that starts at 40 eV. |
| `qa_brk_ce50_lo_ev` | Constant 0 on the sample, for the reason given under qa_brk_ce50_ev. |
| `qa_brk_ce50_per_100mz` | Unsupported scaling: survival at 20 eV does not grow with mass on this sample (Spearman 0.03 for [M+H]+, n 168; 0.15 and 0.02 within the two sources), so dividing by m/z only injects mass (Spearman -0.53 with the label mass). |
| `qa_brk_npeaks_slope` | Spearman 0.95 with qa_brk_entropy_slope when both were least-squares slopes; the entropy version is kept. |
| `qa_brk_bp_persist` | Coarse and unstable: 8 distinct values, split-half -0.07; its value depends on how many energies the series has. |
| `qa_brk_cos_adjacent` | Replaced by qa_brk_cos_mid_high. Averaging over whichever adjacent pairs exist made it depend on the energy set (drop-one stability 0.72, split-half -0.08). |
| `qa_agr_merged_recon_cos` | A processing check, not a molecule property: median 1.000, standard deviation 0.011, KS 0.39 between sources. It is how the finding that a merged spectrum is the sum of its singles was established. |

Tried and not added:

- Share of negative ion current on `[M-H]-`: Spearman 0.85 with `qa_cmp_has_mh_neg` and only 16 molecules with a value strictly between 0 and 1.
- Peaks per 100 Da: Spearman 0.91 to 0.93 with the peak counts and entropy.
- Fragment-only versions of the weighted mean m/z, band shares, entropy and base-peak m/z (precursor peak removed first): cross-energy consistency within 0.03 of the versions kept.
- Low-to-mid (20 to 40 eV) differences: larger label correlations than the 40-to-60 slopes (0.32 and -0.35 with sugar rings) but they are differences of the two levels already emitted (`*_low`, `*_mid`).
- Characteristic collision energy scaled by mass: see `qa_brk_ce50_per_100mz` above.
- Replicate consistency: no replicates in the sample.

## Boundaries

- F2: no collision reported (CLAIMS.md, F2 -> F1). The `qa_` features nearest the edge read m/z only as geometry: `qa_shp_*_max_gap_frac`, `qa_shp_*_min_mz`, `qa_agr_xpol_nl_cos` (unnamed neutral-loss vectors), and `qa_cmp_n_dehydrated` (adduct labels). F2's `qc_ce_*` follow a named loss with energy; `qa_brk_*` follow shape statistics.
- F4: reads `calibration.json` and the adduct and signal columns listed in CLAIMS.md. `qa_cmp_pos_no_protonated`, `qa_cmp_neg_no_deprotonated` and three low-coverage ratios were dropped after F4 was first told about them; a later CLAIMS entry gives the final list, and `compute(..., include_dropped=True)` still returns them.
- F3: `cs_f_rel_mass_defect` is the candidate-side twin of `qa_prec_rmd_ppm`. They are not duplicates (one per candidate, one per molecule), but inside a mass window they carry little beyond the ppm error.
- F5 pools query spectra with its own peak-count weight and does not emit it; no overlap.

## Shared code

- `MassTol.precursor_offset_ppm` is one number. The sample says a per-polarity offset in Da (+0.67 mDa positive, +0.18 mDa negative). Suggest two Da fields, or let consumers read `calibration.json`.
- `clean_peaks` floors relative to the base peak of the row it is given, so a spectrum summed from several rows cannot be floored through it. F1 reads preset `raw` and applies `PRESETS["f01"]` / `["f05"]` to the body after summation.
- `clean_peaks` keeps peaks up to precursor + 2 Da, so the isotope region is in every preset. Families that compute intensity shares should say whether they include it; F1 excludes everything above precursor + 2 fragment windows.
- `diagnose.redundancy` uses pairwise-complete ranks with no minimum overlap: two unrelated low-coverage columns can report 1.000 from a handful of shared molecules (seen for `qa_sig_logratio_dehyd_h` against `qa_agr_corrob_frac`). `validate.nearest_neighbour` requires 25.
- `ce_values` returns energies as stored. F1 takes absolute values and rounds to 0.5 eV; `collision_energy_ev` was already positive in both sources.

## Sources and licences

No code was copied. Formulas were reimplemented from the papers.

| Source | Used for | Licence |
| --- | --- | --- |
| `github.com/enveda/enveda-180`, extraction module (`extract.py`, `utils.py`, `centroid.py`, `load.py`), read 2026-10-09 through a page summariser | How merged spectra are built (intensity summed per m/z over energies, then centroided), that `precursor_mz` is a measured mean, adducts searched per compound | MIT; read only |
| `github.com/enveda/tims-bench` README, read 2026-10-09 | Nothing adopted | Apache-2.0; read only |
| Li et al., Nat Methods 2021, 18:1524 (not re-read in this session) | Spectral entropy as a descriptor | paper; formula only |
| Memboeuf et al., Anal Chem 2010, 82:2294 (abstract and search summaries only) | Survival yield SY = I_precursor / (I_precursor + sum I_fragments); characteristic energy linear in precursor mass | paper; formula only |
| Kendrick, Anal Chem 1963; Sleno, J Mass Spectrom 2012 (from memory, not re-read) | Kendrick and relative mass defect | papers; formulas only |
| numpy, pandas, scipy (BSD-3), RDKit (BSD-3, `validate.py` only) | Dependencies | permit commercial use |

## Not verified

- Whether any of the calibration holds on the hidden test, and whether the hosts' electron-mass fix touched precursor m/z or only fragment peaks.
- The merged-route survival estimate for two-energy merged spectra (3 pairs).
- Instrument settings: the enveda-180 repository page and extraction code do not state the collision gas, isolation width or how collision energy was set (as far as the summarised pages show). A centre-of-mass energy feature needs the gas, so it was not built.
- The linear mass scaling of the characteristic energy (Memboeuf 2010, read as an abstract) did not show on this sample; a CE50 paper by Kertesz and co-workers that I meant to cite could not be located and is not cited. matchms filter documentation was not read.
- Features of `[M-H2O-H]-` (1 molecule), `[M+Cl]-` (5) and `[M+K]+` (16) ions rest on too few molecules to check.
- How the hidden test's energy sets compare with the two sources here. If most hidden molecules have only a merged 20/50 spectrum, the breakdown group is mostly NaN and `survival_low` runs on its unverified route.

## Addendum 2026-10-10: sourcing and chemistry validation

Written by the loose-ends agent and filed by the orchestrator. Nothing in F1 computes differently: all 71 `qa_` ranker columns are bit-identical in the rebuilt sample matrices of both regimes. Only `source` fields changed (20 rows of `specs.py`). Web sources were read through a fetch tool that returns a model's reading of the page, so "verified" means the stated passage was found.

**Sources.** These rows supersede the matching rows of "Sources and licences".

| Source | Read | Verdict |
| --- | --- | --- |
| Li et al., Nat Methods 2021, 18:1524 (PMC11492813) | 2026-10-09, full text | Spectral entropy S = -sum p ln p is its Eq. 1. Verified. |
| Memboeuf et al., Anal Chem 2010, 82(6):2294-2302 | 2026-10-09, abstract only (paywalled) | The characteristic energy is linear in precursor mass for PEG, PTHF and peptides up to 4.5 kDa. The abstract shows nothing for small molecules, which agrees with what this report found on the sample. The source field now says so. |
| Kertesz et al., J Am Soc Mass Spectrom 2009, 20(9):1759-1767 | 2026-10-09, abstract only | This is the CE50 paper that "Not verified" lists as not located. It exists. Its abstract says the survival-yield CE50 separates isomers and is orthogonal to compound mass. It is now cited beside Memboeuf. |
| Kendrick, Anal Chem 1963, 35(13):2146-2154; Sleno, J Mass Spectrom 2012, 47(2):226-236 | 2026-10-10 and 2026-10-09, bibliographic records | Both exist as cited. Neither text was read; the formulas are the standard definitions. |
| `enveda/enveda-180`, `data_processing/extraction/extract.py` (MIT) | 2026-10-09 | A merged spectrum is intensity summed per m/z over the collision energies of one adduct, then centroided. `precursor_mz` is the mean of the measured values. Verified. |
| `enveda/enveda-180`, `data_processing/ms_prepper/calibration.py` and `pipeline.py` (MIT) | 2026-10-10, lines read directly | New. The positive-mode calibrant masses are built with `SODIUM_MAYBE_MZ = 22.989769`, the mass of a neutral sodium atom (Na+ is 22.989221). One m/z calibrator is applied to MS1 signals, MS2 fragments and the precursor values of each MS2 event. |
| Kaggle threads 746954 and 743395 | 2026-10-10, in the browser, signed out | 746954 is a post by Kaggle staff, as this report says: the rerun test data were updated to fix an electron-mass error in some peak masses. In 743395 a participant traced the offset to the calibrant constant above, and a host answered that the team was tracking down which test spectra were processed with that version. |
| TIMS-Bench preprint (bioRxiv 10.64898/2026.05.23.724673; text CC BY-NC-ND) | 2026-10-09, Methods | The hosts' own pipeline removes fragments at or below 10 absolute counts. That may be where the floor near 9 raw counts comes from. It is a different pipeline, so this is a lead and not an explanation. |

**What this changes in "Not verified".**

- First item. In the published processing code precursor and fragment m/z go through one calibrator, so the electron-mass error and any recalibration move both together. How the hidden test was processed is not public, so `polarity_gap` at run time is still the decision.
- Fourth item. The Kertesz paper is located and cited. Memboeuf's linear scaling is a result for polymers and peptides.
- Unchanged: the merged-route survival estimate for two-energy merged spectra (3 pairs), the instrument settings, the rare adducts, and how the hidden test's energy sets compare with these two sources.

**Tolerance.** `python -m features.tools.build_features --regime class2 --fragment-ppm 8 --no-library --no-priors`, then `python -m features.tools.audit --compare ppm8` (sample seed 20261009): 25 of the 71 `qa_` features change at all, and the lowest Spearman against the 10 ppm values is 0.9942. The shared default stays at 10 ppm with a 3 mDa floor; the reasons are in the F2 addendum.

