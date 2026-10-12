# F2 report: chemical reading of fragment m/z (`qc_`)

Written 2026-10-09 by the F2 agent; filed by the orchestrator from the agent's hand-back text, unedited. Family F2 turns fragment m/z values and m/z differences into candidate-free evidence: neutral losses, diagnostic ions, isotope ratios, chains, mass defect, sub-formula decomposition, adduct chemistry. Everything is computed from the 12 test columns and pooled per `molecule_id`.

All numbers below were run on this machine on 2026-10-09 with the venv in `Documents\ChatGPT\Enveda` (Python 3.11, numpy, pandas, pyarrow, scipy; RDKit 2026.03.3 for validation only), `MassTol` defaults (3 mDa / 10 ppm), sample seed 20261009. Two validation sets:

- **Sample**: the 400 pseudo-molecules (1,876 timsTOF spectra; 200 enveda-np-examples, 200 enveda-180). Labels are used for calibration and validation only; `compute.py` reads none.
- **Library check**: 6,000 structures drawn with seed 20261009 from the library slice, high-resolution instruments and test adducts only, at most 6 spectra each (26,499 spectra; mostly enveda-180 timsTOF and Orbitrap). It is drug-like and mixes instruments, so it tests whether a lift holds with more carriers, not what precision to expect on natural products.

These are sanity numbers. They are not MRR@25 and no ranker was trained.

## What was built

| | Count |
| --- | ---: |
| Ledger rows | 121 |
| Ranker features (`verified_local`) | 68 |
| of which dictionary detectors that stand on their own | 40 (23 losses, 17 ions) |
| of which other features | 28 |
| Interface columns (`interface`: returned, read by F4, not proposed to the ranker) | 42 (24 losses, 18 ions) |
| Dropped after measurement (`dropped`, reason in the ledger notes) | 11 |

`compute(spectra, tol)` returns 110 float32 columns (`FEATURE_NAMES`); `RANKER_FEATURES` lists the 68. It runs unchanged on the placeholder test (400 x 110). Tests: 35 passed (`python -m pytest features/f2_qc/tests -q`). `python -m features.tools.build_ledger --check` exits 0.

Cost: 15 to 40 ms per molecule (3 to 6 ms per spectrum), measured as 5.8 to 16.6 s for the 400 sample molecules depending on what the four other agents were running. Cost class `low`; the sub-formula enumeration is about 0.1 ms per peak, 8 peaks per spectrum.

Files: `specs.py` (ledger rows and the status rule), `compute.py`, `peaks.py` (spectrum views, noise floors, 13C removal), `detect.py` (dictionary lookups), `formula.py` (bounded formula enumeration), `validate.py` and `truth_groups.py` (validation only; need RDKit and labels), `measured.py` (generated numbers that the spec notes quote), `tests/test_f2.py`.

To reproduce: `python -m features.f2_qc.validate` (sample; rewrites `measured.py` and `data/fe_sample/cache_f2/diag_sample.csv`), `python -m features.f2_qc.validate --library` (two to four minutes; `diag_library.csv`), `python -m features.f2_qc.compute` (timing and the placeholder check).

## Design decisions the data forced

**Noise floors.** Between 0.3 and 0.9 Da above the precursor nothing real can sit. The sample holds 3.3 (enveda-180) to 3.6 (np-examples) peaks per Da per spectrum there with no floor, 0.24 to 0.69 at 0.1% of base peak, 0.004 to 0.022 at 1%, and none to 0.002 at 5%. A detector window is 6 mDa wide, so every detector reads peaks of at least 1% of base peak. An absolute floor of 200 raw counts is added because mass error grows as counts fall (table below). Raising that floor from 50 to 200, 500 and 1,000 counts moved pooled loss precision 0.562, 0.569, 0.574, 0.585 and recall 0.258, 0.255, 0.250, 0.243, so the choice is not critical.

**Losses are read from the precursor only.** The charter allowed "the precursor or a major fragment". Differences between two fragments fire 3 to 10 times more often with lift near 1: NH3 has lift 9.6 from the precursor and 1.8 between fragments, methyl radical 4.3 and 1.4, ketene 12.1 and 1.3. A CO difference between two of the six strongest fragments exists in 308 of 400 molecules. Sibling fragments differ by common formulas without one having lost it from the other. Only the sugar chain follows losses beyond the first step.

**Anchors.** The `precursor_mz` column is a better anchor than the precursor peak in the MS2 spectrum: against theory its spread (MAD) is 0.20 to 0.29 mDa, the MS2 peak's 0.25 to 0.62 mDa, and the MS2 peak is present in only 54% of spectra. Ammonium, formate and chloride adducts get a second anchor at the (de)protonated molecule, and their own leaving group is never counted as a loss.

**Strength and pooling.** Strength is the square root of the base-peak-relative intensity, pooled with a maximum over spectra. Mean over spectra, mean of the top two, noisy-or, fraction of spectra firing, and intensity relative to the largest fragment instead of the base peak all gave the same mean AUC over 19 loss-group pairs (0.700 to 0.702). The maximum is the simplest and cannot be inflated by a merged spectrum that repeats its single-energy spectra (F1's finding). Mean-pooled features skip a merged spectrum whose energies are all covered by single-energy spectra of the same adduct.

**A coincidence background limits every heavy loss.** A loss of 100 to 210 Da with an arbitrary CHO formula is matched from the precursor in 2 to 4% of sample molecules: losses that have no carrier in the sample fire 9 (feruloyl, malonyl) to 17 (cinnamic acid) times in 400. These are real peaks, not noise; a molecule with thirty fragments offers thirty formula differences. For a group whose base rate is under 3%, precision therefore stays under one half however the detector is tuned. Strength separates part of it: median 0.43 for true hits against 0.21 for coincidences. F4 was told (CLAIMS.md). On natural products the base rates are higher than in either validation set (23 hexosides among the 200 np-example molecules against 93 among the 6,000 library structures), so the precisions below understate what the hidden test should give.

**Isotope ratios pool with a maximum, and M+2 is positive-mode only.** See the isotope section.

**Radical formulas.** In the sub-formula enumeration, admitting every radical ion makes "needs nitrogen" too cautious (AUC 0.924 against nitrogen presence), admitting none makes it wrong (0.895, and the nitrogen floor exceeds the truth in 66 of 390 molecules). The shares admit a radical formula only with RDBE of at least 4 (AUC 0.954); the floors admit all radicals (10 violations).

## Fragment mass accuracy (extra duty 1)

Method: every sample spectrum's peaks (at least 1% of base peak, 13C satellites removed, below the precursor) were matched to the nearest sub-formula of the true ion formula; the same peaks shifted by 30 to 60 mDa give the chance rate. The per-peak table is `data/fe_sample/cache_f2/calib_matches2.parquet`.

Systematic offset, peaks of at least 5% of base peak, residuals within 3 mDa:

| Source | Mode | Peaks | Median (mDa) | MAD (mDa) |
| --- | --- | ---: | ---: | ---: |
| enveda-180 | positive | 5,860 | +0.47 | 0.27 |
| enveda-np-examples | positive | 12,266 | +0.46 | 0.40 |
| enveda-180 | negative | 1,320 | 0.00 | 0.37 |
| enveda-np-examples | negative | 2,922 | +0.05 | 0.57 |

By m/z, positive mode: +0.54 mDa below 100, +0.48 at 100-200, +0.38 at 200-300, +0.18 at 300-400. The offset is constant in Da, not in ppm, and matches the electron mass (0.549 mDa). This confirms F4's and F1's measurements and the participant report in thread 743395. Above m/z 300 chance matches pull the median toward zero, so the lower values there are not evidence of a smaller shift. The hosts say the rerun test was corrected for an electron-mass error (746954), so the hidden test may carry no offset; nothing in F2 subtracts one.

Random error depends on raw counts (relative intensity x `base_peak_intensity`), not on m/z, below m/z 300:

| Raw counts | Peaks | MAD (mDa) | Within 3 mDa of a true sub-formula | Same for shifted peaks |
| --- | ---: | ---: | ---: | ---: |
| under 100 | 1,576 | 1.17 | 0.72 | 0.43 |
| 100-200 | 3,713 | 1.40 | 0.71 | 0.43 |
| 200-500 | 5,219 | 1.16 | 0.78 | 0.43 |
| 500-1,000 | 3,743 | 0.90 | 0.87 | 0.41 |
| 1,000-3,000 | 6,942 | 0.62 | 0.93 | 0.44 |
| 3,000-10,000 | 9,727 | 0.50 | 0.96 | 0.47 |
| 10,000-100,000 | 13,772 | 0.36 | 0.98 | 0.46 |
| over 100,000 | 6,738 | 0.24 | 0.98 | 0.49 |

Two things follow. Below 500 counts about a third of the peaks above 1% are not fragments of the molecule or are off by more than 3 mDa. And 41 to 49% of arbitrary masses fall within 3 mDa of some sub-formula of the true formula (27% below m/z 100, about 50% at 200-300, 86% above 600), so "explained by a sub-formula of the candidate" is weak evidence by itself at this window; F4 should weight by count and by residual.

Differences cancel the offset. A fragment against the `precursor_mz` column for known losses (H2O, CO, CO2, CH3, C2H4, NH3, hexose): median +0.14 mDa positive, 0.00 negative, MAD 0.43 to 0.49 mDa. By product m/z the MAD is 0.39 mDa below 200, 0.56 at 200-300, 0.49 at 300-400, 0.95 at 400-600 and 1.7 at 600-1,200, which is about 3 ppm.

**Recommendation.** Keep `MassTol.fragment_abs = 0.003`: it is 2.5 sigma at 1,000 counts plus the 0.5 mDa uncertainty about the offset in the hidden test. Set `MassTol.fragment_ppm = 8` (2.5 x 3 ppm; the two meet at m/z 375). For likelihood-style scores use an offset of +0.5 mDa for positive-mode training spectra behind a switch, and a sigma of 1.48 x the MAD of the count band. Take no exact-mass conclusion from a peak under 500 counts. The recommendation is in CLAIMS.md. F2's detectors take the window from `MassTol` and were validated at the 3 mDa / 10 ppm defaults only.

## Isotope evidence

`qc_iso_m1_ratio` is usable for 360 of 400 sample molecules (90%; a participant reported 41%). It needs a monoisotopic precursor peak of at least 2% of base peak and 500 counts in the raw view.

How well it tracks the label formula (`chem.isotope_ratios`): Spearman 0.60 over 360 molecules. Measured over theoretical is 0.88 at the median, quartiles 0.70 and 1.07, 5th and 95th percentiles 0.21 and 1.34. A carbon count taken as ratio / 0.0108 has a median relative error of 21%. Quadrupole isolation only removes M+1, so pooling with the maximum over spectra beats the median (Spearman 0.60 against 0.56; for np-examples the spread of log transmission falls from 0.29 to 0.22). Per spectrum, on 7,333 timsTOF library spectra, transmission is 0.92 at the median in positive mode (quartiles 0.77, 1.10) and 0.47 in negative mode (0.26, 0.82).

`qc_iso_m2_ratio` reads only the window from M + 1.9958 to M + 1.9980: 34S, 37Cl, 81Br. The 13C2 and 18O peaks lie at +2.0067 and +2.0043, above the organizers' +2.0 Da cut, which enveda-np-examples obeys exactly (largest offset in the sample 1.99977) and `clean_peaks` reproduces. So it must be compared with 0.320 nCl + 0.973 nBr + 0.045 nS, not with `chem.isotope_ratios()[1]`.

Transmission of M+2 is all or nothing, and never happens in negative mode: of 876 chlorinated or brominated timsTOF library spectra, the M+2 peak was present at more than half its natural height in 0 of 187 negative-mode spectra below m/z 400 and in 26 to 41% of positive-mode spectra in every m/z band. The feature is therefore NaN unless a positive-mode spectrum (not `[M+K]+`, whose 41K sits in the window) has a usable precursor. On the sample 33 Cl/Br molecules have a value and 20 of them read at least 0.15; all 20 molecules reading at least 0.15 contain Cl or Br (library check: 129 of 136). Among halogen-free positive library spectra 0.2% reach 0.15 (4% of those with two sulfurs). Zero in positive mode is weak evidence against a halogen. M+2 was transmitted only when M+1 came through at 0.9 or more of theory (0 of 46 sample spectra otherwise), which F4 can check per candidate.

`qc_iso_frag_m2` finds the doublet on fragments (precision 0.85, 17 of 39 Cl/Br molecules), and `qc_ion_bromide` covers negative mode (3 of 3 on the sample, 53 of 55 in the library check).

The carbon estimate corrected for transmission from fragment satellites was built and dropped: its error was 45% against 20% for the plain ratio.

## Detector validation (extra duty 2)

For each detector: P(group | detector fires) against the base rate among molecules that could show it, on label SMILES with RDKit SMARTS (`truth_groups.py`; these SMARTS are F2's yardstick, not F3's definitions). "Fires" means strength above 0 for dictionary columns.

A dictionary column is a ranker feature when it fires in at least 2% of the sample molecules that could show it (and in at least 6), has at least 3 true positives with lift of 2 or more on the sample (or precision 0.25 above the base rate, for common groups), and the library check agrees where it has 20 or more carriers; a detector with too few sample carriers qualifies on 10 or more library true positives at lift 3. The rule is code (`specs._stands_alone`), so the statuses follow the measurements.

### Ranker features among the dictionary detectors (40)

| Column | m/z or loss (Da) | Group tested | Sample: fires / observable | true / carriers | precision (base) | lift | Library: true / fires (carriers) | precision | lift |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qc_nl_h2o` | 18.0106 | oh_any | 122 / 400 | 84 / 161 | 0.69 (0.403) | 1.7 | 712 / 1326 (1622) | 0.54 | 2.0 |
| `qc_nl_nh3` | 17.0265 | nh2_any | 26 / 400 | 15 / 32 | 0.58 (0.080) | 7.2 | 207 / 315 (462) | 0.66 | 8.5 |
| `qc_nl_co` | 27.9949 | co_source | 32 / 400 | 24 / 119 | 0.75 (0.297) | 2.5 | 69 / 253 (610) | 0.27 | 2.7 |
| `qc_nl_co2` | 43.9898 | cooh | 46 / 400 | 20 / 53 | 0.43 (0.133) | 3.3 | 380 / 470 (888) | 0.81 | 5.4 |
| `qc_nl_ch3_rad` | 15.0235 | methoxy_aryl | 26 / 400 | 17 / 59 | 0.65 (0.147) | 4.4 | 124 / 201 (729) | 0.62 | 5.1 |
| `qc_nl_ch4` | 16.0313 | methoxy_aryl | 14 / 400 | 9 / 59 | 0.64 (0.147) | 4.4 | 78 / 146 (729) | 0.53 | 4.4 |
| `qc_nl_ch2o` | 30.0106 | ch2oh | 19 / 400 | 11 / 56 | 0.58 (0.140) | 4.1 | 37 / 144 (336) | 0.26 | 4.6 |
| `qc_nl_ch4o` | 32.0262 | methoxy_any | 17 / 400 | 13 / 88 | 0.76 (0.220) | 3.5 | 273 / 311 (1072) | 0.88 | 4.9 |
| `qc_nl_ch2o2` | 46.0055 | cooh_or_lactone | 46 / 400 | 31 / 85 | 0.67 (0.212) | 3.2 | 361 / 485 (953) | 0.74 | 4.7 |
| `qc_nl_c2h2o` | 42.0106 | acetyl_any | 18 / 400 | 6 / 11 | 0.33 (0.028) | 12.1 | 88 / 183 (176) | 0.48 | 16.3 |
| `qc_nl_c2h4o2` | 60.0211 | acetyl_o | 43 / 400 | 8 / 8 | 0.19 (0.020) | 9.3 | 33 / 339 (48) | 0.10 | 12.1 |
| `qc_nl_c2h4` | 28.0313 | ethyl_on | 10 / 400 | 5 / 18 | 0.50 (0.045) | 11.1 | 54 / 174 (286) | 0.31 | 6.5 |
| `qc_nl_c4h8` | 56.0626 | tbu_or_prenyl | 14 / 400 | 5 / 12 | 0.36 (0.030) | 11.9 | 80 / 174 (196) | 0.46 | 14.0 |
| `qc_nl_ch5n` | 31.0422 | n_methyl | 19 / 400 | 16 / 47 | 0.84 (0.117) | 7.2 | 98 / 110 (673) | 0.89 | 7.9 |
| `qc_nl_c2h7n` | 45.0578 | n_dimethyl | 12 / 400 | 5 / 9 | 0.42 (0.022) | 18.5 | 54 / 115 (142) | 0.47 | 19.8 |
| `qc_nl_hf` | 20.0062 | has_F | 11 / 400 | 10 / 43 | 0.91 (0.107) | 8.5 | 156 / 159 (954) | 0.98 | 6.2 |
| `qc_nl_hexose` | 162.0528 | hex_o | 28 / 386 | 17 / 23 | 0.61 (0.060) | 10.2 | 53 / 119 (93) | 0.45 | 28.3 |
| `qc_nl_hexose_h2o` | 180.0634 | hex_o | 16 / 378 | 10 / 23 | 0.62 (0.061) | 10.3 | 24 / 80 (93) | 0.30 | 18.9 |
| `qc_nl_deoxyhexose` | 146.0579 | deoxyhexoside | 16 / 392 | 5 / 7 | 0.31 (0.018) | 17.5 | 12 / 99 (24) | 0.12 | 30.0 |
| `qc_nl_c2h6o` | 46.0419 | ethyl_on | 20 / 400 | 7 / 18 | 0.35 (0.045) | 7.8 | 69 / 197 (286) | 0.35 | 7.3 |
| `qc_nl_ch3no` | 45.0215 | amide_nh2 | 20 / 400 | 5 / 10 | 0.25 (0.025) | 10.0 | 99 / 181 (228) | 0.55 | 14.3 |
| `qc_nl_dihexose` | 324.1056 | hex_o | 7 / 153 | 6 / 20 | 0.86 (0.131) | 6.6 | 16 / 21 (89) | 0.76 | 14.3 |
| `qc_nl_hex_dhex` | 308.1107 | deoxyhexoside | 6 / 179 | 5 / 7 | 0.83 (0.039) | 21.3 | 14 / 22 (24) | 0.64 | 59.1 |
| `qc_ion_hex_oxonium` | 163.0601 | hex_any | 8 / 374 | 6 / 23 | 0.75 (0.061) | 12.2 | 16 / 64 (91) | 0.25 | 15.4 |
| `qc_ion_hex_oxonium_2h2o` | 127.0390 | hex_any | 26 / 374 | 15 / 23 | 0.58 (0.061) | 9.4 | 28 / 115 (91) | 0.24 | 15.0 |
| `qc_ion_sugar_c4h5o2` | 85.0284 | any_sugar | 34 / 374 | 20 / 26 | 0.59 (0.070) | 8.5 | 53 / 115 (106) | 0.46 | 24.4 |
| `qc_ion_dhex_oxonium` | 147.0652 | deoxyhexoside | 16 / 374 | 5 / 7 | 0.31 (0.019) | 16.7 | 13 / 182 (23) | 0.07 | 17.4 |
| `qc_ion_dhex_oxonium_h2o` | 129.0546 | deoxyhexoside | 18 / 374 | 6 / 7 | 0.33 (0.019) | 17.8 | 15 / 180 (23) | 0.08 | 20.3 |
| `qc_ion_methoxybenzyl` | 121.0648 | methoxybenzyl | 72 / 374 | 9 / 11 | 0.12 (0.029) | 4.2 | 52 / 577 (105) | 0.09 | 4.8 |
| `qc_ion_flav_13a_pos` | 153.0182 | chromone_57 | 16 / 374 | 10 / 20 | 0.62 (0.053) | 11.7 | 26 / 58 (74) | 0.45 | 34.0 |
| `qc_ion_caffeoyl_acylium` | 163.0390 | caffeoyl | 23 / 374 | 4 / 4 | 0.17 (0.011) | 16.3 | 2 / 106 (2) | 0.02 | 52.9 |
| `qc_ion_indole_c10h10n` | 144.0808 | indole_3c | 39 / 374 | 10 / 12 | 0.26 (0.032) | 8.0 | 40 / 499 (76) | 0.08 | 5.9 |
| `qc_ion_indole_c9h8n` | 130.0651 | indole_3c | 69 / 374 | 9 / 12 | 0.13 (0.032) | 4.1 | 41 / 968 (76) | 0.04 | 3.1 |
| `qc_ion_piperidine_c5h10n` | 84.0808 | piperidine | 46 / 374 | 25 / 56 | 0.54 (0.150) | 3.6 | 399 / 850 (892) | 0.47 | 3.0 |
| `qc_ion_isoquinoline_c11h14no2` | 192.1019 | isoquinoline_thq | 10 / 363 | 3 / 7 | 0.30 (0.019) | 15.6 | 7 / 64 (53) | 0.11 | 11.5 |
| `qc_ion_flav_13a_neg` | 151.0037 | chromone_57 | 11 / 201 | 9 / 19 | 0.82 (0.095) | 8.7 | 23 / 44 (60) | 0.52 | 21.8 |
| `qc_ion_hex_c6h9o5` | 161.0455 | hex_any | 9 / 201 | 8 / 22 | 0.89 (0.110) | 8.1 | 20 / 53 (81) | 0.38 | 11.7 |
| `qc_ion_sugar_c5h5o3` | 113.0244 | any_sugar | 10 / 201 | 8 / 25 | 0.80 (0.124) | 6.4 | 32 / 52 (90) | 0.62 | 17.2 |
| `qc_ion_phenoxide` | 93.0346 | oh_phenol | 27 / 201 | 19 / 55 | 0.70 (0.274) | 2.6 | 67 / 208 (279) | 0.32 | 2.9 |
| `qc_ion_benzoyl_c7h5o` | 105.0335 | benzoyl_unsub | 53 / 374 | 2 / 3 | 0.04 (0.008) | 4.7 | 32 / 487 (35) | 0.07 | 10.5 |

### Interface columns (42)

Returned and read by F4, not proposed to the ranker. Most are precise but rare on the sample (SO2, HCl, HBr, bromide, phosphate), or their group has too few carriers to judge (sulfate, HexNAc, malonyl, glucuronide, quinic and gallic acid ions).

| Column | m/z or loss (Da) | Group tested | Sample: fires / observable | true / carriers | precision (base) | lift | Library: true / fires (carriers) | precision | lift |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qc_nl_c3h6` | 42.0470 | isopropyl | 7 / 400 | 2 / 25 | 0.29 (0.062) | 4.6 | 77 / 156 (404) | 0.49 | 7.3 |
| `qc_nl_c5h8` | 68.0626 | prenyl | 4 / 400 | 0 / 6 | 0.00 (0.015) | 0.0 | 7 / 85 (17) | 0.08 | 28.9 |
| `qc_nl_hcn` | 27.0109 | n_arom | 2 / 400 | 2 / 182 | 1.00 (0.455) | 2.2 | 61 / 68 (3635) | 0.90 | 1.5 |
| `qc_nl_c3h9n` | 59.0735 | n_trimethyl | 9 / 400 | 0 / 1 | 0.00 (0.003) | 0.0 | 1 / 57 (10) | 0.02 | 10.5 |
| `qc_nl_h2s` | 33.9877 | has_S | 3 / 400 | 3 / 65 | 1.00 (0.163) | 6.2 | 17 / 20 (1390) | 0.85 | 3.6 |
| `qc_nl_ch4s` | 48.0034 | has_S | 4 / 400 | 2 / 65 | 0.50 (0.163) | 3.1 | 20 / 35 (1390) | 0.57 | 2.5 |
| `qc_nl_so2` | 63.9619 | so2_any | 6 / 400 | 6 / 28 | 1.00 (0.070) | 14.3 | 97 / 105 (682) | 0.92 | 8.1 |
| `qc_nl_so3` | 79.9568 | sulfate_or_sulfonic | 0 / 400 | 0 / 0 | n/a | n/a | 0 / 7 (3) | 0.00 | 0.0 |
| `qc_nl_h2so4` | 97.9674 | sulfate | 0 / 400 | 0 / 0 | n/a | n/a | 0 / 6 (0) | n/a | n/a |
| `qc_nl_hpo3` | 79.9663 | phosphate | 1 / 400 | 0 / 2 | 0.00 (0.005) | 0.0 | 6 / 20 (36) | 0.30 | 49.8 |
| `qc_nl_h3po4` | 97.9769 | phosphate | 2 / 400 | 0 / 2 | 0.00 (0.005) | 0.0 | 11 / 17 (36) | 0.65 | 107.4 |
| `qc_nl_hcl` | 35.9767 | has_Cl | 2 / 400 | 1 / 31 | 0.50 (0.077) | 6.5 | 23 / 30 (519) | 0.77 | 8.8 |
| `qc_nl_hbr` | 79.9262 | has_Br | 1 / 400 | 1 / 8 | 1.00 (0.020) | 50.0 | 11 / 12 (143) | 0.92 | 38.3 |
| `qc_nl_pentose` | 132.0423 | pent_any | 16 / 398 | 1 / 3 | 0.06 (0.007) | 8.3 | 2 / 73 (7) | 0.03 | 23.3 |
| `qc_nl_hexuronic` | 176.0321 | glucuronide | 11 / 380 | 1 / 1 | 0.09 (0.003) | 34.5 | 3 / 33 (9) | 0.09 | 59.3 |
| `qc_nl_hexnac` | 203.0794 | hexnac | 4 / 375 | 0 / 0 | n/a | n/a | 0 / 78 (0) | n/a | n/a |
| `qc_nl_malonyl` | 86.0004 | malonyl | 9 / 400 | 0 / 0 | n/a | n/a | 0 / 57 (2) | 0.00 | 0.0 |
| `qc_nl_caffeoyl` | 162.0317 | caffeoyl | 14 / 386 | 2 / 3 | 0.14 (0.008) | 18.4 | 1 / 66 (3) | 0.02 | 29.9 |
| `qc_nl_coumaroyl` | 146.0368 | coumaroyl | 5 / 392 | 1 / 4 | 0.20 (0.010) | 19.6 | 3 / 50 (15) | 0.06 | 23.8 |
| `qc_nl_feruloyl` | 176.0473 | feruloyl | 8 / 380 | 0 / 0 | n/a | n/a | 3 / 92 (6) | 0.03 | 31.9 |
| `qc_nl_galloyl` | 152.0110 | galloyl | 7 / 389 | 1 / 2 | 0.14 (0.005) | 27.8 | 1 / 42 (3) | 0.02 | 47.0 |
| `qc_nl_c4h8o4` | 120.0423 | hexoside_c | 27 / 400 | 2 / 2 | 0.07 (0.005) | 14.8 | 6 / 77 (9) | 0.08 | 51.7 |
| `qc_nl_c3h6o3` | 90.0317 | hexoside_c | 18 / 400 | 2 / 2 | 0.11 (0.005) | 22.2 | 4 / 115 (9) | 0.03 | 23.1 |
| `qc_nl_c5h8o2` | 100.0524 | c5_unsat_acyl | 13 / 400 | 0 / 0 | n/a | n/a | 4 / 139 (4) | 0.03 | 43.0 |
| `qc_ion_pent_oxonium` | 133.0495 | pent_any | 14 / 374 | 1 / 1 | 0.07 (0.003) | 26.7 | 3 / 158 (6) | 0.02 | 17.8 |
| `qc_ion_hexnac_oxonium` | 204.0866 | hexnac | 3 / 360 | 0 / 0 | n/a | n/a | 0 / 22 (0) | n/a | n/a |
| `qc_ion_phosphocholine` | 184.0733 | phosphocholine | 9 / 366 | 1 / 1 | 0.11 (0.003) | 40.7 | 6 / 103 (6) | 0.06 | 54.2 |
| `qc_ion_hydroxybenzyl` | 107.0491 | hydroxybenzyl | 88 / 374 | 8 / 10 | 0.09 (0.027) | 3.4 | 14 / 739 (55) | 0.02 | 1.9 |
| `qc_ion_tropane_c8h14n` | 124.1121 | tropane | 12 / 374 | 2 / 3 | 0.17 (0.008) | 20.8 | 5 / 147 (8) | 0.03 | 23.9 |
| `qc_ion_adenine` | 136.0618 | adenine | 7 / 374 | 2 / 2 | 0.29 (0.005) | 53.4 | 9 / 76 (17) | 0.12 | 39.1 |
| `qc_ion_guanine` | 152.0567 | purine | 6 / 374 | 3 / 5 | 0.50 (0.013) | 37.4 | 4 / 59 (25) | 0.07 | 15.2 |
| `qc_ion_hso4` | 96.9601 | sulfate | 0 / 201 | 0 / 0 | n/a | n/a | 0 / 33 (0) | n/a | n/a |
| `qc_ion_so3_rad` | 79.9574 | sulfate_or_sulfonic | 0 / 201 | 0 / 0 | n/a | n/a | 1 / 45 (2) | 0.02 | 27.9 |
| `qc_ion_po3` | 78.9591 | phosphate | 0 / 201 | 0 / 2 | n/a | n/a | 4 / 14 (16) | 0.29 | 44.8 |
| `qc_ion_h2po4` | 96.9696 | phosphate | 1 / 201 | 1 / 2 | 1.00 (0.010) | 100.5 | 2 / 3 (16) | 0.67 | 104.5 |
| `qc_ion_bromide` | 78.9189 | has_Br | 3 / 201 | 3 / 3 | 1.00 (0.015) | 67.0 | 53 / 59 (55) | 0.90 | 41.0 |
| `qc_ion_iodide` | 126.9050 | has_I | 1 / 201 | 1 / 1 | 1.00 (0.005) | 201.0 | 3 / 8 (3) | 0.38 | 313.5 |
| `qc_ion_quinate` | 191.0561 | quinic | 1 / 193 | 1 / 1 | 1.00 (0.005) | 193.0 | 2 / 7 (3) | 0.29 | 235.6 |
| `qc_ion_quinate_h2o` | 173.0455 | quinic | 2 / 198 | 2 / 2 | 1.00 (0.010) | 99.0 | 3 / 28 (4) | 0.11 | 66.8 |
| `qc_ion_caffeate` | 179.0350 | caffeic_any | 8 / 196 | 1 / 2 | 0.12 (0.010) | 12.2 | 1 / 20 (2) | 0.05 | 62.1 |
| `qc_ion_gallate` | 169.0142 | gallic_any | 1 / 199 | 1 / 1 | 1.00 (0.005) | 199.0 | 2 / 18 (3) | 0.11 | 92.4 |
| `qc_ion_glucuronate_c6h7o6` | 175.0248 | glucuronide | 2 / 198 | 0 / 1 | 0.00 (0.005) | 0.0 | 0 / 12 (1) | 0.00 | 0.0 |

"n/a" marks a ratio with no fires or no carriers.

### Other features (39 rows: 28 kept, 11 dropped)

The firing rule in brackets is only the threshold used for the precision column; the features are continuous. KS is `diagnose.source_shift` between np-examples and enveda-180: large values mean the feature tracks the difference in chemistry between the two sources (nitrogen, halogens, sugars), which is what these features are for.

| Feature | Status | Coverage | Fires (rule) | Group tested | true / carriers | precision (base) | lift | AUC | KS np vs e180 |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `qc_iso_m1_ratio` | verified_local | 0.90 | | | | | | | 0.24 |
| `qc_iso_m2_ratio` | verified_local | 0.81 | 20 (>= 0.15) | has_ClBr | 20 / 33 | 1.00 (0.102) | 9.8 | 0.93 | 0.29 |
| `qc_iso_m1_n` | dropped | 1.00 | | | | | | | 0.12 |
| `qc_iso_c_est` | dropped | 0.21 | | | | | | | 0.39 |
| `qc_iso_frag_m2` | verified_local | 1.00 | 20 (>= 0.25) | has_ClBr | 17 / 39 | 0.85 (0.098) | 8.7 | 0.70 | 0.04 |
| `qc_chain_h2o_n` | verified_local | 1.00 | 36 (>= 2) | oh_aliph2 | 21 / 70 | 0.58 (0.175) | 3.3 | 0.64 | 0.16 |
| `qc_chain_co_n` | verified_local | 1.00 | 122 (>= 2) | oh_phenol | 45 / 68 | 0.37 (0.170) | 2.2 | 0.77 | 0.27 |
| `qc_chain_sugar_n` | dropped | 1.00 | 27 (>= 1) | sugar_o | 18 / 27 | 0.67 (0.068) | 9.9 | 0.82 | 0.12 |
| `qc_chain_sugar_mass` | verified_local | 1.00 | 27 (>= 1) | sugar_o | 18 / 27 | 0.67 (0.068) | 9.9 | 0.83 | 0.12 |
| `qc_chain_sugar_rad_ratio` | dropped | 0.07 | | | | | | | |
| `qc_chain_ch2_ladder` | verified_local | 1.00 | 33 (>= 8) | steroid | 12 / 16 | 0.36 (0.040) | 9.1 | 0.95 | 0.24 |
| `qc_ev_nitrogen` | verified_local | 1.00 | 228 (>= 0.5) | has_N | 223 / 293 | 0.98 (0.733) | 1.3 | 0.94 | 0.37 |
| `qc_ev_sulfur` | verified_local | 1.00 | 9 (>= 0.2) | has_S | 7 / 65 | 0.78 (0.163) | 4.8 | 0.58 | 0.04 |
| `qc_ev_phosphorus` | verified_local | 1.00 | 8 (>= 0.2) | has_P | 1 / 2 | 0.12 (0.005) | 25.0 | 0.99 | 0.04 |
| `qc_ev_halogen` | verified_local | 1.00 | 28 (>= 0.25) | has_ClBrI | 24 / 40 | 0.86 (0.100) | 8.6 | 0.79 | 0.04 |
| `qc_ev_glycoside` | verified_local | 1.00 | 54 (>= 0.3) | any_sugar | 27 / 29 | 0.50 (0.072) | 6.9 | 0.98 | 0.26 |
| `qc_ev_c_glycoside` | verified_local | 1.00 | 6 (>= 0.1) | hexoside_c | 2 / 2 | 0.33 (0.005) | 66.7 | 0.99 | 0.03 |
| `qc_ev_acyl` | verified_local | 1.00 | 50 (>= 0.3) | acyl_any | 15 / 19 | 0.30 (0.048) | 6.3 | 0.91 | 0.25 |
| `qc_ev_peptide` | dropped | 1.00 | 68 (>= 0.66) | peptide_bond2 | 2 / 7 | 0.03 (0.018) | 1.7 | 0.71 | 0.27 |
| `qc_ev_terpenoid` | verified_local | 0.91 | 23 (>= 0.3) | steroid | 8 / 16 | 0.35 (0.044) | 7.9 | 0.92 | 0.28 |
| `qc_ev_aromatic` | dropped | 0.91 | 31 (>= 0.3) | arom_ring | 29 / 243 | 0.94 (0.668) | 1.4 | 0.65 | 0.22 |
| `qc_md_rmd_wmean` | verified_local | 1.00 | | | | | | | 0.10 |
| `qc_md_rmd_low_minus_high` | dropped | 0.99 | | | | | | | 0.17 |
| `qc_md_neg_share` | verified_local | 1.00 | 36 (>= 0.1) | has_heavy | 32 / 97 | 0.89 (0.242) | 3.7 | 0.79 | 0.12 |
| `qc_md_even_share` | verified_local | 1.00 | 229 (>= 0.3) | has_N | 213 / 293 | 0.93 (0.733) | 1.3 | 0.88 | 0.30 |
| `qc_sf_explained_share` | dropped | 1.00 | 299 (>= 0.999) | no_halogen | 252 / 322 | 0.84 (0.805) | 1.1 | 0.60 | 0.10 |
| `qc_sf_cho_share` | verified_local | 1.00 | 93 (>= 0.95) | cho_only | 81 / 104 | 0.87 (0.260) | 3.4 | 0.97 | 0.47 |
| `qc_sf_need_n_share` | verified_local | 1.00 | 185 (>= 0.2) | has_N | 184 / 293 | 0.99 (0.733) | 1.4 | 0.95 | 0.40 |
| `qc_sf_need_sp_share` | verified_local | 1.00 | 78 (>= 0.05) | has_SP | 44 / 67 | 0.56 (0.168) | 3.4 | 0.83 | 0.34 |
| `qc_sf_min_n` | verified_local | 0.97 | 235 (>= 1) | has_N | 232 / 285 | 0.99 (0.731) | 1.4 | 0.89 | 0.49 |
| `qc_sf_min_o` | verified_local | 0.97 | | | | | | | 0.04 |
| `qc_sf_min_c` | dropped | 0.97 | | | | | | | 0.14 |
| `qc_add_deadduct` | verified_local | 0.17 | | | | | | | 0.50 |
| `qc_add_counterion` | dropped | 0.25 | | | | | | | 0.22 |
| `qc_add_na_retained` | verified_local | 0.14 | | | | | | | 0.30 |
| `qc_ce_h2o_low_minus_high` | verified_local | 0.50 | | | | | | | 0.22 |
| `qc_ce_first_loss_ev` | dropped | 0.43 | | | | | | | 0.20 |
| `qc_pair_dict_share` | verified_local | 1.00 | | | | | | | 0.29 |
| `qc_pair_n_losses` | verified_local | 1.00 | 57 (>= 3) | oh_any | 39 / 161 | 0.68 (0.403) | 1.7 | 0.69 | 0.35 |

The same features on the library check (same thresholds): `qc_iso_m2_ratio` 129 true of 136 fires (precision 0.95); `qc_iso_frag_m2` precision 0.73; `qc_ev_halogen` precision 0.76; `qc_ev_glycoside` AUC 0.93, 91 of 117 glycosides; `qc_chain_sugar_mass` precision 0.44, lift 24; `qc_ev_terpenoid` AUC 0.92; `qc_chain_ch2_ladder` AUC 0.82 for steroids; `qc_sf_need_n_share` precision 0.99, AUC 0.88; `qc_sf_cho_share` AUC 0.85; `qc_ev_nitrogen` AUC 0.86; `qc_md_even_share` AUC 0.81; `qc_md_neg_share` AUC 0.74; `qc_ev_phosphorus` 19 of 37 phosphorus compounds at precision 0.25; `qc_ev_c_glycoside` 4 of 9 C-glycosides among 27 fires.

Checks that are not a group lift:

- `qc_md_rmd_wmean`: Spearman +0.64 with the H/C ratio of the label formula; AUC 0.83 for steroids.
- `qc_sf_min_n`, `qc_sf_min_o`: the floor exceeded the true count in 10 and 4 of 390 molecules. Seven of the ten nitrogen cases contain F, Cl or Br, which the enumeration does not include.
- `qc_chain_sugar_mass`: 27 molecules have a chain, 18 are O-glycosides; the residue count is exact for 13 of the 27.
- `qc_chain_h2o_n`: Spearman 0.35 with the number of aliphatic hydroxyls; AUC 0.72 for steroids.
- `qc_chain_co_n`: AUC 0.82 for flavonoids, 0.77 for a phenolic hydroxyl.
- `qc_chain_ch2_ladder`: planned as a lipid marker; the data say polycyclic hydrocarbon skeleton (AUC 0.95 for steroids on the sample, 0.82 in the library check, 0.50 for eight CH2 in a row). Kept under that meaning. Spearman 0.58 with `qc_ev_terpenoid`.
- `qc_add_deadduct` (69 molecules): AUC 0.66 for nitrogen, 0.37 for glycosides.
- `qc_add_na_retained` (56 molecules): Spearman +0.31 with O/C; AUC 0.72 for glycosides (5 carriers).
- `qc_ce_h2o_low_minus_high` (199 molecules): AUC 0.67 for an aliphatic hydroxyl, 0.74 for steroids.
- `qc_pair_dict_share`: AUC 0.80 for glycosides, 0.24 for nitrogen; Spearman +0.36 with O/C. `qc_pair_n_losses`: Spearman +0.35 with the number of O-functional groups, 0.41 with `qc_pair_dict_share`.

Redundancy (`diagnose.redundancy`, absolute Spearman of 0.97 or more among all 121 columns): `qc_chain_sugar_n` with `qc_chain_sugar_mass` (0.9997; the count was dropped), `qc_nl_h2o` with `qc_chain_h2o_n` (0.98; kept, the correlation is the shared zeros and the chain separates 86 single from 36 repeated water losses), `qc_ion_quinate` with `qc_ion_quinate_h2o` (1.0 on two shared molecules; both are interface columns).

## Most and least convincing

Ten most convincing detectors (sample numbers; library check in brackets):

1. `qc_sf_need_n_share` at 0.2 or more: 184 of 185 molecules contain nitrogen, AUC 0.95.
2. `qc_sf_cho_share`: AUC 0.97 for a CHO-only formula; at 0.95 or more, precision 0.87 against a base rate of 0.26.
3. `qc_iso_m2_ratio` at 0.15 or more: 20 of 20 contain Cl or Br, lift 9.8 (129 of 136).
4. `qc_ev_glycoside`: AUC 0.98; 27 of 29 glycosides at 0.3 or more (AUC 0.93).
5. `qc_nl_hexose`: lift 10.2, 17 of 23 hexosides (lift 28.3, 53 of 93).
6. `qc_nl_nh3`: lift 7.2 for an NH2 group, precision 0.58 (lift 8.5, 207 true of 315 fires).
7. `qc_nl_ch5n`: precision 0.84 for N-methyl, lift 7.2 (0.89, lift 7.9).
8. `qc_nl_hf`: precision 0.91 for fluorine, lift 8.5 (0.98, 156 true of 159 fires).
9. `qc_nl_co2`: lift 3.3 for a carboxylic acid (precision 0.81, lift 5.4, 380 true of 470 fires).
10. `qc_ion_bromide`: 3 of 3 on the sample (53 true of 59 fires, 53 of 55 carriers); interface only because bromine is rare.

Five least convincing that are still returned:

1. `qc_ion_hso4`: no sulfate ester in either set, yet it fires for 33 library structures. In the first library run (50-count floor) 33 of its 36 firing structures contained no sulfur at all. Unverified and suspect.
2. `qc_ion_hydroxybenzyl`: precision 0.09, lift 3.4 on the sample and 1.9 in the library check.
3. `qc_nl_c3h9n`: 0 of 9 sample fires and 1 of 57 library fires carry a trimethylammonium group.
4. `qc_nl_pentose` and `qc_ion_pent_oxonium`: 1 pentoside among 16 and 14 sample fires (library precision 0.03 and 0.02).
5. `qc_nl_malonyl`, `qc_nl_hexnac`, `qc_ion_hexnac_oxonium`, `qc_ion_glucuronate_c6h7o6`: no carrier fired in either set; every fire is a coincidence.

## What was tried and dropped

Features (ledger rows with `status="dropped"`):

- **No association found**: `qc_md_rmd_low_minus_high`, `qc_ce_first_loss_ev`, `qc_add_counterion`, `qc_iso_m1_n`.
- **The mechanism did not hold on the data**: `qc_ev_peptide` (residue-mass differences occur between fragments of any amide: 68 fires, 2 peptides), `qc_ev_aromatic` (AUC 0.65 for a group with base rate 0.67), `qc_sf_explained_share` (does not find halogens), `qc_chain_sugar_rad_ratio` (flavonol 3-O-glycosides showed no higher radical-aglycone ratio: 3 sample and 8 library molecules).
- **Worse than the simple version**: `qc_iso_c_est`.
- **Redundant or implied**: `qc_chain_sugar_n`, `qc_sf_min_c`.

Vocabulary candidates that were scanned and not added (sample lift in brackets unless stated):

- Losses: O and OH radical (the 13C satellite of the water-loss ion sits 4.5 mDa from the OH-radical product), N2 (3 fires), NO2 radical (0 of 3 nitro compounds among 14 fires), benzoic acid (0.8; library 1.5), benzoyl ketene (library 0 of 194), cinnamic acid (0 of 17 fires), C2H4O (0), C2H6 (0.8), acetone (1.3), C3 to C5 carboxylic acids other than C5H8O2 (2 to 4 against a loose group), 2 CO, 2 and 3 H2O (folded into the chain features), HMG (no carrier; its acid loss C6H10O5 equals a hexose residue), deoxyribose (2 carriers), sinapoyl and cinnamoyl (3 carriers each).
- Ions: tropylium C7H7+ (1.2; fires in 55% of positive-mode molecules), phenyl C6H5+ (1.0), Phe immonium 120.0808 (2.4), Tyr immonium 136.0757 (0 of 17 fires), Trp immonium 159.0917 (0 of 9), acetyl cation (2.8), prenyl cation C5H9+ (2.1), pyridinium (2.3), chloride (0 fires among 12 chlorinated molecules with negative spectra), CN-, SCN-, NO2- (no fires), acetate (mixed), coumarate (3.3), ferulate (no carrier), feruloyl and sinapoyl acylium (no carrier).

## Vocabulary

`NEUTRAL_LOSSES`: 40 seed ids plus 7. First batch: `c2h6o`, `ch3no`, `c4h8o4`, `c3h6o3`, `dihexose`, `hex_dhex`. Second batch: `c5h8o2`.

`DIAGNOSTIC_IONS`: 35 ids, none seeded. Positive: `hex_oxonium`, `hex_oxonium_2h2o`, `sugar_c4h5o2`, `dhex_oxonium`, `dhex_oxonium_h2o`, `pent_oxonium`, `hexnac_oxonium`, `phosphocholine`, `hydroxybenzyl`, `methoxybenzyl`, `flav_13a_pos`, `caffeoyl_acylium`, `indole_c10h10n`, `indole_c9h8n`, `piperidine_c5h10n`, `tropane_c8h14n`, `isoquinoline_c11h14no2`, `adenine`, `guanine`, and in the second batch `benzoyl_c7h5o`. Negative: `hso4`, `so3_rad`, `po3`, `h2po4`, `bromide`, `iodide`, `quinate`, `quinate_h2o`, `caffeate`, `gallate`, `flav_13a_neg`, `hex_c6h9o5`, `sugar_c5h5o3`, `glucuronate_c6h7o6`, `phenoxide`.

Seed losses that proved unreliable on the sample keep their column and say so in their notes: `c3h9n`, `c5h8`, `pentose`, `hexnac`, `malonyl`, `feruloyl`, `so3`, `h2so4` (the last five because the sample has no carrier).

## Sources and licences

No code, table or data file was copied; masses are computed from `features.common.chem`.

| Source | Used for | Licence |
| --- | --- | --- |
| Böcker and Dührkop, "Fragmentation trees reloaded", J Cheminform 2016 ([PMC4736045](https://pmc.ncbi.nlm.nih.gov/articles/PMC4736045/)), read 2026-10-09 | Which small losses are common, the allowed radical losses, 10 ppm with an absolute floor | CC BY 4.0 |
| Kind and Fiehn, "Seven Golden Rules", BMC Bioinformatics 2007 ([PMC1851972](https://pmc.ncbi.nlm.nih.gov/articles/PMC1851972/)), read 2026-10-09 | Element-ratio limits in `formula.py` (common ranges N/C 1.3, O/C 1.2, with offsets for small ions) | CC BY 2.0 |
| "Fragmentation patterns of phenolic C-glycosides" ([PMC11243344](https://pmc.ncbi.nlm.nih.gov/articles/PMC11243344/)), read 2026-10-09 | Cross-ring losses of C-glycosides (120 and 90 Da) | CC BY 4.0 |
| Cuyckens and Claeys, J Mass Spectrom 2004, 39:1 (doi 10.1002/jms.585) | Glycoside Y/Z/X nomenclature, retro-Diels-Alder ions. Only the abstract was reachable; the ion assignments are standard and were recomputed | Facts only |
| msbuddy ([repository](https://github.com/Philipbear/msbuddy)), README read 2026-10-09 | The idea of bottom-up sub-formula annotation; no code used | Apache-2.0 |
| matchms | Not used | Apache-2.0 |
| MS-DIAL / MS-FINDER ([MsdialWorkbench](https://github.com/systemsomicslab/MsdialWorkbench)) | Licence checked; no list copied | LGPL-3.0 (source), CC BY 4.0 (assemblies) |
| MassQL documentation, read 2026-10-09 | Nothing adopted; the page states no licence | Not stated |

Nothing NIST-derived was used. MS2LDA / MotifDB was not read.

## Open questions and limits

- **The hidden test's offset.** Training fragments in positive mode are +0.5 mDa; the hosts say the test was corrected. Detectors are safe either way at a 3 mDa floor, but any likelihood on residuals needs to know. F1's label-free check (neutral mass from positive against negative adducts of one molecule) can measure it at run time.
- **Isotope transmission in the hidden test.** All transmission numbers come from enveda-180 and np-examples. If the test used another isolation width, `qc_iso_m1_ratio` scales and the "never in negative mode" rule for M+2 may not hold.
- **Groups the validation sets do not contain**: sulfate esters, N-acetylhexosamines, malonyl esters; one glucuronide; two to four quinic and gallic acid derivatives; two C-glycosides on the sample (nine in the library check). Their detectors rest on the literature.
- **Truth groups are F2's own SMARTS** and are narrow in places (hydroxybenzyl, steroid for "terpenoid"), which understates some precisions. F4's map uses F3's definitions.
- **Tolerance.** Detectors were validated at 3 mDa / 10 ppm only. A count-dependent window would sharpen the sub-formula features; `MassTol` has no such field.
- **`qc_ion_hso4`** fires without sulfur in the library check and has no carrier to confirm it. Treat it as unverified until a sulfate ester is tested.

## Notes on shared code

- `chem.isotope_ratios()[1]` returns a full M+2 ratio including 13C2 and 18O. Nothing measurable under the +2.0 Da cut corresponds to it. A helper returning the heavy-element part (0.320 nCl + 0.973 nBr + 0.045 nS) would prevent a wrong comparison.
- `MassTol` has no fragment offset and no way to express that error depends on counts.
- `MassTol.fragment_ppm`: 8 is enough (recommendation above).
- `diagnose.source_shift` emits a scipy warning for columns that are constant in one source; harmless.

## Addendum 2026-10-10: sourcing and chemistry validation

Written by the loose-ends agent and filed by the orchestrator. `compute.py`, `detect.py`, `peaks.py` and `formula.py` are unchanged, and the 68 `qc_` ranker columns that existed before are bit-identical in the rebuilt sample matrices. What changed: four ions were appended to the vocabulary, eleven statuses moved, source fields were corrected, and each dictionary row's notes gained its carrier numbers. The family now has 125 ledger rows: 79 ranker features (51 dictionary detectors and 28 others), 35 interface columns and 11 dropped. `compute` returns 114 columns. 38 tests pass. (Orchestrator, 2026-10-11: the eleven promotions were switched off afterwards, so the ledger has 68 ranker features and 46 interface columns; see "What the numbers decided" below.)

### Carriers from all of training

The sample could not test the rare chemistries. F3's SMARTS were therefore run on all 275,810 training structures (`features/f3_cs/validation_census.csv`), and a case-control set was drawn in one bounded pass over `train.parquet` (`python -m features.tools.build_carriers`, seed 20261010): 6,721 pseudo-molecules and 42,169 spectra, test adducts only, 157 to 1,159 Da, at most 16 spectra each. A pseudo-molecule is one structure seen through one source library and one instrument class: timsTOF (2,182 pseudo-molecules and 10,107 spectra; 1,937 from enveda-180 and 245 from enveda-np-examples) or another high-resolution instrument (4,539 and 32,062; pluskal_ms2, gnps, spectraverse, massbank, riken, mona and msdial). Each class has 1,200 random controls and up to 150 carriers per named group. 223 of the pseudo-molecules are structures of the 400-molecule sample.

`python -m features.f2_qc.validate_carriers` writes `validation_carriers.csv` (244 rows) and `measured_carriers.py`, which the notes quote. Per detector, group and class: recall is fires among carriers where the detector was observable; the false-positive rate is fires among the random controls without the group; base is the share of carriers among training structures of that class; precision is Bayes at that base rate; lift is precision over base. "Fires" is strength above 0. These are case-control diagnostics, not MRR@25.

Each cell of the table reads "carriers firing / carriers; controls firing / controls". Base, precision and lift are for the other instruments. Status: R = ranker before, R+ = promoted now, I = interface, I+ = new interface column.

| Group (F3 id) | Carriers in training | With timsTOF spectra | Detector | Status | timsTOF | Other instruments | Base | Precision | Lift |
| --- | ---: | ---: | --- | --- | --- | --- | ---: | ---: | ---: |
| sulfate | 258 | 0 | `qc_nl_so3` | I | no carrier; 2/1,200 | 81/195; 4/1,185 | 0.28% | 0.257 | 91.7 |
| | | | `qc_nl_h2so4` | I | no carrier; 0/1,200 | 27/195; 3/1,185 | 0.28% | 0.133 | 47.5 |
| | | | `qc_ion_hso4` | I | no carrier; 0/496 | 84/146; 17/474 | 0.53% | 0.079 | 14.9 |
| | | | `qc_ion_so3_rad` | I | no carrier; 4/496 | 68/146; 29/474 | 0.53% | 0.039 | 7.3 |
| phosphate | 4,942 | 2 | `qc_nl_hpo3` | I | 0/2; 6/1,200 | 36/492; 12/1,129 | 4.1% | 0.229 | 5.5 |
| | | | `qc_nl_h3po4` | I | 0/2; 0/1,200 | 44/492; 3/1,129 | 4.1% | 0.593 | 14.3 |
| | | | `qc_ion_po3` | I | 0/2; 0/496 | 69/246; 5/431 | 7.3% | 0.657 | 9.0 |
| | | | `qc_ion_h2po4` | I | 1/2; 1/496 | 38/246; 1/431 | 7.3% | 0.840 | 11.5 |
| phosphocholine | 1,450 | 1 | `qc_ion_phosphocholine` | R+ | 1/1; 16/1,135 | 186/192; 41/1,038 | 0.51% | 0.111 | 21.9 |
| n_trimethyl | 1,805 | 1 | `qc_nl_c3h9n` | I | 0/1; 18/1,200 | 41/314; 18/1,176 | 0.81% | 0.065 | 8.0 |
| hexnac | 638 | 0 | `qc_nl_hexnac` | I | no carrier; 18/1,200 | 14/39; 9/1,068 | 0.049% | 0.020 | 41.8 |
| | | | `qc_ion_hexnac_oxonium` | I | no carrier; 1/1,135 | 25/38; 12/1,023 | 0.049% | 0.027 | 54.6 |
| malonyl_ester | 77 | 0 | `qc_nl_malonyl` | R+ | no carrier; 5/1,200 | 19/61; 15/1,186 | 0.07% | 0.017 | 24.2 |
| glucuronide | 462 | 1 | `qc_nl_hexuronic` | R+ | 1/1; 6/1,200 | 53/229; 14/1,104 | 0.48% | 0.080 | 16.9 |
| | | | `qc_ion_glucuronate_c6h7o6` | I | 0/1; 5/496 | 35/105; 1/463 | 0.55% | 0.459 | 83.9 |
| pentoside, pentoside_n | 651 + 406 | 2 + 2 | `qc_nl_pentose` | R+ | 2/4; 12/1,200 | 145/384; 18/1,171 | 0.97% | 0.195 | 20.0 |
| | | | `qc_ion_pent_oxonium` | I | 1/3; 42/1,135 | 55/318; 31/1,057 | 0.97% | 0.055 | 5.6 |
| hexoside_c | 150 | 3 | `qc_nl_c4h8o4` | R+ | 3/3; 5/1,200 | 99/143; 41/1,185 | 0.16% | 0.032 | 19.4 |
| | | | `qc_nl_c3h6o3` | R+ | 3/3; 5/1,200 | 58/143; 29/1,186 | 0.16% | 0.026 | 16.2 |
| | | | `qc_ev_c_glycoside` | R | 3/3; 2/1,200 | 56/143; 8/1,185 | 0.16% | 0.087 | 53.1 |
| feruloyl_ester | 73 | 0 | `qc_nl_feruloyl` | R+ | no carrier; 13/1,200 | 18/65; 17/1,117 | 0.078% | 0.014 | 17.9 |
| | | | `qc_ion_feruloyl_acylium` | I+ | no carrier; 7/1,135 | 44/52; 31/1,049 | 0.078% | 0.022 | 28.0 |
| | | | `qc_ion_ferulate` | I+ | no carrier; 1/496 | 35/49; 5/453 | 0.14% | 0.086 | 59.2 |
| caffeoyl_ester | 98 | 2 | `qc_nl_caffeoyl` | R+ | 2/2; 10/1,200 | 39/90; 13/1,143 | 0.10% | 0.039 | 36.7 |
| | | | `qc_ion_caffeoyl_acylium` | R | 2/2; 7/1,135 | 66/75; 29/1,059 | 0.10% | 0.033 | 31.1 |
| | | | `qc_ion_caffeate` | R+ | 1/2; 1/496 | 63/75; 6/467 | 0.24% | 0.136 | 56.6 |
| coumaroyl_ester | 131 | 1 | `qc_nl_coumaroyl` | I | 1/1; 2/1,200 | 37/114; 12/1,166 | 0.14% | 0.041 | 30.3 |
| | | | `qc_ion_coumaroyl_acylium` | I+ | 1/1; 10/1,135 | 83/93; 42/1,061 | 0.14% | 0.030 | 21.9 |
| | | | `qc_ion_coumarate` | I+ | 1/1; 1/496 | 87/101; 13/474 | 0.29% | 0.084 | 28.9 |
| galloyl_ester | 102 | 3 | `qc_nl_galloyl` | I | 2/3; 7/1,200 | 31/97; 7/1,158 | 0.11% | 0.056 | 50.0 |
| | | | `qc_ion_gallate` | I | 1/1; 1/496 | 71/82; 4/471 | 0.25% | 0.201 | 81.7 |
| quinic_acid | 29 | 2 | `qc_ion_quinate` | I | 1/1; 0/496 | 17/21; 1/457 | 0.075% | 0.218 | 289.4 |
| | | | `qc_ion_quinate_h2o` | I | 2/2; 8/496 | 20/22; 3/470 | 0.075% | 0.097 | 128.7 |
| tigloyl_ester | 241 | 0 | `qc_nl_c5h8o2` | R+ | no carrier; 20/1,200 | 86/149; 30/1,185 | 0.21% | 0.045 | 21.8 |
| tropane | 91 | 22 | `qc_ion_tropane_c8h14n` | R+ | 18/22; 40/1,134 | 36/58; 16/1,062 | 0.066% | 0.026 | 40.1 |
| prenyl | 984 | 57 | `qc_nl_c5h8` | I | 36/57; 13/1,199 | 28/184; 25/1,176 | 0.99% | 0.067 | 6.8 |
| prenyl, tert_butyl | | | `qc_nl_c4h8` | R | 28/100; 13/1,171 | 66/222; 31/1,157 | 3.4% | 0.279 | 8.3 |
| deoxyhexoside | 824 | 10 | `qc_nl_deoxyhexose` | R | 7/10; 13/1,200 | 78/244; 30/1,161 | 0.72% | 0.082 | 11.4 |
| | | | `qc_ion_dhex_oxonium` | R | 6/10; 32/1,135 | 90/212; 39/1,056 | 0.72% | 0.077 | 10.7 |
| | | | `qc_ion_dhex_oxonium_h2o` | R | 8/10; 36/1,135 | 130/212; 43/1,057 | 0.72% | 0.098 | 13.7 |
| hexoside_o | 3,510 | 28 | `qc_nl_hexose` | R | 18/28; 10/1,200 | 231/761; 20/1,106 | 3.2% | 0.354 | 11.2 |
| | | | `qc_ion_hex_oxonium` | R | 7/26; 8/1,135 | 77/597; 16/1,029 | 3.2% | 0.213 | 6.7 |

On timsTOF, where 10 or more carriers exist, the lifts are: tropane ion 23.1; `qc_nl_c5h8` 57.2; `qc_nl_c4h8` 15.0; `qc_nl_deoxyhexose` 64.4; `qc_ion_dhex_oxonium` 21.3; `qc_ion_dhex_oxonium_h2o` 25.2; `qc_nl_hexose` 76.2; `qc_ion_hex_oxonium` 38.0. The timsTOF base rates behind them are 0.006% to 2.8%, because Enveda-180 holds almost no natural products.

Three limits of these numbers:

1. **Most rare groups have no timsTOF carrier.** Training has no timsTOF structure with a sulfate, N-acetylhexosamine, malonyl, feruloyl or tigloyl-type ester under a test adduct, and one to four of phosphate, phosphocholine, trimethylammonium, glucuronide, pentoside, C-glycoside, caffeoyl, coumaroyl, galloyl and quinic acid carriers. Most timsTOF sugar carriers are the sample's own molecules (24 of the 28 O-hexosides, 7 of the 10 deoxyhexosides). Independent timsTOF evidence exists for tropane (22 carriers, 3 in the sample), prenyl (57, 6) and benzoyl (63, 3).
2. **Other instruments are a stand-in.** Where it can be checked they are a conservative one: in the 57 detector and group pairs with 10 or more carriers in both classes, timsTOF recall is higher in 42 and lower in 15 (median 0.42 against 0.28), and controls fire less often on timsTOF in 83 of 100 pairs. That is still not a timsTOF measurement of the rare groups.
3. **Lift against random training structures is not precision on natural products.** On timsTOF nearly all controls are Enveda-180 compounds, and natural products fire these detectors by coincidence more often, as "A coincidence background limits every heavy loss" already says. On the sample (`validation_sample_sources.csv`, written by `python -m features.f2_qc.validate_carriers --sample-sources`), molecules without the group fire a mapped detector in 4.80% of molecule-detector pairs among the 200 natural products and in 2.01% among the 200 Enveda-180 molecules (657 of 13,682 and 277 of 13,765; 84 detectors).

### What the numbers decided

- **Nothing was demoted or dropped.** Every named detector fires more often for carriers than for controls on the instruments that have carriers (lift 5.5 to 289).
- **The status rule gained a carrier clause.** Where the library check has fewer than 20 carriers, a detector that passes the unchanged sample gate (fires in 2% of sample molecules and in at least 6) now also qualifies on 10 or more true positives in the carrier set, at lift 3 on timsTOF when timsTOF has 20 or more carriers and otherwise at lift 10 on the other instruments. This is the rule's "10 library true positives at lift 3" clause applied to a larger library, with a stricter lift off-instrument. It never overrides a library check that could judge. It was written by the loose-ends agent, not by F2. Passing `carriers=None` in `specs._status` undoes it.
- **Promoted from interface to ranker under that clause (11):** `qc_nl_pentose`, `qc_nl_hexuronic`, `qc_nl_malonyl`, `qc_nl_caffeoyl`, `qc_nl_feruloyl`, `qc_nl_c4h8o4`, `qc_nl_c3h6o3`, `qc_nl_c5h8o2`, `qc_ion_phosphocholine`, `qc_ion_tropane_c8h14n` and `qc_ion_caffeate`. On the sample each fires for 8 to 27 molecules with 0 to 2 true positives, which is why the sample alone could not carry them.
- **Orchestrator decision, 2026-10-11: the promotion is switched off.** `CARRIER_CLAUSE_PROMOTES = False` in `specs.py`. The clause is still measured and tested, but these 11 detectors are interface columns again, so F2 has 68 ranker features and 46 interface columns. The reasons are the next bullet, the cross-instrument evidence, and that the candidate-side counts these detectors would have to interact with are themselves interface columns. They still reach the ranker through F4's agreement columns. Read "35 dictionary columns" below as 46.
- **Their expected precision on natural products is lower than the table suggests.** On the sample's 200 natural products they fire for 2.8% to 12.1% of the molecules without the group (`qc_nl_c4h8o4` 24 of 198, `qc_nl_c3h6o3` 15 of 198, `qc_nl_pentose` 14 of 194, `qc_nl_caffeoyl` 10 of 184, `qc_nl_malonyl` 9 of 200, `qc_nl_hexuronic` 8 of 179, `qc_nl_c5h8o2` 8 of 200, `qc_nl_feruloyl` 7 of 180, `qc_ion_caffeate` 7 of 111, `qc_ion_tropane_c8h14n` 6 of 182, `qc_ion_phosphocholine` 5 of 176). With those rates and the carrier-set recall their likelihood ratios are 4.9 to 31, against lifts of 16 to 57 in the table. That is above the rule's lift of 3, and it mixes recall from one instrument class with false fires from another.
- **Still interface (35 dictionary columns).** 28 fire in fewer than 6 sample molecules or in under 2% of them; 21 of those pass the carrier test (the sulfate, phosphate, N-acetylhexosamine, galloyl, quinic acid and glucuronate detectors, `qc_nl_coumaroyl`, `qc_nl_c5h8` and others). 4 are the new ions below. `qc_ion_hydroxybenzyl` is contradicted by the library check. `qc_ion_pent_oxonium` (lift 5.6) and `qc_nl_c3h9n` (lift 8.0; at strength 0.3 or more, 34 carriers against 2 controls) pass the sample gate and miss the carrier test. All 35 still reach the ranker through F4's agreement columns, now with measured weights.

### Four ions added (third vocabulary batch)

"What was tried and dropped" lists coumarate (sample lift 3.3), ferulate and the feruloyl acylium ion (no carrier). With real carriers they hold, so four ions were appended to `vocab.DIAGNOSTIC_IONS` (39 ions now) and are returned as interface columns.

| Column | Formula and m/z | Carriers firing, other instruments | Controls firing | Natural-product sample molecules without the group firing |
| --- | --- | --- | --- | --- |
| `qc_ion_feruloyl_acylium` | C10H9O3+, 177.0546 | 44 of 52 feruloyl esters | 31 of 1,049 | 16 of 180 |
| `qc_ion_coumaroyl_acylium` | C9H7O2+, 147.0441 | 83 of 93 coumaroyl esters | 42 of 1,061 | 25 of 184 |
| `qc_ion_ferulate` | C10H9O4-, 193.0506 | 35 of 49 | 5 of 453 | 3 of 110 |
| `qc_ion_coumarate` | C9H7O3-, 163.0401 | 87 of 101 | 13 of 474 | 11 of 116 |

The loss detectors for the same esters reach a recall of 0.28 and 0.32. The ions are not ranker features. A new column needs signal of its own on the sample (`specs.NEEDS_SAMPLE_SIGNAL`), and the sample holds no feruloyl ester and one coumaroyl ester. They are interface columns on the strength of the carrier set alone: with and without them F4's sample summaries differ by at most 0.002.

Judged on the carrier set and not added: a C5H10O5 loss for C-glycosides (recall 0.40); N-acetylhexosamine ions at 126.055, 138.055, 168.066 and 186.076 (recall 0.79 to 0.90 against 0.66 for 204.087, but 43 carriers in all of training); choline at 104.107 (recall 0.37; the phosphocholine ion finds the same lipids at 0.97); the C3O2 loss of flavonoids (recall 0.08); a tigloyl acylium ion C5H7O+ (7.6% of controls fire); acid-form losses of the hydroxycinnamoyl esters (recall 0.34 to 0.40, no better than the ketene forms); nortropane C7H12N+ (7% of controls); prenyl cation C5H9+ (8% to 15% of controls).

### What `qc_ion_hso4` matches without sulfur

Bisulfate background in library records from other instruments, not a fragment. Among sulfur-free pseudo-molecules with a negative spectrum it fires for 75 of 185 with the instrument string 'ESI-QFT' (MoNA 47 of 165 and RIKEN 39 of 188 by library), 20 of 934 Orbitrap, 10 of 186 LC-ESI-QTOF, 5 of 165 qtof, 4 of 48 'orbitrap' and 0 of 693 timsTOF. In the 6,000-structure library check, 27 of the 33 firing structures were ESI-QFT records with a peak at m/z 96.9588 or 96.9590 whatever the compound, CHO-only compounds included. `qc_ion_so3_rad` shares it (73 of 185 ESI-QFT, 0 of 693 timsTOF). On real sulfate esters `qc_ion_hso4` fires for 84 of 146, and one of the four sulfate detectors fires for 80%. The detector is sound on timsTOF as far as controls can show (0 of 496); the last item of "Open questions and limits" is resolved. F5 should know that those reference spectra carry a peak that is not a fragment of the labelled structure.

### The 8 ppm recommendation was tested and not adopted

`build_features` and `audit` now take another fragment tolerance (`--fragment-ppm`, `--fragment-abs`, `--tag`; `audit --compare TAG`), and `python -m features.f2_qc.validate --fragment-ppm 8` reruns this report's detector validation without touching `measured.py`.

- **F2 on the sample.** 9 of the 86 dictionary detectors change and every one only loses fires: 1,469 to 1,459 fires and 559 to 555 true positives. Pooled precision is 0.3805 and 0.3804; pooled recall falls from 0.3142 to 0.3120. `qc_ev_halogen` falls from AUC 0.7851 to 0.7723, `qc_pair_n_losses` from 0.6906 to 0.6828 and `qc_chain_h2o_n` from 0.6432 to 0.6360; `qc_iso_frag_m2` and `qc_ev_sulfur` rise by 0.001.
- **F2 on the carrier set.** timsTOF true positives go from 1,945 to 1,940 and control fires from 1,600 to 1,598; on other instruments 6,811 to 6,755 and 1,976 to 1,957. No detector gains a true positive.
- **Other families** (class-2 regime; within-molecule AUC against same-formula decoys): `cf_` is flat (33 of 35 features change, none by 0.005 in strength); `pm_` gains on four formula-level features by 0.007 to 0.011 of auc_all and loses nowhere by 0.005; `qa_` and `qc_` keep a Spearman of at least 0.994 and 0.979 with their 10 ppm values.

8 ppm removes true and false fires in equal proportion and costs halogen evidence, where weak isotope peaks carry the largest mass error. The shared default stays at 10 ppm with a 3 mDa floor. The `MassTol` docstring records this, and the last line of "Notes on shared code" is superseded.

### Sources

These rows supersede the matching rows of "Sources and licences". Web sources were read through a fetch tool that returns a model's reading of the page.

| Source | Read | Verdict |
| --- | --- | --- |
| Boecker and Duehrkop, J Cheminform 2016, 8:5 (CC BY 4.0) | 2026-10-09, full text through the Methods and Tables 2 and 3 | All 15 losses attributed to it are in its Table 3. The table gives formulas only; the group each loss indicates is textbook chemistry, and the source field now says so. |
| Kind and Fiehn, BMC Bioinformatics 2007, 8:105 (CC BY 2.0) | 2026-10-09, full text | The common-range ratio limits in `formula.py` match the paper. |
| Du et al., Molecules 2024, 29(13):2953, PMC11243344 (CC BY 4.0) | 2026-10-09, full text | This is the C-glycoside paper, now cited with its authors. Losses of 120 and 90 Da are in its Table 2, in positive mode. It gives neither formulas nor the X-type labels; those are Domon and Costello nomenclature and the masses are computed here. |
| Cuyckens and Claeys, J Mass Spectrom 2004, 39(1):1-15 | 2026-10-09, abstract only (paywalled) | Exists. The ion assignments are still not verified at the source. |
| MsdialWorkbench README | 2026-10-10 | Source LGPL v3, assemblies CC BY 4.0: verified. Nothing copied. |
| MassQL | 2026-10-10, GitHub licence record | The repository is MIT. The row above says the documentation page states no licence; both are true. Nothing adopted. |
| MS2LDA and MotifDB | 2026-10-09, three abstracts; the site returned 503 | Read as an idea only (co-occurring fragments and losses), which led to checking the hydroxycinnamoyl ions. No motif set was downloaded or used. |
| Kaggle thread 743395 | 2026-10-10, in the browser, signed out | The participant report is as this report describes it: fragments 0.49 mDa higher in [M+H]+ than in [M-H]- spectra, traced to a neutral sodium mass in the calibrant list. A host replied that the team was tracking down which test spectra were processed with that version. |
| Kaggle thread 746954 | 2026-10-10, in the browser, signed out | The post is by Kaggle staff, not by the hosts, and says the rerun test data were updated to fix an electron-mass error in some peak masses. Read "the hosts say" in "Fragment mass accuracy" accordingly. |
| `enveda/enveda-180`, `ms_prepper/calibration.py` and `pipeline.py` (MIT) | 2026-10-10, lines read directly | The positive calibrants use the neutral sodium mass 22.989769, and one m/z calibrator is applied to MS1 signals, MS2 fragments and precursor values. Precursor and fragment m/z therefore carry the offset together. |

Nothing NIST-derived is used; that statement stands.

### What this changes in "Open questions and limits"

- "Groups the validation sets do not contain" are now measured on other instruments, with the limits above. They are still not measured on timsTOF.
- "Tolerance" was compared at 8 ppm; see above.
- `qc_ion_hso4` is explained; see above.
