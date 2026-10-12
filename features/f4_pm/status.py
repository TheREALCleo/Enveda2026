"""Status and notes per F4 feature: name -> (status, notes). Pure data.

Kept apart from specs.py so that the definitions stay stable while statuses
move. A name that is not listed is `planned`. Numbers in the notes are from
`python -m features.f4_pm.diagnose_f4` on the 400-molecule sample with the
real F1 / F2 / F3 outputs (REPORT.md has the full table).
"""
from __future__ import annotations

from features.f4_pm.evmap import RETIRED

STATUS: dict[str, tuple[str, str]] = {name: ("dropped", reason) for name, reason in RETIRED.items()}

STATUS.update({
    # mass
    "pm_mass_abs_ppm": ("dropped", "Redundant: |Spearman| 0.988 with pm_mass_abs_z, which is the same error on a calibrated scale."),
    "pm_mass_chi2": ("dropped", "Redundant: |Spearman| 0.990 with pm_mass_z_max (identical for single-adduct molecules)."),
    "pm_mass_n_within": ("dropped", "Within a molecule it is pm_mass_frac_within times a constant (same AUC 0.892 against other formulas); the adduct count is F1's qa_cmp_n_adducts."),
    "pm_mass_abs_z_core": ("dropped", "Redundant: |Spearman| 0.974 with pm_mass_abs_z. Its better auc_formula (0.039 against 0.052) is on a different set of molecules (374 with a core adduct, 391 in all); pooling variants on the same molecules gave 0.049-0.055."),
    # isotope
    "pm_iso_m1_abs_err": ("dropped", "No signal: auc_formula 0.484 (0.476 with any assumed transmission 0.8-1.0). The measured M+1 is 0.40-1.12 x theory (10th-90th percentile) because of the isolation window, wider than the differences between formulas in a 10 ppm window."),
    "pm_iso_m1_abs_logratio": ("dropped", "No signal: auc_formula 0.491; redundant with pm_iso_m1_abs_err (|Spearman| 0.971)."),
    "pm_iso_m2_abs_err": ("dropped", "Redundant: |Spearman| 0.986 with pm_iso_heavy_match, the bounded form."),
    "pm_iso_m2m1_err": ("dropped", "Redundant: |Spearman| 0.981 with pm_iso_m2_err; dividing by the measured M+1 did not help (auc_formula 0.578 against 0.580)."),
    "pm_iso_pattern_dist": ("dropped", "Adds the uninformative M+1 error to the M+2 error: auc_formula 0.345 against 0.327 for the M+2 error alone."),
    # explanation
    "pm_fx_int_share_min": ("dropped", "Redundant: |Spearman| 0.978 with pm_fx_int_share."),
    # evidence
    "pm_ev_sugar_type_gap": ("dropped", "No signal: auc_var_iso 0.491 over 19 molecules; isomers of a glycoside mostly carry the same sugar types."),
    "pm_ev_loss_formula_share": ("dropped", "Redundant: |Spearman| 0.993 with pm_ev_loss_formula_conflict, which has full coverage (0.669 here)."),
    # adduct
    "pm_ad_cat_ratio_base": ("dropped", "No signal: auc_var_iso 0.484 over 12 molecules; log10 Na/H base-peak ratio is -1.6 without and -1.9 with a basic amine on 57 truths (6 with an amine)."),
    "pm_ad_cat_no_chelate": ("dropped", "Mechanism not supported: 41 of the 67 sample truths with a sodium or potassium adduct have no O-C-C-O pair (cs_ion_n_chelate = 0); auc_var_iso 0.578 in the wrong direction."),
    "pm_ad_anion_ratio_acid": ("dropped", "Input gone: F1 dropped qa_sig_logratio_fa_mh (3% coverage, 13 molecules)."),
    "pm_ad_polarity_ratio_site": ("dropped", "Confounded and no better than the class alone: uncentred auc_var_iso 0.438, centred at the sample median 0.513-0.530, the acid-base class without the ratio 0.568; the class is already in pm_ad_neg_seen_base_only and pm_ad_deprot_acid_gap."),
    # pool
    "pm_pool_formula_count": ("dropped", "Within a molecule it is pm_pool_formula_share times a constant (same AUC); the list size is pm_pool_log_size."),
})

STATUS.update({
    "pm_iso_m1_err": ("dropped", "No signal: auc_formula 0.478 on 352 molecules. Replaced by pm_iso_c_est_err, which corrects the isolation-window transmission with F2's fragment-satellite estimate."),
    "pm_iso_c_est_abs_err": ("dropped", "Same idea as pm_iso_c_est_err, which a tree can fold; weaker alone (auc_formula 0.445, i.e. 0.555 for 'smaller is better', over 47 molecules)."),
    "pm_ev_co_chain_deficit": ("dropped", "No signal: auc_var_iso 0.530 over 194 molecules; successive CO losses also come from ring contraction of ethers and are not limited by the count of carbonyl and phenol oxygens."),
    "pm_ev_aromatic_net": ("dropped", "Wrong direction: auc_var_iso 0.430 over 40 molecules, auc_formula 0.458. C7H7+ and C6H5+ also form from alicyclic polyenes, so penalising candidates without an aromatic ring hurts true terpenoids."),
    "pm_ev_peptide_net": ("dropped", "Too weak: auc_var_iso 0.534 over 79 molecules, auc_formula 0.512; two residue-mass differences among ten peaks are frequent by coincidence."),
})

STATUS.update({
    "pm_iso_c_est_err": ("dropped", "Input gone: F2 dropped qc_iso_c_est (its transmission correction made the carbon estimate worse, median relative error 0.45 against 0.20). While it existed: coverage 0.21, auc_formula 0.617 signed and 0.445 unsigned over 47 molecules."),
    "pm_ev_sugar_chain_gap": ("dropped", "Input gone: F2 dropped qc_chain_sugar_n as redundant with qc_chain_sugar_mass. Replaced by pm_ev_sugar_mass_gap. While it existed: auc_var_iso 0.389 over 19 molecules."),
})

# Generated from data/fe_sample/cache_f4/diag.csv (python -m features.f4_pm.diagnose_f4 --notes rewrites the
# measured first sentence; last run 2026-10-10 with the revised evidence map and measured weights).
# An AUC under 0.5 means lower is better. auc_formula: truth against decoys of another formula;
# auc_isomer: against decoys of the true formula.
STATUS.update({
    "pm_mass_ppm": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00; auc_formula 0.501 over 223 molecules (auc_all 0.507); identical for isomers. Signed; a ranker folds it at zero. No direction of its own (auc_formula 0.50)."),
    "pm_mass_ppm_raw": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00; auc_formula 0.501 over 223 molecules (auc_all 0.507); identical for isomers. Uncalibrated fallback, |Spearman| 0.94 with pm_mass_ppm; kept because the positive-mode offset may be absent in the hidden test (see Params.electron_offset)."),
    "pm_mass_abs_z": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00; auc_formula 0.052 over 223 molecules (auc_all 0.354); identical for isomers."),
    "pm_mass_z_max": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00; auc_formula 0.054 over 223 molecules (auc_all 0.355); identical for isomers."),
    "pm_mass_frac_within": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00; auc_formula 0.892 over 223 molecules (auc_all 0.629); identical for isomers."),
    "pm_mass_abs_z_pos": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 0.95; auc_formula 0.062 over 207 molecules (auc_all 0.360); identical for isomers."),
    "pm_mass_abs_z_neg": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 0.46; auc_formula 0.078 over 125 molecules (auc_all 0.341); identical for isomers."),
    "pm_mass_pol_agree": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 0.40; auc_formula 0.872 over 109 molecules (auc_all 0.642); identical for isomers."),
    "pm_iso_m2_err": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 0.84, non-zero in 40% of pairs; auc_formula 0.560 over 178 molecules (auc_all 0.515); identical for isomers."),
    "pm_iso_heavy_match": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 0.84; auc_formula 0.699 over 178 molecules (auc_all 0.565); identical for isomers. Conditional on molecules where it varies across formulas: auc_formula 0.79 over 123 molecules."),
    "pm_iso_frag_heavy_net": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00, non-zero in 9% of pairs; auc_formula 0.519 over 223 molecules (auc_all 0.508); identical for isomers. Conditional on molecules where formulas disagree about Cl/Br: auc_formula 0.70 over 21 molecules."),
    "pm_iso_heavy_missing": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 0.84, non-zero in 3% of pairs; auc_formula 0.467 over 178 molecules (auc_all 0.491); identical for isomers."),
    "pm_fx_int_share": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00; auc_formula 0.608 over 223 molecules (auc_all 0.535); identical for isomers."),
    "pm_fx_peak_share": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00; auc_formula 0.564 over 223 molecules (auc_all 0.523); identical for isomers."),
    "pm_fx_soft_share": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00; auc_formula 0.853 over 223 molecules (auc_all 0.620); identical for isomers. With the count-based sigma F2 measured; the m/z-only sigma gave auc_formula 0.850."),
    "pm_fx_soft_share_min": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00; auc_formula 0.816 over 223 molecules (auc_all 0.609); identical for isomers."),
    "pm_fx_soft_share_pos": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 0.95; auc_formula 0.866 over 207 molecules (auc_all 0.616); identical for isomers."),
    "pm_fx_soft_share_neg": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 0.46; auc_formula 0.772 over 125 molecules (auc_all 0.616); identical for isomers."),
    "pm_fx_ee_share": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00; auc_formula 0.632 over 223 molecules (auc_all 0.554); identical for isomers."),
    "pm_fx_oe_share": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00; auc_formula 0.442 over 223 molecules (auc_all 0.474); identical for isomers."),
    "pm_fx_sensible_loss_share": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00; auc_formula 0.707 over 223 molecules (auc_all 0.573); identical for isomers."),
    "pm_fx_max_unexpl": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00; auc_formula 0.341 over 223 molecules (auc_all 0.447); identical for isomers."),
    "pm_fx_n_unexpl_strong": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00, non-zero in 40% of pairs; auc_formula 0.377 over 223 molecules (auc_all 0.459); identical for isomers."),
    "pm_fx_top5_unexpl": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00, non-zero in 41% of pairs; auc_formula 0.339 over 223 molecules (auc_all 0.447); identical for isomers."),
    "pm_fx_abs_ppm": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00; auc_formula 0.273 over 223 molecules (auc_all 0.417); identical for isomers."),
    "pm_fx_abs_mda": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00; auc_formula 0.158 over 223 molecules (auc_all 0.382); identical for isomers."),
    "pm_fx_mda_mad": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00; auc_formula 0.281 over 222 molecules (auc_all 0.426); identical for isomers."),
    "pm_fx_chance_share": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00; auc_formula 0.340 over 223 molecules (auc_all 0.452); identical for isomers."),
    "pm_fx_excess_share": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00; auc_formula 0.803 over 223 molecules (auc_all 0.602); identical for isomers."),
    "pm_fx_n_expl_per_peak": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00; auc_formula 0.312 over 223 molecules (auc_all 0.452); identical for isomers."),
    "pm_fx_int_share_hi": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 0.99; auc_formula 0.617 over 222 molecules (auc_all 0.533); identical for isomers."),
    "pm_fx_rdbe_over_share": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00; auc_formula 0.368 over 223 molecules (auc_all 0.459); identical for isomers."),
    "pm_fx_need_hetero_share": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 0.90; auc_formula 0.619 over 143 molecules (auc_all 0.538); identical for isomers."),
    "pm_fx_need_n_share": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 0.89; auc_formula 0.560 over 139 molecules (auc_all 0.516); identical for isomers."),
    "pm_fx_need_sp_share": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 0.22; auc_formula 0.634 over 38 molecules (auc_all 0.529); identical for isomers."),
    "pm_fx_need_halogen_share": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 0.24; auc_formula 0.592 over 57 molecules (auc_all 0.542); identical for isomers."),
    "pm_ev_hexose_net": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00, non-zero in 6% of pairs; auc_all 0.513, auc_formula 0.544, auc_isomer 0.501; varies among truth and isomer decoys in 11 molecules, auc there 0.531. Where a hexose signal exists the truth agrees in 17 molecules and conflicts in 6; decoys agree in 37 pairs and conflict in 241 (counted with the first-pass map; the 2026-10-09 revision moved two decoy pairs from neutral to conflict). The isomer AUC is low because isomers of a glycoside are mostly glycosides too."),
    "pm_ev_hexose_miss": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00, non-zero in 1% of pairs; auc_all 0.504, auc_formula 0.515, auc_isomer 0.499; varies among truth and isomer decoys in 10 molecules, auc there 0.455."),
    "pm_ev_sugar_other_net": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00, non-zero in 22% of pairs; auc_all 0.518, auc_formula 0.542, auc_isomer 0.507; varies among truth and isomer decoys in 14 molecules, auc there 0.683. Entries behind it on real carriers (other high-resolution instruments, validation_carriers.csv): deoxyhexose loss 78 of 244 deoxyhexosides against 30 of 1,161 controls; pentose loss 145 of 384 against 18 of 1,171; hexuronic acid loss 53 of 229 against 14 of 1,104; HexNAc loss 14 of 39 against 9 of 1,068; C-glycoside loss C4H8O4 99 of 143 against 41 of 1,185. On timsTOF training holds 1 to 10 carriers of each."),
    "pm_ev_sugar_other_miss": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00, non-zero in 2% of pairs; auc_all 0.510, auc_formula 0.522, auc_isomer 0.497; varies among truth and isomer decoys in 20 molecules, auc there 0.451."),
    "pm_ev_acyl_net": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00, non-zero in 25% of pairs; auc_all 0.517, auc_formula 0.533, auc_isomer 0.510; varies among truth and isomer decoys in 28 molecules, auc there 0.636. The hydroxycinnamoyl ions added on 2026-10-09 raised the molecules in which it varies from 15 to 28 (auc there 0.700 before). Entries on real carriers (other high-resolution instruments): caffeoyl acylium 66 of 75 caffeoyl esters against 29 of 1,059 controls; feruloyl acylium 44 of 52 against 31 of 1,049; coumaroyl acylium 83 of 93 against 42 of 1,061; gallate 71 of 82 against 4 of 471; malonyl loss 19 of 61 against 15 of 1,186; C5H8O2 loss 86 of 149 tigloyl-type esters against 30 of 1,185."),
    "pm_ev_sp_oxo_net": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00, non-zero in 4% of pairs; auc_all 0.505, auc_formula 0.511, auc_isomer 0.504; varies among truth and isomer decoys in 4 molecules, auc there 0.831. Sulfate and phosphate are almost absent from the sample (4 varying molecules, all sulfonyl), so the sample cannot test it. On real carriers from all training structures (other high-resolution instruments; training has no sulfate ester and 2 phosphate esters on timsTOF) the entries behind it work: SO3 loss for 81 of 195 sulfate esters against 4 of 1,185 controls; HSO4- for 84 of 146 against 17 of 474 (bisulfate background of non-timsTOF records; 0 of 496 timsTOF controls); PO3- for 69 of 246 phosphate esters against 5 of 431; m/z 184.0733 for 186 of 192 phosphocholines against 41 of 1,038. Weights measured there (validation_weights.csv). Kept as one pooled column for the natural-product test."),
    "pm_ev_carboxyl_net": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00, non-zero in 13% of pairs; auc_all 0.526, auc_formula 0.550, auc_isomer 0.515; varies among truth and isomer decoys in 54 molecules, auc there 0.602."),
    "pm_ev_carbonyl_net": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00, non-zero in 3% of pairs; auc_all 0.512, auc_formula 0.531, auc_isomer 0.505; varies among truth and isomer decoys in 13 molecules, auc there 0.636."),
    "pm_ev_aryl_methoxy_net": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00, non-zero in 9% of pairs; auc_all 0.524, auc_formula 0.536, auc_isomer 0.517; varies among truth and isomer decoys in 36 molecules, auc there 0.676."),
    "pm_ev_methanol_net": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00, non-zero in 3% of pairs; auc_all 0.511, auc_formula 0.514, auc_isomer 0.512; varies among truth and isomer decoys in 14 molecules, auc there 0.810."),
    "pm_ev_ethyl_net": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00, non-zero in 8% of pairs; auc_all 0.508, auc_formula 0.504, auc_isomer 0.509; varies among truth and isomer decoys in 12 molecules, auc there 0.762."),
    "pm_ev_acetyl_net": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00, non-zero in 9% of pairs; auc_all 0.512, auc_formula 0.526, auc_isomer 0.510; varies among truth and isomer decoys in 39 molecules, auc there 0.592."),
    "pm_ev_acetyl_miss": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00, non-zero in 5% of pairs; auc_all 0.490, auc_formula 0.487, auc_isomer 0.487; varies among truth and isomer decoys in 174 molecules, auc there 0.473."),
    "pm_ev_ammonia_net": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00, non-zero in 8% of pairs; auc_all 0.513, auc_formula 0.508, auc_isomer 0.512; varies among truth and isomer decoys in 21 molecules, auc there 0.714."),
    "pm_ev_alkylamine_net": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00, non-zero in 8% of pairs; auc_all 0.518, auc_formula 0.516, auc_isomer 0.517; varies among truth and isomer decoys in 26 molecules, auc there 0.747."),
    "pm_ev_indole_net": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 0.95, non-zero in 21% of pairs; auc_all 0.508, auc_formula 0.508, auc_isomer 0.508; varies among truth and isomer decoys in 26 molecules, auc there 0.603."),
    "pm_ev_amine_ion_net": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 0.95, non-zero in 14% of pairs; auc_all 0.527, auc_formula 0.521, auc_isomer 0.524; varies among truth and isomer decoys in 44 molecules, auc there 0.690."),
    "pm_ev_prenyl_net": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00, non-zero in 4% of pairs; auc_all 0.508, auc_formula 0.506, auc_isomer 0.507; varies among truth and isomer decoys in 11 molecules, auc there 0.737."),
    "pm_ev_water_net": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00, non-zero in 28% of pairs; auc_all 0.540, auc_formula 0.575, auc_isomer 0.524; varies among truth and isomer decoys in 76 molecules, auc there 0.615."),
    "pm_ev_aryl_oxy_net": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00, non-zero in 24% of pairs; auc_all 0.532, auc_formula 0.555, auc_isomer 0.519; varies among truth and isomer decoys in 84 molecules, auc there 0.584."),
    "pm_ev_agree_total": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00, non-zero in 28% of pairs; auc_all 0.685, auc_formula 0.757, auc_isomer 0.648; varies among truth and isomer decoys in 231 molecules, auc there 0.735. Audit 2026-10-10: absolute Spearman 0.974 between pm_ev_agree_total and pm_ev_agree_share on the pair grid (0.968 with the first-pass map); they coincide in rank where nothing conflicts. Both kept: the total keeps the amount of evidence and is defined everywhere, the share is bounded and undefined without evidence, and they differ in isomer AUC (0.648 against 0.676)."),
    "pm_ev_conflict_total": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00; auc_all 0.324, auc_formula 0.241, auc_isomer 0.365; varies among truth and isomer decoys in 238 molecules, auc there 0.292."),
    "pm_ev_conflict_max": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00; auc_all 0.353, auc_formula 0.292, auc_isomer 0.385; varies among truth and isomer decoys in 188 molecules, auc there 0.275."),
    "pm_ev_n_conflict": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00, non-zero in 50% of pairs; auc_all 0.360, auc_formula 0.288, auc_isomer 0.396; varies among truth and isomer decoys in 165 molecules, auc there 0.268."),
    "pm_ev_n_agree": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00, non-zero in 18% of pairs; auc_all 0.642, auc_formula 0.708, auc_isomer 0.610; varies among truth and isomer decoys in 158 molecules, auc there 0.755."),
    "pm_ev_agree_share": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 0.82, non-zero in 28% of pairs; auc_all 0.720, auc_formula 0.804, auc_isomer 0.676; varies among truth and isomer decoys in 231 molecules, auc there 0.734. Audit 2026-10-10: absolute Spearman 0.974 between pm_ev_agree_total and pm_ev_agree_share on the pair grid (0.968 with the first-pass map); they coincide in rank where nothing conflicts. Both kept: the total keeps the amount of evidence and is defined everywhere, the share is bounded and undefined without evidence, and they differ in isomer AUC (0.648 against 0.676)."),
    "pm_ev_miss_total": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00, non-zero in 32% of pairs; auc_all 0.480, auc_formula 0.504, auc_isomer 0.467; varies among truth and isomer decoys in 271 molecules, auc there 0.455."),
    "pm_ev_loss_formula_conflict": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00, non-zero in 12% of pairs; auc_formula 0.363 over 223 molecules (auc_all 0.454); identical for isomers."),
    "pm_ev_ion_formula_conflict": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00, non-zero in 15% of pairs; auc_formula 0.416 over 223 molecules (auc_all 0.470); identical for isomers."),
    "pm_ev_water_chain_deficit": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00, non-zero in 21% of pairs; auc_all 0.458, auc_formula 0.429, auc_isomer 0.471; varies among truth and isomer decoys in 86 molecules, auc there 0.376."),
    "pm_ev_sugar_mass_gap": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00, non-zero in 5% of pairs; auc_all 0.479, auc_formula 0.452, auc_isomer 0.495; varies among truth and isomer decoys in 26 molecules, auc there 0.425."),
    "pm_ev_floor_deficit": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 0.98, non-zero in 6% of pairs; auc_formula 0.447 over 217 molecules (auc_all 0.482); identical for isomers."),
    "pm_ev_terpenoid_fsp3": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 0.92, non-zero in 35% of pairs; auc_all 0.572, auc_formula 0.581, auc_isomer 0.553; varies among truth and isomer decoys in 132 molecules, auc there 0.634."),
    "pm_ad_cat_noh_base": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 0.16, non-zero in 1% of pairs; auc_all 0.493, auc_formula 0.481, auc_isomer 0.502; varies among truth and isomer decoys in 1 molecules, auc there 0.650. Thin on this pool: non-zero for 3% of pairs. Truth-level check: 1 of the 23 sample molecules with a cation adduct and no protonated ion has a basic amine, against 21% of all molecules."),
    "pm_ad_deprot_acid_gap": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 0.40; auc_all 0.389, auc_formula 0.318, auc_isomer 0.416; varies among truth and isomer decoys in 129 molecules, auc there 0.397. Cross-family audit 2026-10-09: absolute Spearman 1.000 with cs_ion_acid_class where defined, because it is that class conditioned on an observed [M-H]-. Kept: the acid class points the other way when no negative spectrum exists (pm_ad_neg_absent_acid), so the condition is the feature."),
    "pm_ad_anion_noh_acid": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 0.08, non-zero in 0% of pairs; auc_all 0.482, auc_formula 0.493, auc_isomer 0.467; varies among truth and isomer decoys in 10 molecules, auc there 0.372."),
    "pm_ad_anion_no_donor": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 0.08, non-zero in 2% of pairs; auc_all 0.441, auc_formula 0.443, auc_isomer 0.480; varies among truth and isomer decoys in 14 molecules, auc there 0.444."),
    "pm_ad_dehyd_site_deficit": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 0.03; auc_all 0.277, auc_formula 0.109, auc_isomer 0.382; varies among truth and isomer decoys in 12 molecules, auc there 0.343. Only 17 sample molecules have a water-loss adduct."),
    "pm_ad_ion_impossible": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00, non-zero in 1% of pairs; auc_formula 0.488 over 223 molecules (auc_all 0.498); identical for isomers. Hard fact, rare: non-zero for 0.5% of pairs (water-loss adducts against oxygen-poor formulas)."),
    "pm_ad_neg_seen_base_only": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 0.46, non-zero in 5% of pairs; auc_all 0.460, auc_formula 0.432, auc_isomer 0.480; varies among truth and isomer decoys in 57 molecules, auc there 0.437."),
    "pm_ad_neg_absent_acid": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 0.54, non-zero in 8% of pairs; auc_all 0.444, auc_formula 0.447, auc_isomer 0.449; varies among truth and isomer decoys in 92 molecules, auc there 0.398. Cross-family audit 2026-10-09: absolute Spearman 0.997 with cs_n_cooh where defined. Kept as the conditional counterpart of pm_ad_deprot_acid_gap: a strong acid counts against a candidate only when the molecule gave no negative-mode spectrum."),
    "pm_ad_pos_absent_base": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 0.05, non-zero in 1% of pairs; auc_all 0.442, auc_formula 0.368, auc_isomer 0.488; varies among truth and isomer decoys in 9 molecules, auc there 0.469. Truth-level check: 1 of 26 negative-only sample molecules has a basic amine, against 21% overall Cross-family audit 2026-10-09: absolute Spearman 0.999 with cs_ion_n_basic_n where defined (5% of pairs). Kept for the truth-level check above; the first candidate to cut if the ablation shows nothing."),
    "pm_pool_log_size": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00; auc_formula 0.500 over 223 molecules (auc_all 0.500); identical for isomers. Molecule-level context, constant within a molecule. Large shift between sources (KS 0.57): pool sizes here reflect how the sample decoys were drawn, not the hidden pools."),
    "pm_pool_n_formulas": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00; auc_formula 0.500 over 223 molecules (auc_all 0.500); identical for isomers. Molecule-level context, constant within a molecule."),
    "pm_pool_formula_share": ("verified_local", "Sample, real F1/F2/F3 inputs: coverage 1.00; auc_formula 0.670 over 223 molecules (auc_all 0.510); identical for isomers. Acts as a formula-popularity prior of the pool (prior=True): ablate with the priors. Its sample AUC partly reflects that decoys are training structures."),
})
