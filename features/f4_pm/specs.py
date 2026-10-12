"""Ledger rows for family F4 (`pm_`): label-free consistency between a molecule's
spectra and one candidate. Pure data; import-safe without RDKit.

Vocabulary used by the definitions (implemented in compute.py, defaults in
`compute.Params`):

  candidate composition  element counts of the candidate (from `pairs.formula` when that
                    column exists, else from the SMILES with RDKit, hydrogens included).
                    M = monoisotopic mass of that composition minus (net formal charge x
                    electron mass).
  usable spectrum   `adduct` parses with chem.parse_adduct and `precursor_mz` is finite.
  adduct group      the usable spectra of one molecule that share an adduct string. Its
                    precursor m/z is the median over those spectra (on the sample the
                    within-adduct spread is 0.2 ppm, so replicates and merged spectra of
                    one adduct are one mass measurement, not several).
  e_a, z_a          per adduct group: e_a = chem.ppm(precursor m/z, adduct.ion_mz(M)) - offset_a,
                    z_a = e_a / sigma_a. offset_a and sigma_a = max(1.4826 * mad_ppm, 0.3) come
                    from F1's calibration.json (keys offset_ppm, mad_ppm) when the adduct is
                    listed with n >= 20; otherwise from the n-weighted mean of the listed
                    adducts of the same polarity; otherwise offset = tol.precursor_offset_ppm
                    and sigma = 1.0 ppm.
  independent spectra  usable spectra minus redundant merged ones. A merged spectrum (two or
                    more values in collision_energy_ev) is redundant when every one of its
                    energies (rounded to 0.5 eV) is also present as a single-energy spectrum of
                    the same molecule and adduct: F1 showed it is the raw-count sum of those
                    singles (CLAIMS.md 2026-10-09), so pooling it would count the same peaks
                    twice. Every per-spectrum pooling below runs over independent spectra with
                    equal weight.
  w(m)              tol.fragment_window(m) = max(tol.fragment_abs, m * tol.fragment_ppm * 1e-6).
  fragment peaks    of one spectrum: clean_peaks(..., preset 'f01'), then drop m/z >
                    precursor_mz - 0.5 (precursor and its isotopes), then drop 13C satellites
                    (peak i is dropped when a more intense peak j has
                    |mz_i - mz_j - 1.003355| <= w(mz_i)). Intensities stay relative to the
                    spectrum's base peak.
  ion composition   adduct.ion_composition(candidate composition), e.g. C15H10O7 under
                    [M+H]+ is C15H11O7, under [M+Na]+ C15H10NaO7. A negative element count
                    (water loss from a formula without oxygen) makes the spectrum unusable
                    for explanation features.
  sub-formula       f with 0 <= f_el <= ion_el for every element, and ring-and-double-bond
                    sum RDBE(f) = C + Si - (H + F + Cl + Br + I + Na + K + Li)/2 + (N + P + B)/2 + 1
                    >= -0.5 for cations, >= 0 for anions. Its m/z is mass(f) - q * m_e, q = +-1.
  explained         a fragment peak with at least one sub-formula inside +-w(m/z).
  chosen explanation  among the sub-formulas inside the window: even-electron (half-integer
                    RDBE) before odd-electron, then smallest absolute mass error.
  d                 calibrated residual of a chosen explanation in mDa: (observed - theoretical)
                    * 1000 - offset, offset = electron_offset * 0.45 in positive mode and 0.0 in
                    negative mode (medians of true-formula assignments on the sample; constant in
                    Da, not in ppm, below m/z 300).
  electron_offset   Params.electron_offset, default 1.0. The sample's positive-mode m/z are high by
                    about one electron mass (0.5486 mDa). 1.0 keeps F1's calibrated precursor
                    offsets and the 0.45 mDa fragment offset. With k < 1, (1 - k) * ELECTRON / m/z
                    (in ppm) is subtracted from every positive-mode offset_a and the fragment
                    offset becomes k * 0.45. compute.detect_electron_offset(spectra) returns the
                    k to use for a given test file, label-free.
  sigma_f           standard deviation of d in mDa. With a non-null base_peak_intensity:
                    sqrt(sc^2 + (2.5 ppm x m/z)^2), sc by raw counts (relative intensity x base peak):
                    0.36 at >= 1e5, 0.53 at >= 1e4, 0.74 at >= 3e3, 0.92 at >= 1e3, 1.33 at >= 500,
                    1.9 below (1.4826 x the MADs F2 measured; the error depends on counts, not on
                    m/z, below m/z 300). With a null base peak: sqrt(0.6^2 + (3.5 ppm x m/z)^2).
  s(key)            qc[`qc_<key>`], F2's pooled strength in [0, 1]: sqrt of the largest
                    base-peak-relative intensity (0.10 = a 1% peak, 0.32 = 10%); 0 looked and
                    absent; NaN not observable.
  entry             one key of evmap.ENTRIES (= vocab.EVIDENCE_TO_SUBSTRUCTURE): a detector
                    key, its expected producers (cs_n_<id>), secondary producers, count
                    conditions and two weights. Counts are sums over the cs columns that exist;
                    an entry none of whose producer columns exists is skipped.

Isomers share a composition, so every `mass`, `iso` and `fx` feature and the two
formula-level `ev` features are identical for isomers: they rank formulas (auc_all)
and say nothing inside a formula (auc_isomer = 0.5 by construction). The `ev` and
`ad` features read F3's structure counts and are the ones that can separate isomers.
"""
from __future__ import annotations

from features.common.spec import FeatureSpec
from features.f4_pm.evmap import CHEMISTRIES, ENTRIES, RETIRED
from features.f4_pm.status import STATUS

F = "f4_pm"
SIRIUS = ("Boecker and Duehrkop 2016, J Cheminform 8:5 (CC BY 4.0; PMC4736045 read 2026-10-09 through its "
          "Methods: loss priors, mass-deviation model and fragment RDBE prior are as described), ideas only")
MIST = ("Goldman et al. 2023, github.com/samgoldman97/mist (MIT; README read 2026-10-09, which does not describe "
        "the sub-formula labelling, so the method is not verified at the source), idea only")
SGR = "Kind and Fiehn 2007, BMC Bioinformatics 8:105 (rule 3, isotopic pattern filter; read 2026-10-09), idea only"

_MASS_IN = ("precursor_mz", "adduct", "candidate composition", "f1_qa/calibration.json")
_ISO_IN = ("qc_iso_m1_ratio", "qc_iso_m2_ratio", "adduct", "candidate composition")
_FX_IN = ("ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct",
          "collision_energy_ev", "candidate composition")

def _s(name, group, definition, example, rationale, source, inputs, missing, norm,
       preset="", needs_rdkit=True, cost="low", prior=False):
    status, notes = STATUS.get(name, ("planned", ""))
    return FeatureSpec(name=name, family=F, group=group, definition=definition, example=example,
                       rationale=rationale, source=source, inputs=tuple(inputs), missing=missing,
                       norm=norm, preset=preset, needs_rdkit=needs_rdkit, cost=cost, prior=prior,
                       status=status, notes=notes)


SPECS: list[FeatureSpec] = []

# --------------------------------------------------------------------------- mass
_NAN_MASS = "NaN when no spectrum is usable or the candidate has no composition"
SPECS += [
    _s("pm_mass_ppm", "mass",
       "Inverse-variance weighted mean of e_a over the molecule's adduct groups, weights 1/sigma_a^2. "
       "Signed, ppm: positive means the measured ion is heavier than the candidate predicts.",
       "[M+H]+ at 303.05054 against C15H10O7 (ion 303.04993): raw +2.01 ppm, offset 2.11, e = -0.10; "
       "[M-H]- at 301.03560 (ion 301.03538): raw +0.73, offset 0.61, e = +0.12; sigmas 0.89 and 1.12 "
       "give (-0.10/0.79 + 0.12/1.26)/(1/0.79 + 1/1.26) = -0.02 ppm.",
       "A candidate must reproduce the precursor m/z under every adduct the molecule was seen with. "
       "Adduct groups are near-independent measurements (error correlation 0.2 between [M+H]+ and "
       "[M+Na]+, 0.0 between polarities on the sample), so they are pooled by precision.",
       "own; calibration from F1", _MASS_IN, _NAN_MASS, "ppm, about -10..10 inside a 10 ppm pool"),
    _s("pm_mass_abs_ppm", "mass", "|pm_mass_ppm|.",
       "The example above gives 0.02 ppm.",
       "Unsigned distance for a ranker that cannot fold the signed error at zero in one split.",
       "own", _MASS_IN, _NAN_MASS, "ppm >= 0"),
    _s("pm_mass_ppm_raw", "mass",
       "Median over usable spectra of chem.ppm(precursor_mz, adduct.ion_mz(M)) with no offset removed.",
       "Spectra at +2.01, +2.05 and +0.73 ppm give +2.01.",
       "Fallback that does not depend on the sample calibration holding in the hidden acquisition "
       "batch; it is the quantity public rankers use with a hand-set offset.",
       "own", ("precursor_mz", "adduct", "candidate composition"), _NAN_MASS, "ppm"),
    _s("pm_mass_abs_z", "mass",
       "|sum_a e_a / sigma_a^2| / sqrt(sum_a 1 / sigma_a^2): the pooled error in units of its own "
       "standard error.",
       "e = (-0.10, +0.12), sigma = (0.89, 1.12): |-0.126 + 0.096| / sqrt(1.262 + 0.797) = 0.02.",
       "Puts every candidate on the same scale whatever adducts the molecule has: two polarities "
       "halve the tolerance, a poorly calibrated adduct widens it. A 3 ppm formula decoy sits near "
       "z = 3.4 with one [M+H]+ group and near 4.3 with both polarities.",
       "own", _MASS_IN, _NAN_MASS, ">= 0, unitless"),
    _s("pm_mass_chi2", "mass",
       "Mean over adduct groups of z_a^2 (reduced chi-square of the candidate mass against all adducts).",
       "z = (-0.11, +0.11) gives 0.012; z = (0.5, 4.0) gives 8.1.",
       "Unlike the pooled error it cannot cancel: two adducts that miss in opposite directions "
       "score badly, which is what a wrong formula or a wrong adduct assignment looks like.",
       "own", _MASS_IN, _NAN_MASS, ">= 0, unitless"),
    _s("pm_mass_z_max", "mass", "Largest |z_a| over the adduct groups.",
       "z = (0.5, -4.0) gives 4.0.",
       "The worst-fitting adduct is the binding constraint: a true structure may not disagree with "
       "any reliable precursor.",
       "own", _MASS_IN, _NAN_MASS, ">= 0, unitless"),
    _s("pm_mass_frac_within", "mass",
       "Share of adduct groups with |z_a| <= mass_n_sigma (default 3) and |e_a| <= tol.precursor_ppm.",
       "z = (0.5, -4.0) gives 0.5.",
       "Bounded vote that is insensitive to how far a failing adduct is off.",
       "own", _MASS_IN, _NAN_MASS, "[0, 1]"),
    _s("pm_mass_n_within", "mass",
       "Number of adduct groups with |z_a| <= mass_n_sigma and |e_a| <= tol.precursor_ppm.",
       "z = (0.5, -4.0) gives 1; three agreeing adducts give 3.",
       "Amount of independent mass evidence in favour, not only its share: three agreeing adducts "
       "outweigh one.",
       "own", _MASS_IN, _NAN_MASS, "integer >= 0"),
    _s("pm_mass_abs_z_pos", "mass", "pm_mass_abs_z restricted to positive-mode adduct groups.",
       "[M+H]+ e = -0.10 with sigma 0.89 alone gives 0.11.",
       "The two polarities are calibrated separately (+2.1 against +0.6 ppm on the sample); a "
       "per-polarity error stays meaningful if one polarity's calibration drifts in the hidden batch.",
       "own", _MASS_IN, "NaN when the molecule has no usable positive-mode spectrum", ">= 0"),
    _s("pm_mass_abs_z_neg", "mass", "pm_mass_abs_z restricted to negative-mode adduct groups.",
       "[M-H]- e = +0.12 with sigma 1.12 alone gives 0.11.",
       "Same as pm_mass_abs_z_pos for the other polarity.",
       "own", _MASS_IN, "NaN when the molecule has no usable negative-mode spectrum", ">= 0"),
    _s("pm_mass_pol_agree", "mass",
       "1 if pm_mass_abs_z_pos <= mass_n_sigma and pm_mass_abs_z_neg <= mass_n_sigma, else 0.",
       "z_pos 0.11 and z_neg 0.11 give 1; z_pos 0.4 and z_neg 3.6 give 0.",
       "Agreement of two instrument polarities with independent errors is the strongest mass "
       "confirmation a molecule can get without MS1 isotopes.",
       "own", _MASS_IN, "NaN unless both polarities have a usable spectrum", "{0, 1}"),
    _s("pm_mass_abs_z_core", "mass",
       "pm_mass_abs_z restricted to [M+H]+ and [M-H]- groups.",
       "A molecule with [M+H]+ (z -0.11) and [M+K]+ (z 2.5) gives 0.11.",
       "The two best-calibrated adducts (n = 351 and 169 molecules in F1's table); rarer adducts "
       "have MADs from a handful of molecules.",
       "own", _MASS_IN, "NaN when the molecule has neither [M+H]+ nor [M-H]-", ">= 0"),
]

# --------------------------------------------------------------------------- isotope
_NAN_ISO = "NaN when the measured ratio is NaN or no spectrum has a valid ion composition"
_ISO_T1 = ("t1 = mean over usable spectra of chem.isotope_ratios(ion composition)[0], the theoretical "
           "(M+1)/M. ")
_ISO_H = ("H = mean, over the usable positive-mode spectra whose adduct has no potassium (the ones F2 "
          "reads M+2 from; all usable spectra when there is none), of sum(count x abundance) over the A+2 isotopes inside F2's "
          "M+2 window [M+1.990, M+2.000]: 34S 0.044741, 37Cl 0.319957, 81Br 0.972775, 30Si 0.033473 "
          "(chem.ISOTOPE_M2 without 18O) and 41K 0.0722. The 13C2 and 18O peaks lie above the "
          "organisers' +2.0 Da cut and are not in qc_iso_m2_ratio (F2, CLAIMS.md). ")
SPECS += [
    _s("pm_iso_m1_err", "isotope",
       _ISO_T1 + "Value = qc_iso_m1_ratio - t1.",
       "C15H11O7+ predicts 15*0.010816 + 11*0.000115 + 7*0.000381 = 0.1662; measured 0.150 gives -0.016.",
       "The M+1 ratio counts carbons (1.08% each): a formula decoy that trades CH4 for O changes it "
       "by 0.011 per carbon. On the sample the measured ratio is 0.86 x theory at the median with "
       "wide scatter, because the quadrupole isolation window clips the isotope peaks.",
       SGR, _ISO_IN, _NAN_ISO, "ratio difference, about -0.3..0.3"),
    _s("pm_iso_m1_abs_err", "isotope", "|pm_iso_m1_err|.",
       "0.016 in the example above.", "Unsigned M+1 mismatch.", SGR, _ISO_IN, _NAN_ISO, ">= 0"),
    _s("pm_iso_m1_abs_logratio", "isotope",
       _ISO_T1 + "Value = |ln(qc_iso_m1_ratio / t1)|.",
       "Measured 0.150 against 0.1662: |ln 0.9025| = 0.103.",
       "Isolation-window clipping scales the ratio multiplicatively, so a relative error is on the "
       "same scale for a C10 and a C50 molecule where an absolute error is not.",
       SGR, _ISO_IN, _NAN_ISO + ", or the measured ratio is 0", ">= 0"),
    _s("pm_iso_m2_err", "isotope",
       _ISO_H + "Value = qc_iso_m2_ratio - H.",
       "C16H14Cl2N4O3 as [M+H]+: H = 2 * 0.319957 = 0.640; measured 0.677 gives +0.037. A "
       "chlorine-free decoy of the same mass has H = 0 and gives +0.677.",
       "One chlorine adds 0.32 at M+1.997, one bromine 0.97, one sulfur 0.045; nothing made of C, H, "
       "N, O puts intensity there.",
       SGR, _ISO_IN, _NAN_ISO, "ratio difference"),
    _s("pm_iso_m2_abs_err", "isotope", "|pm_iso_m2_err|.",
       "0.037 for the dichloro example.", "Unsigned M+2 mismatch.", SGR, _ISO_IN, _NAN_ISO, ">= 0"),
    _s("pm_iso_m2m1_err", "isotope",
       "qc_iso_m2_ratio / qc_iso_m1_ratio - H / t1.",
       "Measured 0.677 / 0.211 = 3.21 against 0.640 / 0.191 = 3.35: -0.14. The chlorine-free decoy "
       "predicts 0 and gives +3.21.",
       "Dividing by the measured M+1 cancels a common attenuation of the isotope peaks by the "
       "isolation window to first order.",
       "own", _ISO_IN, _NAN_ISO + ", or the measured M+1 ratio is 0 or NaN", "ratio difference"),
    _s("pm_iso_heavy_match", "isotope",
       "1 - min(1, |qc_iso_m2_ratio - H| / max(iso_floor, H, qc_iso_m2_ratio)), iso_floor = 0.05.",
       "Dichloro example: 1 - 0.037 / 0.677 = 0.945. Chlorine-free decoy: 1 - min(1, 0.677 / 0.677) = 0. "
       "No halogen on either side (0.004 against 0): 1 - 0.004 / 0.05 = 0.92.",
       "Bounded chlorine / bromine / sulfur consistency score: 1 when the A+2 intensity matches, 0 "
       "when one side has a halogen and the other does not. The 0.05 floor is about one sulfur.",
       "own", _ISO_IN, _NAN_ISO, "[0, 1]"),
    _s("pm_iso_pattern_dist", "isotope",
       "sqrt(pm_iso_m1_err^2 + pm_iso_m2_err^2).",
       "Errors -0.016 and +0.037 give 0.040.",
       "One distance for the whole measured pattern, the form the Seven Golden Rules filter uses.",
       SGR, _ISO_IN, "NaN when either measured ratio is NaN", ">= 0"),
]

SPECS += [
    _s("pm_iso_c_est_err", "isotope",
       _ISO_T1 + "Value = qc_iso_c_est - t1 / 0.010816: F2's transmission-corrected carbon estimate (the "
       "precursor M+1 ratio divided by 0.010816 x T, T = the isolation transmission measured on fragment "
       "13C satellites) minus the candidate's M+1 ratio in carbon equivalents.",
       "qc_iso_c_est = 16.1; C15H11O7+ has t1 / 0.010816 = 0.1662 / 0.010816 = 15.4; value +0.7.",
       "The raw M+1 ratio is useless against formulas because the isolation window attenuates it by "
       "an unknown factor; F2 measures that factor inside the same spectrum, which turns the ratio "
       "back into a carbon count.",
       SGR, ("qc_iso_c_est", "adduct", "candidate composition"),
       "NaN when qc_iso_c_est is NaN or no spectrum has a valid ion composition", "carbon atoms, signed"),
    _s("pm_iso_c_est_abs_err", "isotope", "|pm_iso_c_est_err|.",
       "0.7 in the example above.", "Unsigned carbon-count mismatch.",
       SGR, ("qc_iso_c_est", "adduct", "candidate composition"),
       "NaN when qc_iso_c_est is NaN or no spectrum has a valid ion composition", "carbon atoms >= 0"),
    _s("pm_iso_frag_heavy_net", "isotope",
       "s = qc_iso_frag_m2, F2's intensity share of strong fragments that carry an A+2 partner "
       "(+1.9958..+1.9980, ratio >= 0.08). Value = +s if the candidate has Cl or Br, else -s.",
       "s = 0.6 against C14H18BrFN2O: +0.6; against a halogen-free decoy: -0.6.",
       "Fragment isotope doublets are not clipped by the precursor isolation window (the whole "
       "isotope envelope was isolated when both partners appear), so they show chlorine and bromine "
       "even when the precursor M+2 was cut off.",
       "own", ("qc_iso_frag_m2", "candidate composition"),
       "NaN when qc_iso_frag_m2 is NaN or no spectrum has a valid ion composition", "[-1, 1]"),
]

SPECS += [
    _s("pm_iso_heavy_missing", "isotope",
       _ISO_T1 + _ISO_H + "Value = max(0, H - qc_iso_m2_ratio) when H >= 0.25 and qc_iso_m1_ratio >= 0.9 x t1 "
       "(the isolation window passed M+1 in full, so it passed M+2 too); otherwise 0.",
       "Candidate C15H18ClNO3 (H = 0.32), measured M+1 0.170 against t1 0.169 and M+2 0.00: 0.32. The "
       "same measurement with M+1 at 0.10 (window clipped): 0.",
       "A missing M+2 is evidence against chlorine or bromine only when the window demonstrably "
       "transmitted the isotopes: F2 found M+2 present in 0 of 46 sample spectra whose M+1 was under "
       "0.9 of theory. This gate depends on the candidate through t1, so the signed error cannot "
       "express it.",
       "own; gate from F2 (CLAIMS.md 2026-10-09)", _ISO_IN, "NaN when either measured ratio is NaN", ">= 0"),
]

# --------------------------------------------------------------------------- formula-level explanation
_NAN_FX = ("NaN when no independent spectrum has both a valid ion composition and at least one "
           "fragment peak")
_Q = ("Quercetin C15H10O7 as [M+H]+ with fragment peaks 285.0394 (0.2), 257.0444 (0.3), 229.0495 (0.5), "
      "153.0182 (1.0), 137.0233 (0.4): ")
SPECS += [
    _s("pm_fx_int_share", "explain",
       "Per spectrum: sum of intensity of explained fragment peaks / sum of intensity of fragment "
       "peaks. Mean over independent spectra.",
       _Q + "all five are sub-formulas of C15H11O7 (C15H9O6, C14H9O5, C13H9O4, C7H5O4, C7H5O3): 1.0. "
       "Under C14H14O8 (same nominal mass, +21 mDa) 229.0495 and 153.0182 still fit (C13H9O4, C7H5O4) "
       "but the others depend on the window.",
       "Every real fragment ion is a sub-composition of the precursor ion. A wrong formula fails on "
       "the peaks that need an atom it lacks. On the sample the true formula explains 94% of "
       "intensity on average, wrong formulas in the 10 ppm window 85%.",
       MIST, _FX_IN, _NAN_FX, "[0, 1]", preset="f01"),
    _s("pm_fx_peak_share", "explain",
       "Per spectrum: number of explained fragment peaks / number of fragment peaks. Mean over "
       "independent spectra.",
       _Q + "5 of 5 = 1.0.",
       "Counts weak peaks as much as strong ones, so it is sensitive to many small unexplained "
       "peaks that the intensity share hides.",
       MIST, _FX_IN, _NAN_FX, "[0, 1]", preset="f01"),
    _s("pm_fx_int_share_min", "explain",
       "Minimum over independent spectra of the per-spectrum explained intensity share.",
       "Shares 1.0, 0.97 and 0.62 over three spectra give 0.62.",
       "A candidate has to explain every spectrum; one adduct or energy it cannot explain is hidden "
       "by the mean.",
       "own", _FX_IN, _NAN_FX, "[0, 1]", preset="f01"),
    _s("pm_fx_soft_share", "explain",
       "Per spectrum: sum over explained peaks of I * exp(-0.5 * (d / sigma_f)^2) / sum of I over "
       "fragment peaks. Mean over independent spectra.",
       "A positive-mode peak at m/z 153 with 20,000 counts and a raw residual of +0.55 mDa has "
       "d = +0.10, sigma_f = sqrt(0.53^2 + 0.38^2) = 0.65, weight 0.99; a residual of -1.6 mDa (well "
       "inside the 3 mDa window) has d = -2.05 and weight 0.007.",
       "The shared window (10 ppm, 3 mDa floor) is about six times wider than the instrument's "
       "fragment error below m/z 200 (MAD 0.35-0.6 mDa on the sample), so chance sub-formulas of a "
       "wrong formula fit inside it. Weighting by the calibrated error keeps the explanation only "
       "where the mass really matches: 10.6% of true-formula explained intensity lies beyond 1.5 mDa "
       "against 24.8% for wrong formulas.",
       SIRIUS + " (mass-deviation term)", _FX_IN, _NAN_FX, "[0, 1]", preset="f01"),
    _s("pm_fx_soft_share_min", "explain",
       "Minimum over independent spectra of the per-spectrum soft share.",
       "Soft shares 0.93, 0.90 and 0.41 give 0.41.",
       "Worst-spectrum version of pm_fx_soft_share.",
       "own", _FX_IN, _NAN_FX, "[0, 1]", preset="f01"),
    _s("pm_fx_soft_share_pos", "explain",
       "pm_fx_soft_share over positive-mode independent spectra only.",
       "Two [M+H]+ spectra at 0.93 and 0.90 and one [M-H]- at 0.41 give 0.915.",
       "Positive and negative ions are different compositions (ion = M+H against M-H) and different "
       "fragment chemistry, so each polarity is a separate test of the formula.",
       "own", _FX_IN, "NaN when no positive-mode spectrum qualifies", "[0, 1]", preset="f01"),
    _s("pm_fx_soft_share_neg", "explain",
       "pm_fx_soft_share over negative-mode independent spectra only.",
       "The example above gives 0.41.",
       "See pm_fx_soft_share_pos.",
       "own", _FX_IN, "NaN when no negative-mode spectrum qualifies", "[0, 1]", preset="f01"),
    _s("pm_fx_ee_share", "explain",
       "Per spectrum: intensity of fragment peaks whose chosen explanation is an even-electron ion "
       "(half-integer RDBE) / intensity of fragment peaks. Mean over independent spectra.",
       _Q + "C7H5O4+ has RDBE 7 - 2.5 + 1 = 5.5, even-electron; all five are, so 1.0.",
       "Collision-induced dissociation of [M+H]+ and [M-H]- mostly yields even-electron fragments "
       "(81-84% of true-formula intensity on the sample against 68% for wrong formulas): a chance "
       "match has no reason to respect electron parity.",
       SIRIUS, _FX_IN, _NAN_FX, "[0, 1]", preset="f01"),
    _s("pm_fx_oe_share", "explain",
       "Per spectrum: intensity of fragment peaks explained only by odd-electron sub-formulas (integer "
       "RDBE) / intensity of fragment peaks. Mean over independent spectra.",
       "A peak at 288.0264 from quercetin [M+H]+ fits only C14H8O7 (RDBE 11, radical cation, loss of "
       "CH3 is impossible here so it would be a chance match): it counts here.",
       "Radical fragments are real on this instrument (about 10% of true-formula intensity: aryl "
       "halides, sulfonyl groups, flavonoid anions) but they are also where chance matches of a "
       "wrong formula accumulate (13%).",
       SIRIUS, _FX_IN, _NAN_FX, "[0, 1]", preset="f01"),
    _s("pm_fx_sensible_loss_share", "explain",
       "Per spectrum: intensity of fragment peaks whose chosen explanation is even-electron and whose "
       "complementary loss (ion composition minus fragment) is a plausible closed-shell neutral: "
       "integer RDBE >= 0, not carbon-only, not nitrogen-only, not one of C2O, C4O, C3H2, C5H2, C7H2; "
       "divided by intensity of fragment peaks. Mean over independent spectra.",
       _Q + "153.0182 = C7H5O4 leaves C8H6O3 (RDBE 6): sensible. A fragment whose complement is C3 "
       "(carbon only) would not count.",
       "SIRIUS scores each loss in a fragmentation tree with these rules. Applied here to the total "
       "loss from the precursor, which is a weaker test because several sensible losses can add up "
       "to a composition with negative RDBE (2 H2O = H4O2).",
       SIRIUS, _FX_IN, _NAN_FX, "[0, 1]", preset="f01"),
    _s("pm_fx_max_unexpl", "explain",
       "Largest relative intensity of an unexplained fragment peak, maximum over independent spectra "
       "(0 when every fragment peak is explained).",
       "A base peak at m/z 121.0284 that no sub-formula of the candidate reaches gives 1.0.",
       "One strong peak the formula cannot produce is strong negative evidence; a mean over peaks "
       "dilutes it.",
       "own", _FX_IN, _NAN_FX, "[0, 1]", preset="f01"),
    _s("pm_fx_n_unexpl_strong", "explain",
       "Number of unexplained fragment peaks with relative intensity >= 0.05, mean over independent "
       "spectra.",
       "Spectra with 0, 2 and 1 such peaks give 1.0.",
       "Counts how many separate strong peaks contradict the formula, where pm_fx_max_unexpl only "
       "sees the largest.",
       "own", _FX_IN, _NAN_FX, ">= 0", preset="f01"),
    _s("pm_fx_top5_unexpl", "explain",
       "Share of the five most intense fragment peaks (all of them when fewer) that are unexplained, "
       "mean over independent spectra.",
       "Top five explained except the third: 0.2.",
       "The strongest fragments are the least likely to be noise or co-isolated contaminants, so an "
       "unexplained one is informative whatever the total peak count.",
       "own", _FX_IN, _NAN_FX, "[0, 1]", preset="f01"),
    _s("pm_fx_abs_ppm", "explain",
       "Intensity-weighted mean of |observed - theoretical| in ppm over all explained fragment peaks "
       "of all independent spectra.",
       "Peaks at 2 ppm (I 1.0) and 8 ppm (I 0.5) give (2 + 4) / 1.5 = 4.0.",
       "Assignments of the true formula cluster at the instrument's fragment error; chance "
       "assignments of a wrong formula spread over the whole window.",
       MIST, _FX_IN, _NAN_FX + ", or no peak is explained", "ppm >= 0", preset="f01"),
    _s("pm_fx_abs_mda", "explain",
       "Intensity-weighted mean of |d| (calibrated residual, mDa) over all explained fragment peaks of "
       "all independent spectra.",
       "d = +0.1 (I 1.0) and -1.3 (I 0.5) give (0.1 + 0.65) / 1.5 = 0.5 mDa.",
       "Same idea in the unit in which this instrument's fragment error is constant (about "
       "+0.5 mDa positive, 0 negative, MAD 0.35-0.6 mDa up to m/z 200).",
       "own", _FX_IN, _NAN_FX + ", or no peak is explained", "mDa >= 0", preset="f01"),
    _s("pm_fx_mda_mad", "explain",
       "Per spectrum with at least 3 explained peaks: median absolute deviation of the raw residual "
       "(observed - theoretical, mDa) around its own median. Median over independent spectra.",
       "Residuals +0.4, +0.5, +0.7, -1.9 mDa: median 0.45, deviations 0.05, 0.05, 0.25, 2.35, MAD 0.15.",
       "Self-calibrating: needs no offset from the sample, so it survives a different calibration "
       "in the hidden batch. A true formula gives a tight cluster wherever it is centred.",
       "own", _FX_IN, "NaN when no independent spectrum has 3 explained peaks", "mDa >= 0", preset="f01"),
    _s("pm_fx_chance_share", "explain",
       "Per spectrum: every fragment peak is moved to six decoy positions m/z + k * 2.5 * w(m/z), "
       "k in {-3, -2, -1, 1, 2, 3}; the value is sum of I over explained decoy positions / (6 * sum of I). "
       "Mean over independent spectra.",
       "If 9 of 60 decoy positions of equal intensity find a sub-formula, 0.15.",
       "Measures how much of the mass axis near the real peaks this candidate's sub-formulas cover "
       "by chance. A formula with many heteroatoms explains almost anything; its explained share "
       "means less.",
       "own (target-decoy mass shift)", _FX_IN, _NAN_FX, "[0, 1]", preset="f01"),
    _s("pm_fx_excess_share", "explain",
       "pm_fx_int_share - pm_fx_chance_share.",
       "0.97 - 0.15 = 0.82.",
       "Explained intensity beyond what the formula's sheer combinatorial size would explain.",
       "own", _FX_IN, _NAN_FX, "[-1, 1]", preset="f01"),
    _s("pm_fx_n_expl_per_peak", "explain",
       "Mean number of sub-formulas inside the window per explained fragment peak, over all "
       "independent spectra.",
       "Three explained peaks with 1, 1 and 4 sub-formulas give 2.0.",
       "Ambiguity of the explanation: 1.5 for true formulas against 2.5 for wrong ones on the sample.",
       "own", _FX_IN, _NAN_FX + ", or no peak is explained", ">= 1", preset="f01"),
    _s("pm_fx_int_share_hi", "explain",
       "pm_fx_int_share computed only on fragment peaks with m/z >= 0.5 * precursor_mz.",
       "Peaks above half the precursor: 285.04 (0.2, explained) and 229.05 (0.5, unexplained): 0.29.",
       "Heavy fragments keep most of the molecule, have few chance sub-formulas and are rarely "
       "contaminants; unexplained intensity there is concentrated at m/z 300-600 on the sample.",
       "own", _FX_IN, "NaN when no independent spectrum has a fragment peak in that range",
       "[0, 1]", preset="f01"),
    _s("pm_fx_rdbe_over_share", "explain",
       "Per spectrum: intensity of explained fragment peaks whose chosen explanation has RDBE more "
       "than 1 above the precursor ion's RDBE / intensity of explained fragment peaks. Mean over "
       "independent spectra.",
       "Ion C15H11O7+ has RDBE 10.5; a fragment explained as C13H5O3+ (RDBE 11.5, +1) is not "
       "counted, one explained as C14H3O2+ (RDBE 13.5, +3) is.",
       "A fragment can gain about one unit of unsaturation per small molecule lost; 99% of "
       "true-formula even-electron fragments stay within +1 of the precursor on the sample.",
       SIRIUS + " (fragment RDBE prior)", _FX_IN, _NAN_FX + ", or no peak is explained",
       "[0, 1]", preset="f01"),
    _s("pm_fx_need_hetero_share", "explain",
       "Per spectrum: intensity of explained fragment peaks for which every sub-formula in the window "
       "contains an element other than C, H, O, Na, K / intensity of fragment peaks. Mean over "
       "independent spectra.",
       "C19H21BrN2O3S: a peak that only C7H7NO2S or C6H5BrN fits counts; a peak that also fits "
       "C9H9O2 does not.",
       "Shows whether the spectrum needs the candidate's heteroatoms. A decoy that reaches the mass "
       "with a heteroatom the molecule does not have explains its peaks without ever using it.",
       "own", _FX_IN, _NAN_FX + ", or the candidate has only C, H, O", "[0, 1]", preset="f01"),
    _s("pm_fx_need_n_share", "explain",
       "As pm_fx_need_hetero_share for nitrogen: every sub-formula in the window contains N.",
       "A peak at 84.0808 fits only C5H10N+ within 3 mDa: counts.",
       "Nitrogen is the commonest heteroatom separating formula decoys (N2 against CO, NH2 against "
       "O at a few mDa); peaks that need N confirm it.",
       "own", _FX_IN, _NAN_FX + ", or the candidate has no N", "[0, 1]", preset="f01"),
    _s("pm_fx_need_sp_share", "explain",
       "As pm_fx_need_hetero_share for sulfur or phosphorus: every sub-formula in the window contains "
       "S or P.",
       "A peak at 155.0161 fits only C7H7O2S+: counts.",
       "S and P carry large negative mass defects, so decoys use them to match a mass; fragments "
       "that need them are direct support.",
       "own", _FX_IN, _NAN_FX + ", or the candidate has neither S nor P", "[0, 1]", preset="f01"),
    _s("pm_fx_need_halogen_share", "explain",
       "As pm_fx_need_hetero_share for halogens: every sub-formula in the window contains F, Cl, Br or I.",
       "A peak at 168.9647 fits only C7H6Br+: counts.",
       "Same argument for halogens, which also dominate the drug-like decoys in the pool.",
       "own", _FX_IN, _NAN_FX + ", or the candidate has no halogen", "[0, 1]", preset="f01"),
]

# --------------------------------------------------------------------------- evidence against groups
_EV_IN = ("qc_nl_*", "qc_ion_*", "cs_n_*", "evmap.ENTRIES")
_NAN_EV = "NaN when qc or cs is not supplied, or every column the feature needs is missing or NaN"
_EV_SRC = ("own; group membership and weights measured on real carriers from all training structures "
           "(features/f4_pm/validation_map_groups.csv, validation_weights.csv, 2026-10-09). Chemistry rules of "
           "the first pass came from the references listed in evmap.py, which were cited from memory: their "
           "existence was checked on 2026-10-09 but all are paywalled, so no rule is verified at the source")
_EV_STATE = ("Per entry (evmap.ENTRIES): AGREE when the candidate has the entry's producers (sum of "
             "cs_n counts >= min_count; every producer for mode 'all'), NEUTRAL when it has only the "
             "entry's secondary producers, CONFLICT when it has neither. An entry with NaN strength or "
             "without any producer column is skipped. ")


def _chem_rows():
    rows = []
    for c in CHEMISTRIES:
        keys = ", ".join(c.keys)
        k0 = c.keys[0]
        e0 = ENTRIES[k0]
        p0 = e0.producers[0]
        need = f">= {e0.min_count}"
        if c.net_col:
            rows.append(_s(
                f"pm_ev_{c.name}_net", "evidence",
                _EV_STATE + f"Entries: {keys}. agree = max of s over the agreeing entries, conflict = "
                f"max of s over the conflicting entries (0 when none). Value = agree - conflict.",
                f"qc_{k0} = 0.8 and cs_n_{p0} = 0 with no secondary producer: -0.8 (conflict, no "
                f"agreement). The same strength with cs_n_{p0} {need}: +0.8.",
                f"Signed consistency for {c.what}. Positive: the spectrum shows the signal and the "
                f"candidate carries the group that gives it. Negative: the signal is there and the "
                f"candidate has nothing that could give it. Isomers differ in these groups, so this can "
                f"separate them.",
                _EV_SRC, _EV_IN, _NAN_EV, "[-1, 1]"))
        if c.miss_col:
            rows.append(_s(
                f"pm_ev_{c.name}_miss", "evidence",
                f"Entries: {keys}. Over the entries whose producers are present and whose s is not NaN: "
                f"value = 1 - max s. 0 when no entry has its producers present.",
                f"cs_n_{p0} {need} and qc_{k0} = 0.1 (the only observable entry): 0.9. No producer in "
                f"the candidate: 0.",
                f"Reverse direction for {c.what}: the candidate carries the group, a spectrum could have "
                f"shown the signal (F2 reports 0, not NaN) and it is not there. Weaker than a conflict, "
                f"because a group does not always fragment.",
                _EV_SRC, _EV_IN,
                _NAN_EV + "; also NaN when a producer is present but F2 could not look", "[0, 1]"))
    for name in RETIRED:
        kind = "net" if name.endswith("_net") else "miss"
        rows.append(_s(
            name, "evidence",
            f"Planned per-chemistry {kind} column (same construction as the live pm_ev_*_{kind} "
            f"columns, on the entries of that one chemistry). Not computed.",
            "See the live column it was folded into.",
            "See notes: the chemistry fires on too few sample molecules, or showed no signal.",
            _EV_SRC, _EV_IN, "not computed", "n/a"))
    return rows


SPECS += _chem_rows()
# Worked examples below quote the live weights (measured since 2026-10-09; evmap.py docstring).
_WA = lambda key: ENTRIES[key].w_agree
_WC = lambda key: ENTRIES[key].w_conflict
_EX_AGREE = _WA("nl_hexose") * 0.8 + _WA("nl_co2") * 0.5
_EX_CONFLICT = _WC("nl_hexose") * 0.8 + _WC("nl_so3") * 0.6
_EV_CHEM = ("Per chemistry (all 20 of evmap.CHEMISTRIES, each entry belongs to exactly one): A = max over agreeing "
            "entries of w_agree * s, C = max over conflicting entries of w_conflict * s (0 when none). The weights "
            "are measured: ln of the detector's likelihood ratio on real carriers / ln 100, clipped to [0.05, 1] "
            "(evmap.py; features/f4_pm/validation_weights.csv). ")
SPECS += [
    _s("pm_ev_agree_total", "evidence",
       _EV_STATE + _EV_CHEM + "Value = sum of A over chemistries.",
       f"qc_nl_hexose 0.8 with a hexoside ({_WA('nl_hexose'):.2f} * 0.8 = {_WA('nl_hexose') * 0.8:.2f}) and "
       f"qc_nl_co2 0.5 with a carboxylic acid ({_WA('nl_co2'):.2f} * 0.5 = {_WA('nl_co2') * 0.5:.2f}): "
       f"{_EX_AGREE:.2f}.",
       "Total weighted chemical evidence the candidate's groups account for, over the whole map. "
       "Taking one maximum per chemistry keeps five correlated sugar detectors from counting five times.",
       _EV_SRC, _EV_IN, _NAN_EV, ">= 0"),
    _s("pm_ev_conflict_total", "evidence",
       _EV_CHEM + "Value = sum of C over chemistries.",
       f"qc_nl_hexose 0.8 with no sugar at all ({_WC('nl_hexose'):.2f} * 0.8 = {_WC('nl_hexose') * 0.8:.2f}) and "
       f"qc_nl_so3 0.6 with no sulfate or sulfonyl ({_WC('nl_so3'):.2f} * 0.6 = {_WC('nl_so3') * 0.6:.2f}): "
       f"{_EX_CONFLICT:.2f}.",
       "Total weighted evidence the candidate cannot account for.",
       _EV_SRC, _EV_IN, _NAN_EV, ">= 0"),
    _s("pm_ev_conflict_max", "evidence",
       _EV_CHEM + "Value = max of C over chemistries.",
       f"The example above gives {max(_WC('nl_hexose') * 0.8, _WC('nl_so3') * 0.6):.2f}.",
       "One reliable, strong contradiction should not be averaged away by many weak agreements.",
       _EV_SRC, _EV_IN, _NAN_EV, "[0, 1]"),
    _s("pm_ev_n_conflict", "evidence",
       "Number of chemistries whose unweighted conflict (max of s over conflicting entries) is >= "
       "ev_count_min (default 0.3, a peak of 9% of the base peak; F2 measured a median strength of "
       "0.21 for coincidental hits and 0.43 for true ones).",
       "Conflicts of 0.8 (hexose), 0.6 (sulfate) and 0.2 (water): 2.",
       "Count of distinct unexplained chemistries, independent of the weights.",
       _EV_SRC, _EV_IN, _NAN_EV, "integer >= 0"),
    _s("pm_ev_n_agree", "evidence",
       "Number of chemistries whose unweighted agreement (max of s over agreeing entries) is >= "
       "ev_count_min.",
       "Agreements of 0.8 (hexose) and 0.5 (carboxyl): 2.",
       "Count of distinct chemistries the candidate explains.",
       _EV_SRC, _EV_IN, _NAN_EV, "integer >= 0"),
    _s("pm_ev_agree_share", "evidence",
       "pm_ev_agree_total / (pm_ev_agree_total + pm_ev_conflict_total).",
       f"Agreements worth {_EX_AGREE:.2f} against a conflict worth {_WC('nl_so3') * 0.6:.2f}: "
       f"{_EX_AGREE / (_EX_AGREE + _WC('nl_so3') * 0.6):.2f}.",
       "Bounded share of the molecule's chemical evidence this candidate explains; comparable "
       "between molecules with little and with much evidence.",
       _EV_SRC, _EV_IN, _NAN_EV + ", or both totals are 0", "[0, 1]"),
    _s("pm_ev_miss_total", "evidence",
       "Sum over the chemistries with w_miss > 0 (hexose 0.7, sugar_other 0.7, acyl 0.5, sp_oxo 0.5, "
       "acetyl 0.4, carboxyl 0.3) of w_miss * miss, with miss = 1 - max s over the entries whose "
       "producers are present (NaN misses skipped).",
       "Hexoside present without any hexose signal (0.7 * 1.0) and carboxylic acid with a CO2 loss "
       "of strength 0.2 (0.4 * 0.8): 1.02.",
       "How many expected signals of the candidate's own groups are absent although observable.",
       _EV_SRC, _EV_IN, _NAN_EV, ">= 0"),
    _s("pm_ev_sugar_type_gap", "evidence",
       "(number of sugar types among hexose, deoxyhexose, pentose, hexuronic acid, HexNAc whose "
       "strongest detector in evmap.SUGAR_TYPES has s >= ev_count_min) - (number of those types "
       "present in the candidate).",
       "Hexose and deoxyhexose losses observed, candidate has a hexoside only: 2 - 1 = +1.",
       "A glycoside's sugar composition has to match the set of sugar signals; rutinosides against "
       "diglucosides of the same aglycone differ exactly here.",
       _EV_SRC, _EV_IN, _NAN_EV, "integer -5..5"),
    _s("pm_ev_loss_formula_conflict", "evidence",
       "Maximum of s(nl_<id>) over the loss ids in vocab.NEUTRAL_LOSSES whose formula is not contained "
       "in the ion composition of any usable spectrum of the molecule (0 when all are contained).",
       "qc_nl_so3 = 0.7 and the candidate is C20H22O9 seen as [M-H]-: O3S is not in C20H21O9, value 0.7.",
       "Formula-level, needs no structure descriptor: a loss cannot contain atoms the precursor ion "
       "does not have. Identical for isomers.",
       "own", ("qc_nl_*", "adduct", "candidate composition", "vocab.NEUTRAL_LOSSES"),
       "NaN when qc is not supplied or no spectrum has a valid ion composition", "[0, 1]"),
    _s("pm_ev_loss_formula_share", "evidence",
       "Sum of s over loss ids whose formula is contained in some usable ion composition / sum of s "
       "over all loss ids with a finite s.",
       "Strengths 0.8 (H2O), 0.5 (CO2), 0.7 (SO3) against C20H21O9-: (0.8 + 0.5) / 2.0 = 0.65.",
       "Share of the observed loss evidence the candidate's elements can supply at all.",
       "own", ("qc_nl_*", "adduct", "candidate composition", "vocab.NEUTRAL_LOSSES"),
       "NaN when qc is not supplied, no ion composition is valid, or every strength is 0 or NaN", "[0, 1]"),
    _s("pm_ev_ion_formula_conflict", "evidence",
       "Maximum of s(ion_<id>) over the ids in vocab.DIAGNOSTIC_IONS whose formula is not contained in "
       "the ion composition of any usable spectrum of the same polarity (0 when all are contained).",
       "qc_ion_indole_c9h8n = 0.6 (C9H8N+) against a candidate ion C12H17O4+: no nitrogen, value 0.6.",
       "Same containment argument for diagnostic ions.",
       "own", ("qc_ion_*", "adduct", "candidate composition", "vocab.DIAGNOSTIC_IONS"),
       "NaN when qc is not supplied, no ion composition is valid, or every ion strength is NaN", "[0, 1]"),
]

_X_IN = ("qc_chain_*", "qc_ev_*", "cs_n_*", "cs_sk_*")
_NAN_X = "NaN when qc or cs is not supplied or the columns it reads are missing or NaN"
SPECS += [
    _s("pm_ev_water_chain_deficit", "evidence",
       "max(0, qc_chain_h2o_n - (cs_n_oh_aliphatic + cs_n_cooh)): consecutive water losses F2 counted "
       "from an anchor (0..6) beyond the number of hydroxyl and carboxyl groups of the candidate.",
       "Three successive water losses, candidate with one hydroxyl and no acid: 2.",
       "Each successive water loss needs its own oxygen that can leave as water; a polyol shows a "
       "ladder, a mono-alcohol cannot.",
       _EV_SRC, _X_IN, _NAN_X, "count 0..6"),
    _s("pm_ev_sugar_chain_gap", "evidence",
       "qc_chain_sugar_n - cs_n_sugar_any: sugar residues in the longest chain of successive residue "
       "losses F2 found (0..4) minus the number of sugar rings in the candidate.",
       "Two residues lost in sequence (hexose then deoxyhexose), candidate with one sugar ring: +1; "
       "candidate with three: -1.",
       "A glycoside cannot lose more sugar residues than it has (positive values are contradictions); "
       "negative values mean sugars the spectrum did not show leaving, which is weaker.",
       _EV_SRC, _X_IN, _NAN_X, "integer -10..4"),
    _s("pm_ev_sugar_mass_gap", "evidence",
       "(qc_chain_sugar_mass - G) / 162.0528, with qc_chain_sugar_mass the mass in Da of the sugar "
       "residues F2 saw leaving in sequence from an anchor, and G the glycan mass of the candidate: "
       "162.0528 per cs_n_hexoside_o and cs_n_hexoside_c, 146.0579 per cs_n_deoxyhexoside, 132.0423 "
       "per cs_n_pentoside and cs_n_pentoside_n, 176.0321 per cs_n_glucuronide, 203.0794 per "
       "cs_n_hexnac, plus 132.0423 for every sugar ring in cs_n_sugar_any beyond those.",
       "Hexose then deoxyhexose lost (308.11 Da); candidate with one hexoside: (308.11 - 162.05) / "
       "162.05 = +0.90; candidate rutinoside: 0; candidate with three hexosides: -1.10.",
       "A glycoside cannot lose more sugar mass than it carries (positive values are contradictions); "
       "negative values are sugars the spectrum did not show leaving, which is weaker.",
       _EV_SRC, ("qc_chain_sugar_mass", "cs_n_*"), _NAN_X, "hexose units, about -6..4"),
    _s("pm_ev_floor_deficit", "evidence",
       "max(0, qc_sf_min_n - cs_f_n_n) + max(0, qc_sf_min_o - cs_f_n_o): atoms by which the candidate "
       "falls short of F2's lower bounds on the nitrogen and oxygen count (the largest, over strong "
       "fragments, of the smallest N or O count among that fragment's CHNOPS explanations).",
       "Bounds N >= 2 and O >= 3 against C18H21NO4: (2 - 1) + 0 = 1.",
       "A strong fragment that cannot be written without two nitrogens rules out every candidate "
       "with one, whatever its structure. F2 measured the bounds wrong for 10 (N) and 4 (O) of 390 "
       "sample molecules.",
       "own; bounds from F2", ("qc_sf_min_n", "qc_sf_min_o", "cs_f_n_n", "cs_f_n_o"), _NAN_X, "atoms >= 0"),
    _s("pm_ev_co_chain_deficit", "evidence",
       "max(0, qc_chain_co_n - (cs_n_ketone + cs_n_aldehyde + cs_n_lactone + cs_n_oh_phenol + cs_n_cooh + "
       "cs_n_ester + cs_n_amide)): successive CO losses (0..4) beyond the number of oxygens that can "
       "leave as CO.",
       "Three successive CO losses, candidate with one ketone and one phenol: 1.",
       "Successive CO losses are typical of phenols, quinones and pyrones; each needs a carbonyl or "
       "phenolic oxygen.",
       _EV_SRC, _X_IN, _NAN_X, "count 0..4"),
    _s("pm_ev_aromatic_net", "evidence",
       "s = qc_ev_aromatic (intensity share of the ions C5H5+, C6H5+, C7H7+, C8H7+, C9H7+, C10H8+ among "
       "fragments below 140 Da, positive mode). Value = +s if cs_sk_n_arom_rings > 0, else -s.",
       "s = 0.4 against a candidate with a benzene ring: +0.4; against an alicyclic isomer: -0.4.",
       "The low-mass aromatic series needs an aromatic ring to come from; isomers that differ in "
       "aromatic against alicyclic skeleton separate here.",
       _EV_SRC, _X_IN, _NAN_X, "[-1, 1]"),
    _s("pm_ev_terpenoid_fsp3", "evidence",
       "qc_ev_terpenoid (intensity share of the hydrocarbon ions C4H7+ ... C10H15+ among fragments below "
       "140 Da, positive mode) x (2 x cs_sk_fsp3 - 1).",
       "Share 0.5 against a candidate with 80% sp3 carbons: 0.5 x 0.6 = +0.30; against a flat aromatic "
       "candidate with 10% sp3 carbons: 0.5 x -0.8 = -0.40.",
       "The CnH2n-1 / CnH2n-3 ion series comes from saturated carbon skeletons (terpenoids, steroids, "
       "alkyl chains); the product is positive when the candidate has that kind of skeleton.",
       _EV_SRC, _X_IN, _NAN_X, "[-1, 1]"),
    _s("pm_ev_peptide_net", "evidence",
       "s = qc_ev_peptide (min(1, n / 3), n = distinct amino-acid residue masses found between strong "
       "peaks). Value = +s if cs_n_amide >= 2, else -s.",
       "Two residue masses (s = 0.67) against a candidate with three amide bonds: +0.67; against a "
       "candidate with none: -0.67.",
       "A residue ladder needs at least two amide bonds along a chain.",
       _EV_SRC, _X_IN, _NAN_X, "[-1, 1]"),
]

# --------------------------------------------------------------------------- adducts against sites
_AD_IN = ("qa_cmp_has_*", "qa_cmp_pos_no_protonated", "qa_cmp_neg_no_deprotonated", "qa_cmp_n_pos",
          "qa_cmp_n_neg", "cs_ion_n_basic_n", "cs_ion_acid_class", "cs_ion_n_hbd", "cs_ion_n_chelate")
_AD_SITES = ("Candidate sites from F3: base = cs_ion_n_basic_n > 0 (strongly basic nitrogen); acid class "
             "= cs_ion_acid_class (0 none, 1 aliphatic OH or N-H, 2 phenol / enol / thiol / azole N-H, "
             "3 carboxylic acid, 4 sulfur or phosphorus oxo-acid). Adduct observations from F1's qa_ "
             "columns. ")
_NAN_AD = "NaN when qa or cs is not supplied or a needed column is missing or NaN"
_AD_SRC = ("own, checked on sample truths (see notes). Background reading cited from memory in the first pass; "
           "bibliographic data corrected 2026-10-09 from the Europe PMC records, abstracts only (all paywalled), "
           "so no rule here is taken from their text: Cech and Enke, Mass Spectrom Rev 2001, 20(6):362-387; "
           "Sugimura et al., Eur J Mass Spectrom 2015, 21(5):725-731 (nitrogen-oxygen rule, methanol solutions; "
           "first cited as 21:91); Costalunga et al., Anal Chim Acta 2022, 1204:339402 (sodium adduct prediction; "
           "first cited as 2024, Anal Bioanal Chem); Cai and Cole, Anal Chem 2002, 74(5):985-991 (anion adducts)")
SPECS += [
    _s("pm_ad_cat_noh_base", "adduct",
       _AD_SITES + "For molecules with a cation adduct (qa_cmp_has_mna, _mk or _mnh4 = 1): 1 if there is "
       "no protonated ion (qa_cmp_pos_no_protonated = 1 and no positive water-loss adduct label) and "
       "base; else 0.",
       "Adducts {[M+Na]+, [M+NH4]+}, candidate with a tertiary alkyl amine: 1. Same adducts, candidate "
       "glycoside without nitrogen: 0.",
       "An aliphatic amine protonates in electrospray before anything else; a molecule seen only as "
       "sodium or ammonium adduct is very unlikely to carry one. On the sample 1 of 23 such "
       "molecules has an amine against 21% overall.",
       _AD_SRC, _AD_IN, _NAN_AD + ", or the molecule has no cation adduct", "{0, 1}"),
    _s("pm_ad_cat_ratio_base", "adduct",
       "r = max(qa_sig_logratio_na_h, qa_sig_logratio_nh4_h) (NaN ignored), clipped to [-3, 3]. "
       "Value = (r + 3) / 6 if base, else 0.",
       "[M+Na]+ ten times weaker than [M+H]+ (r = -1) and an amine present: 0.33; no amine: 0.",
       "Graded form of pm_ad_cat_noh_base when both ions were recorded: the stronger the sodium or "
       "ammonium adduct relative to the protonated ion, the less plausible a basic amine.",
       _AD_SRC, ("qa_sig_logratio_na_h", "qa_sig_logratio_nh4_h", "cs_ion_n_basic_n"),
       _NAN_AD + ", or neither ratio is defined", "[0, 1]"),
    _s("pm_ad_cat_no_chelate", "adduct",
       "For molecules with [M+Na]+ or [M+K]+ (qa_cmp_has_mna or _mk = 1): 1 if cs_ion_n_chelate = 0 "
       "(no O-C-C-O oxygen pair), else 0.",
       "[M+Na]+ observed; candidate is a mono-ketone without a second oxygen two carbons away: 1; a "
       "glycoside (many vicinal oxygens): 0.",
       "An alkali cation is held by two or more oxygens at once (vicinal diols, polyethers, "
       "alpha-alkoxy carbonyls); a molecule with no such pair rarely gives a stable sodium adduct.",
       _AD_SRC, ("qa_cmp_has_mna", "qa_cmp_has_mk", "cs_ion_n_chelate"),
       _NAN_AD + ", or the molecule has no sodium or potassium adduct", "{0, 1}"),
    _s("pm_ad_deprot_acid_gap", "adduct",
       _AD_SITES + "For molecules with qa_cmp_has_mh_neg = 1: value = 1 - min(acid class, 3) / 3.",
       "[M-H]- observed; candidate with a carboxylic acid: 0; a phenol: 0.33; only an aliphatic "
       "hydroxyl: 0.67; no O-H, N-H or S-H at all: 1.",
       "Deprotonation needs an acidic hydrogen. On the sample [M-H]- is seen for 75% of molecules "
       "with a strong acid or phenol, 36% with only weaker X-H donors and 15% with none.",
       _AD_SRC, _AD_IN, _NAN_AD + ", or the molecule has no [M-H]- spectrum", "{0, 0.33, 0.67, 1}"),
    _s("pm_ad_anion_noh_acid", "adduct",
       "For molecules with an anion adduct (qa_cmp_has_mfa or _mcl = 1): 1 if "
       "qa_cmp_neg_no_deprotonated = 1 and acid class >= 3; else 0.",
       "Only [M+CH2O2-H]- in negative mode; candidate with a carboxylic acid: 1.",
       "Formate and chloride adducts are what neutral molecules without an acidic site give; a "
       "carboxylic, sulfuric or phosphoric acid simply deprotonates. On the sample 1 of 32 such "
       "molecules has a strong acid against 14% overall.",
       _AD_SRC, _AD_IN, _NAN_AD + ", or the molecule has no anion adduct", "{0, 1}"),
    _s("pm_ad_anion_ratio_acid", "adduct",
       "r = qa_sig_logratio_fa_mh clipped to [-3, 3]. Value = (r + 3) / 6 if acid class >= 3, else 0.",
       "Formate adduct as intense as [M-H]- (r = 0), carboxylic acid present: 0.5.",
       "Graded form of pm_ad_anion_noh_acid when both ions were recorded.",
       _AD_SRC, ("qa_sig_logratio_fa_mh", "cs_ion_acid_class"), _NAN_AD + ", or the ratio is NaN", "[0, 1]"),
    _s("pm_ad_anion_no_donor", "adduct",
       "For molecules with an anion adduct (qa_cmp_has_mfa or _mcl = 1): 1 if cs_ion_n_hbd = 0, else 0.",
       "[M+Cl]- observed; candidate without any O-H, N-H or S-H: 1.",
       "Formate and chloride attach through hydrogen bonds to O-H or N-H; without a donor there is "
       "nothing to hold the anion.",
       _AD_SRC, ("qa_cmp_has_mfa", "qa_cmp_has_mcl", "cs_ion_n_hbd"),
       _NAN_AD + ", or the molecule has no anion adduct", "{0, 1}"),
    _s("pm_ad_dehyd_site_deficit", "adduct",
       "k = largest number of waters removed in any adduct label of the molecule ([M-H2O+H]+ and "
       "[M-H2O-H]- 1, [M-2H2O+H]+ 2), read from the parsed adduct. sites = cs_n_oh_aliphatic + cs_n_cooh. "
       "Value = max(0, k - sites) / k.",
       "[M-2H2O+H]+ observed, candidate with one hydroxyl: (2 - 1) / 2 = 0.5.",
       "In-source water loss needs an oxygen that can leave as water, normally a hydroxyl or a "
       "carboxylic acid. Soft: carbonyl oxygens occasionally leave too (some sample truths have none "
       "of the counted sites).",
       _AD_SRC, ("adduct", "cs_n_oh_aliphatic", "cs_n_cooh"),
       "NaN when cs is not supplied or lacks both columns, or the molecule has no water-loss adduct", "[0, 1]"),
    _s("pm_ad_ion_impossible", "adduct",
       "Share of usable spectra whose ion composition has a negative element count for this candidate.",
       "[M-H2O+H]+ against a candidate without oxygen: that spectrum counts; 1 of 2 spectra gives 0.5.",
       "A hard fact: the labelled adduct cannot be formed from this composition.",
       "own", ("adduct", "candidate composition"), "NaN when no spectrum is usable", "[0, 1]"),
    _s("pm_ad_neg_seen_base_only", "adduct",
       "For molecules with a negative-mode spectrum (qa_cmp_n_neg > 0): 1 if base and acid class < 2; "
       "else 0.",
       "[M+H]+ and [M-H]- observed; candidate is an alkaloid with a tertiary amine and no acidic "
       "group: 1.",
       "Amines without an acidic group give little or no negative-ion signal: 9 of 71 such sample "
       "molecules have a negative spectrum against about half of the others.",
       _AD_SRC, ("qa_cmp_n_neg", "cs_ion_n_basic_n", "cs_ion_acid_class"),
       _NAN_AD + ", or the molecule has no negative spectrum", "{0, 1}"),
    _s("pm_ad_neg_absent_acid", "adduct",
       "For molecules without a negative-mode spectrum (qa_cmp_n_neg = 0): 1 if acid class >= 3, else 0.",
       "Only [M+H]+ spectra; candidate with a carboxylic acid: 1.",
       "Strong acids deprotonate readily, so a molecule that never appears in negative mode is "
       "less likely to carry one: 6.5% of positive-only sample molecules against 21% of the rest.",
       _AD_SRC, ("qa_cmp_n_neg", "cs_ion_acid_class"), _NAN_AD + ", or the molecule has a negative spectrum",
       "{0, 1}"),
    _s("pm_ad_pos_absent_base", "adduct",
       "For molecules without a positive-mode spectrum (qa_cmp_n_pos = 0): 1 if base, else 0.",
       "Only [M-H]- spectra; candidate with a secondary alkyl amine: 1.",
       "An aliphatic amine all but guarantees a positive-mode ion: 1 of 26 negative-only sample "
       "molecules has one against 21% overall.",
       _AD_SRC, ("qa_cmp_n_pos", "cs_ion_n_basic_n"), _NAN_AD + ", or the molecule has a positive spectrum",
       "{0, 1}"),
    _s("pm_ad_polarity_ratio_site", "adduct",
       "r = qa_sig_logratio_neg_pos clipped to [-3, 3] / 3. c = +1 if acid class >= 2 and not base; "
       "-1 if base and acid class < 2; 0 otherwise. Value = r * c.",
       "Negative signal ten times the positive (r = 0.33) and a candidate acid without amine: +0.33; "
       "the same molecule against an amine without acid: -0.33.",
       "Which polarity ionises better follows the acid-base character of the molecule; positive "
       "values mean the candidate's sites agree with the observed preference.",
       _AD_SRC, ("qa_sig_logratio_neg_pos", "cs_ion_n_basic_n", "cs_ion_acid_class"),
       _NAN_AD + ", or the ratio is NaN", "[-1, 1]"),
]

# --------------------------------------------------------------------------- candidate pool
_POOL_IN = ("pairs.molecule_id", "candidate composition")
SPECS += [
    _s("pm_pool_log_size", "pool",
       "log10 of the number of rows of `pairs` for the molecule.",
       "41 candidates: 1.61.",
       "Context for every other pair feature: the chance that a decoy beats the truth grows with "
       "the list, and a ranker should trust a small margin less in a long list.",
       "own", ("pairs.molecule_id",), "never missing", ">= 0", needs_rdkit=False),
    _s("pm_pool_n_formulas", "pool",
       "Number of distinct candidate compositions among the molecule's candidates (candidates "
       "without a composition are ignored).",
       "41 candidates over 4 formulas: 4.",
       "Says whether the molecule's problem is choosing a formula or choosing among isomers, which "
       "decides how much weight the formula-level features deserve.",
       "own", _POOL_IN, "0 when no candidate has a composition", "integer >= 0"),
    _s("pm_pool_formula_share", "pool",
       "Share of the molecule's candidates that have this candidate's composition (itself included).",
       "30 of 41 candidates are C15H10O7: 0.73 for each of them.",
       "Structure databases hold many isomers of formulas that occur in nature and few of "
       "arbitrary ones, so the dominant formula of a mass window is more often the right one; it is "
       "also the denominator of every within-formula comparison.",
       "own", _POOL_IN, "NaN when the candidate has no composition", "(0, 1]", prior=True),
    _s("pm_pool_formula_count", "pool",
       "log10 of the number of the molecule's candidates that have this candidate's composition.",
       "30 isomers: 1.48.",
       "Absolute isomer competition this candidate faces, where the share is relative.",
       "own", _POOL_IN, "NaN when the candidate has no composition", ">= 0", prior=True),
]

FEATURE_ORDER = [s.name for s in SPECS]
