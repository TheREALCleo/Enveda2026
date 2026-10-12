"""Ledger rows for family F1 (`qa_`). Pure data; import-safe without RDKit.

Shared vocabulary used by the definitions below (implemented in compute.py):

  n_ce              number of finite values in `collision_energy_ev`.
  single / merged   a spectrum with n_ce == 1 / n_ce >= 2. n_ce == 0 is "unknown energy".
  redundant merged  a merged spectrum whose every energy is also present as a single-energy
                    spectrum of the same molecule and adduct. On the sample such a spectrum
                    is the raw-count sum of those singles (cosine 1.000 median), so it adds
                    no independent evidence.
  independent       all spectra of the molecule except redundant merged ones.
  w(m)              `tol.fragment_window(m)` = max(tol.fragment_abs, m * tol.fragment_ppm * 1e-6).
  pw                precursor window = 2 * w(precursor_mz): the precursor_mz column and the MS2
                    peak are two measurements, and 98.5% of sample precursor peaks fall inside
                    it (96.5% inside 1 * w).
  body              peaks read with preset raw, restricted to m/z <= precursor_mz + pw (drops the
                    isotope region above the precursor, which belongs to F2) and renormalised to
                    the tallest remaining peak ("base peak" below). The f01 / f05 floors are then
                    applied to the body, so a composite is floored after it is summed.
  precursor peak    body peaks with |m/z - precursor_mz| <= pw.
  fragments         body peaks with m/z < precursor_mz - pw.
  SY                survival yield = sum(I precursor peak) / sum(I body); 0 when no precursor
                    peak is recorded (Memboeuf et al. 2010).
  per-energy TIC    base_peak_intensity * sum(normalised intensities, preset raw) / max(n_ce, 1).
                    Dividing by n_ce undoes the summation that builds merged spectra.
  primary ion       per polarity, the first adduct present in
                    positive: [M+H]+, [M+NH4]+, [M-H2O+H]+, [M-2H2O+H]+, [M+Na]+, [M+K]+, other;
                    negative: [M-H]-, [M-H2O-H]-, [M+CH2O2-H]-, [M+Cl]-, other.
  composite         one energy-integrated spectrum of an adduct: the merged spectrum with the
                    most energies if the adduct has one (ties: larger base peak); otherwise the
                    raw-count sum of its spectra (peaks chained within w are summed, m/z
                    intensity-weighted; equal weights if any base peak is null); a lone
                    spectrum is its own composite. Renormalised to base peak 1, then floored.
  reference series  the adduct with the most distinct single energies (ties: order [M+H]+,
                    [M-H]-, [M+NH4]+, [M+CH2O2-H]-, [M+Na]+, [M-H2O+H]+, [M-2H2O+H]+,
                    [M-H2O-H]-, [M+K]+, [M+Cl]-, other). Its single-energy spectra, one
                    per energy (of replicates the one with the larger base_peak_intensity),
                    sorted by energy, form the breakdown series.
"""
from __future__ import annotations

from dataclasses import replace

from features.common.spec import FeatureSpec

FAMILY = "f1_qa"
_T = ("molecule_id",)
_ADD = _T + ("adduct", "ionization_mode")
_CE = _ADD + ("collision_energy_ev",)
_PREC = _T + ("adduct", "precursor_mz")
_PEAKS = _CE + ("precursor_mz", "ms2_mzs", "ms2_normalized_intensities")
_SIG = _PEAKS + ("base_peak_intensity",)

SRC_OWN = "own"
SRC_LI = ("Li et al., Nat Methods 2021, 18:1524 (spectral entropy S = -sum p ln p, its Eq. 1; full text "
          "PMC11492813 read 2026-10-09); formula reimplemented")
SRC_SY = ("Memboeuf et al., Anal Chem 2010, 82(6):2294-2302 (abstract only, 2026-10-09): characteristic "
          "collision energy = energy of 50% fragmentation, linear in precursor mass for PEG, PTHF and peptides "
          "up to 4.5 kDa, not shown for small molecules. Survival-yield CE50 for small molecules: Kertesz et al., "
          "J Am Soc Mass Spectrom 2009, 20(9):1759-1767 (abstract only: CE50 separates isomers and is "
          "orthogonal to mass). Formula reimplemented")
SRC_KMD = ("Kendrick, Anal Chem 1963, 35(13):2146-2154; Sleno, J Mass Spectrom 2012, 47(2):226-236 (mass "
           "defect). Both exist as cited (Crossref / Europe PMC records, 2026-10-10); neither text was read: "
           "the formulas are the standard definitions")
SRC_E180 = ("github.com/enveda/enveda-180 (MIT), data_processing/extraction/extract.py read 2026-10-09: a "
            "merged spectrum is sum_intensity_per_msms_mz over the collision energies of one adduct, then "
            "centroided; precursor_mz is the mean of the measured values")

SPECS: list[FeatureSpec] = []


def _add(name, group, definition, example, rationale, inputs, missing, norm, *,
         source=SRC_OWN, preset="", status="verified_local", notes="", cost="low"):
    SPECS.append(FeatureSpec(
        name=name, family=FAMILY, group=group, definition=definition, example=example,
        rationale=rationale, source=source, inputs=inputs, missing=missing, norm=norm,
        preset=preset, status=status, notes=notes, cost=cost))


# --------------------------------------------------------------------------- cmp
_add("qa_cmp_n_spectra", "composition",
     "Number of spectra (rows) of the molecule.",
     "A molecule with [M+H]+ at 20, 40, 60 eV plus the merged 20/40/60 spectrum and one [M-H]- at 40 eV: 5.",
     "Amount of evidence. Lets the ranker trust spectrum-derived scores more when many spectra agree; "
     "the hidden test has 1 to 16 per molecule.",
     _T, "never missing", "integer >= 1")
_add("qa_cmp_n_independent", "composition",
     "Number of independent spectra: spectra minus redundant merged ones (a merged spectrum whose "
     "every energy also exists as a single-energy spectrum of the same adduct).",
     "Same molecule: the merged 20/40/60 spectrum is the sum of the three singles, so 4.",
     "Counts acquisitions rather than rows. A redundant merged spectrum is the raw-count sum of its "
     "singles (cosine 1.000 median on the sample), so pooling it double-counts.",
     _CE, "never missing", "integer >= 1", source=SRC_E180)
_add("qa_cmp_n_adducts", "composition",
     "Number of distinct adduct strings among the molecule's spectra.",
     "[M+H]+ x4 and [M-H]- x1: 2.",
     "Each additional adduct is an independent confirmation of the neutral mass and a different "
     "fragmentation channel.",
     _ADD, "never missing", "integer >= 1")
_add("qa_cmp_n_pos", "composition",
     "Number of spectra with ionization_mode == 'positive' (falls back to the adduct's trailing sign "
     "when ionization_mode is null).",
     "[M+H]+ x4 and [M-H]- x1: 4.",
     "Polarity coverage; positive-only evidence says nothing about acidic sites.",
     _ADD, "never missing", "integer >= 0")
_add("qa_cmp_n_neg", "composition",
     "Number of spectra with ionization_mode == 'negative' (same fallback).",
     "[M+H]+ x4 and [M-H]- x1: 1.",
     "Polarity coverage; a molecule seen in negative mode has an acidic or anion-binding site.",
     _ADD, "never missing", "integer >= 0")
_add("qa_cmp_both_polarities", "composition",
     "1 if the molecule has at least one positive and one negative spectrum, else 0.",
     "[M+H]+ x4 and [M-H]- x1: 1.",
     "Amphoteric ionisation; also marks molecules where cross-polarity evidence exists at all.",
     _ADD, "never missing", "0/1")
for _name, _adduct, _why in (
    ("qa_cmp_has_mh", "[M+H]+", "A protonated ion needs a basic site or sufficient gas-phase proton affinity."),
    ("qa_cmp_has_mnh4", "[M+NH4]+", "Ammonium adducts dominate for neutral polyoxygenated molecules (esters, glycosides, "
                                     "terpenoid lactones) that lack a basic site."),
    ("qa_cmp_has_mna", "[M+Na]+", "Sodium attaches to several oxygens at once; favoured by polyols, glycosides, polyethers."),
    ("qa_cmp_has_mk", "[M+K]+", "As sodium, with a softer cation; seen for strong chelators."),
    ("qa_cmp_has_mh_neg", "[M-H]-", "Deprotonation needs an acidic site (carboxylic acid, phenol, sulfate, acidic N-H)."),
    ("qa_cmp_has_mfa", "[M+CH2O2-H]-", "Formate attaches to neutral H-bond donors that do not deprotonate easily "
                                        "(sugar hydroxyls, amides)."),
    ("qa_cmp_has_mcl", "[M+Cl]-", "Chloride attachment, same reading as formate; competes with it."),
):
    _add(_name, "composition",
         f"1 if any spectrum of the molecule has adduct {_adduct}, else 0.",
         f"A molecule with {_adduct} at 40 eV: 1; without it: 0.",
         _why + " Which ions a molecule forms constrains its ionisable sites (F4 scores this against a candidate).",
         _ADD, "never missing (0 when absent)", "0/1")
_add("qa_cmp_n_dehydrated", "composition",
     "Number of distinct in-source water-loss adducts present among [M-H2O+H]+, [M-2H2O+H]+, [M-H2O-H]-.",
     "A molecule annotated [M+H]+, [M-H2O+H]+ and [M-2H2O+H]+: 2.",
     "In-source dehydration before isolation marks labile hydroxyls (tertiary or allylic alcohols, sterols, "
     "polyols). It is read from the adduct labels, not from fragment peaks.",
     _ADD, "never missing", "integer 0..3")
_add("qa_cmp_pos_no_protonated", "composition",
     "1 if the molecule has positive spectra but none is [M+H]+; 0 if it has [M+H]+; NaN without positive spectra.",
     "Only [M+Na]+ and [M+NH4]+ in positive mode: 1.",
     "The hosts extracted every common adduct, so a missing [M+H]+ beside cation adducts points to no basic site.",
     _ADD, "NaN when the molecule has no positive spectrum", "0/1")
_add("qa_cmp_neg_no_deprotonated", "composition",
     "1 if the molecule has negative spectra but none is [M-H]-; 0 if it has [M-H]-; NaN without negative spectra.",
     "Only [M+CH2O2-H]- in negative mode: 1.",
     "Anion attachment without deprotonation points to no acidic site.",
     _ADD, "NaN when the molecule has no negative spectrum", "0/1")
_add("qa_cmp_n_ce_distinct", "composition",
     "Number of distinct collision energies (eV, rounded to 0.5) over the molecule's single-energy spectra.",
     "[M+H]+ at 20, 40, 60 and [M-H]- at 40: 3.",
     "How well the energy axis is sampled; breakdown features need at least two.",
     _CE, "never missing (0 when no single-energy spectrum)", "integer >= 0")
_add("qa_cmp_n_merged", "composition",
     "Number of merged spectra (collision_energy_ev lists two or more energies).",
     "One merged 20/40/60 spectrum: 1.",
     "Merged spectra are energy-integrated; molecules that have only these cannot give a breakdown series.",
     _CE, "never missing", "integer >= 0")
_add("qa_cmp_merged_only", "composition",
     "1 if the molecule has spectra and none is single-energy, else 0.",
     "A molecule with only a merged 20/50 spectrum: 1.",
     "Marks the acquisition mode (stepped energy only); 31% of the natural-product sample molecules.",
     _CE, "never missing", "0/1")
_add("qa_cmp_ce_min", "composition",
     "Lowest collision energy (eV) over all values in collision_energy_ev of all spectra, merged lists included.",
     "Spectra at [40], [60] and [20, 40, 60]: 20.",
     "Softest activation available: decides whether the precursor and first-generation fragments can be seen.",
     _CE, "NaN when no spectrum has a resolved energy", "eV")
_add("qa_cmp_ce_max", "composition",
     "Highest collision energy (eV) over all values in collision_energy_ev of all spectra.",
     "Spectra at [40], [60] and [20, 40, 60]: 60.",
     "Hardest activation available: decides whether small skeletal fragments can be seen.",
     _CE, "NaN when no spectrum has a resolved energy", "eV")

# --------------------------------------------------------------------------- prec
_add("qa_prec_neutral_mass", "precursor",
     "Consensus neutral monoisotopic mass (Da): median over adducts of the per-adduct median of "
     "chem.neutral_mass(precursor_mz / (1 + tol.precursor_offset_ppm * 1e-6), adduct). Adducts that "
     "chem.parse_adduct cannot parse are skipped.",
     "[M+H]+ at 301.1410 and [M+Na]+ at 323.1230: 300.13372 and 300.13378, consensus 300.13375.",
     "The mass every candidate must match; pooling over adducts reduces the error of a single precursor.",
     _PREC, "NaN when no adduct parses", "Da",
     notes="The table is float32, which rounds a mass near 400 Da to about 0.08 ppm; F4 computes exact errors "
           "from precursor_mz itself. Sample error against the label: median +1.6 ppm, MAD 0.8, 95th pct 3.7.")
_add("qa_prec_mass_spread_ppm", "precursor",
     "(max - min) of the per-adduct neutral-mass estimates, in ppm of the consensus mass.",
     "300.13372 from [M+H]+ and 300.13378 from [M+Na]+: 0.2 ppm.",
     "Adduct-assignment reliability: a wrong adduct label moves its estimate by Da, a right one by under 5 ppm.",
     _PREC, "NaN with fewer than two parsable adducts", "ppm >= 0")
_add("qa_prec_within_adduct_spread_ppm", "precursor",
     "Largest (max - min) of precursor_mz within one adduct, in ppm.",
     "[M+H]+ precursors 301.1410, 301.1413: 1.0 ppm.",
     "Repeatability of the measured precursor between acquisitions of one ion.",
     _PREC, "NaN when no adduct has two spectra", "ppm >= 0")
_add("qa_prec_parity_odd", "precursor",
     "1 if the estimated nominal mass, round(M * (1 - 0.00045)) with M the consensus neutral mass, is odd; else 0.",
     "M = 435.2410: round(435.045) = 435, odd: 1.",
     "Nitrogen rule: an odd nominal mass means an odd number of nitrogens. The 0.00045 factor removes the "
     "typical mass excess; it recovers the true nominal mass for 99.98% of the 273,258 training structures "
     "between 150 and 1200 Da, against 97.07% for plain rounding.",
     _PREC, "NaN when the neutral mass is NaN", "0/1")
_add("qa_prec_mass_defect", "precursor",
     "M - round(M * (1 - 0.00045)), in Da: the consensus neutral mass minus its estimated nominal mass.",
     "M = 435.2410: 0.2410.",
     "Hydrogen adds +7.8 mDa per atom, oxygen -5.1, halogens and sulfur large negative amounts, so the "
     "defect at a given mass bounds the elemental composition.",
     _PREC, "NaN when the neutral mass is NaN", "Da, about -0.3 to 1.2", source=SRC_KMD)
_add("qa_prec_rmd_ppm", "precursor",
     "Relative mass defect: qa_prec_mass_defect / M * 1e6.",
     "0.2410 / 435.2410 * 1e6 = 553.7.",
     "Mass defect per unit mass tracks hydrogen saturation independently of size: lipids and terpenoids "
     "sit near 600 to 900, glycosides and polyphenols near 300 to 450, halogenated molecules far lower.",
     _PREC, "NaN when the neutral mass is NaN", "ppm", source=SRC_KMD)
_add("qa_prec_kmd_ch2", "precursor",
     "Kendrick mass defect on a CH2 base: KMD = N - M * 14 / 14.01565006, with N the estimated nominal "
     "mass round(M * (1 - 0.00045)). Using N instead of round(Kendrick mass) keeps it continuous above 750 Da.",
     "M = 435.2410, N = 435: KM = 434.7550, KMD = 0.2450.",
     "Zero for CnH2n; each ring or double bond adds 0.0134 and each oxygen 0.0229, so it is an "
     "unsaturation-plus-heteroatom index on a different axis from the plain defect.",
     _PREC, "NaN when the neutral mass is NaN", "Da", source=SRC_KMD)

# --------------------------------------------------------------------------- sig
_add("qa_sig_log_tic_max", "signal",
     "log10 of the largest per-energy TIC over the molecule's spectra, where per-energy TIC = "
     "base_peak_intensity * sum(normalised intensities, preset raw) / max(n_ce, 1).",
     "Base peak 2.0e5 counts, intensities summing to 3.2, single energy: log10(6.4e5) = 5.81.",
     "Ion current available for the best spectrum; sets how deep the fragment list goes and how much "
     "of it is noise.",
     _SIG, "NaN when base_peak_intensity is null for every spectrum", "log10 counts", preset="raw")
_add("qa_sig_log_bpi_max", "signal",
     "log10 of the largest base_peak_intensity over the molecule's spectra.",
     "Base peaks 2.0e5 and 4.0e4: 5.30.",
     "Raw signal level of the best spectrum, as the hosts filtered on it (>= 1000 counts).",
     _T + ("base_peak_intensity",), "NaN when base_peak_intensity is null for every spectrum", "log10 counts")
_add("qa_sig_log_bpi_min", "signal",
     "log10 of the smallest base_peak_intensity over the molecule's spectra.",
     "Base peaks 2.0e5 and 4.0e4: 4.60.",
     "The weakest spectrum; near 3.0 it sits at the hosts' acceptance threshold and is mostly noise.",
     _T + ("base_peak_intensity",), "NaN when base_peak_intensity is null for every spectrum", "log10 counts")
_add("qa_sig_log_tic_pos", "signal",
     "log10 of the largest per-energy TIC over the molecule's positive spectra.",
     "Positive spectra with per-energy TIC 6.4e5 and 1.0e5: 5.81.",
     "Ionisation efficiency in positive mode.",
     _SIG, "NaN without a positive spectrum or with null base peaks", "log10 counts", preset="raw")
_add("qa_sig_log_tic_neg", "signal",
     "log10 of the largest per-energy TIC over the molecule's negative spectra.",
     "Negative spectra with per-energy TIC 2.0e4: 4.30.",
     "Ionisation efficiency in negative mode.",
     _SIG, "NaN without a negative spectrum or with null base peaks", "log10 counts", preset="raw")
_add("qa_sig_logratio_neg_pos", "signal",
     "qa_sig_log_tic_neg - qa_sig_log_tic_pos.",
     "4.30 - 5.81 = -1.51.",
     "Acids ionise better in negative mode and bases in positive mode at equal concentration.",
     _SIG, "NaN unless both polarities are present", "log10 ratio", preset="raw")
_add("qa_sig_protonated_share", "signal",
     "Share of positive ion current carried by [M+H]+: its max per-energy TIC divided by the sum over the "
     "molecule's positive adducts of each adduct's max per-energy TIC. 0 when [M+H]+ is absent.",
     "[M+H]+ 6.0e4, [M+Na]+ 3.0e5, [M+NH4]+ 4.0e4: 0.15.",
     "One bounded number for 'does this molecule protonate or does it need a cation': the hosts extracted "
     "every common adduct, so the split of ion current between them reflects basic sites. Generalises the "
     "pairwise adduct ratios, which exist for under 15% of molecules.",
     _SIG, "NaN without a positive spectrum or with null base peaks", "0..1", preset="raw")
for _name, _num, _den, _why in (
    ("qa_sig_logratio_na_h", "[M+Na]+", "[M+H]+",
     "A molecule with no basic site protonates poorly and shows up sodiated instead."),
    ("qa_sig_logratio_nh4_h", "[M+NH4]+", "[M+H]+",
     "Ammonium attachment outcompetes protonation for neutral oxygen-rich molecules."),
    ("qa_sig_logratio_fa_mh", "[M+CH2O2-H]-", "[M-H]-",
     "Formate attachment outcompetes deprotonation when there is no acidic site."),
    ("qa_sig_logratio_dehyd_h", "[M-H2O+H]+", "[M+H]+",
     "Extent of in-source dehydration: labile hydroxyls lose water before isolation."),
):
    _add(_name, "signal",
         f"log10(max per-energy TIC of {_num} spectra) - log10(max per-energy TIC of {_den} spectra).",
         f"{_num} at 3.0e5 and {_den} at 6.0e4: log10(5) = 0.70.",
         _why + " Both ions come from the same injection, so the ratio cancels concentration.",
         _SIG, "NaN unless both adducts are present with non-null base peaks", "log10 ratio", preset="raw")
_add("qa_sig_log_floor_counts", "signal",
     "log10 of the median over spectra of (smallest normalised intensity * base_peak_intensity): the "
     "weakest recorded peak in raw counts.",
     "Weakest peaks at 9, 24 and 30 counts: log10(24) = 1.38.",
     "Detection floor of the acquisition; a high floor means the peak list was truncated.",
     _SIG, "NaN when base_peak_intensity is null for every spectrum", "log10 counts", preset="raw")
_add("qa_sig_dyn_range_max", "signal",
     "Largest over spectra of log10(1 / smallest normalised intensity).",
     "Smallest relative intensities 1e-4 and 3e-3: 4.0.",
     "Depth of the best spectrum in orders of magnitude; computable without base_peak_intensity.",
     _PEAKS, "NaN when every spectrum is empty", "log10", preset="raw")
_add("qa_sig_n_peaks_raw_max", "signal",
     "Largest raw peak count (preset raw, no intensity floor) over the molecule's spectra.",
     "Spectra with 40, 310 and 95 peaks: 310.",
     "Raw peak count follows signal level (Spearman 0.6 with base peak on the sample), unlike the "
     "floored counts in the shape group; it measures depth, not chemistry.",
     _PEAKS, "never missing (0 when every spectrum is empty)", "integer", preset="raw")

# --------------------------------------------------------------------------- shp (per polarity)
for _p, _pol in (("pos", "positive"), ("neg", "negative")):
    _miss = f"NaN when the molecule has no {_pol} spectrum with peaks"
    _head = f"On the composite spectrum of the {_pol} primary ion"

    def _shp(what, definition, example, rationale, norm, *, preset="f01", source=SRC_OWN, missing=None):
        _add(f"qa_shp_{_p}_{what}", "shape", f"{_head}: {definition}", example, rationale,
             _SIG, missing or _miss, norm, preset=preset, source=source)

    _shp("ce_mean", "mean of the collision energies (eV) that went into the composite.",
         "Composite from a merged 20/40/60 spectrum: 40.",
         "Context for every shape feature of this polarity: the same molecule looks different at 20 and at 60 eV.",
         "eV", preset="", missing=f"NaN when the molecule has no {_pol} spectrum or no resolved energy")
    _shp("n_peaks_f01", "number of body peaks at or above 1% of the base peak.",
         "Body peaks at 1.0, 0.5, 0.2, 0.004: 3.",
         "Richness of fragmentation; independent of signal level on the sample, unlike the raw count.",
         "integer >= 1")
    _shp("n_peaks_f05", "number of body peaks at or above 5% of the base peak.",
         "Body peaks at 1.0, 0.5, 0.2, 0.03: 3.",
         "Number of major dissociation channels; few for molecules with one dominant cleavage.",
         "integer >= 1", preset="f05")
    _shp("entropy", "spectral entropy S = -sum(p ln p), p = body intensities scaled to sum 1.",
         "Four equal peaks: ln 4 = 1.386; one peak: 0.",
         "Information content of the spectrum (Li 2021); low-entropy spectra discriminate candidates poorly.",
         "nats >= 0", source=SRC_LI)
    _shp("entropy_norm", "S / ln(n) with n the number of body peaks: evenness of the intensity distribution.",
         "Peaks 0.5, 0.25, 0.25 (as shares): S = 1.040, ln 3 = 1.099, ratio 0.946.",
         "Separates 'many peaks of similar height' from 'one peak plus grass' at equal peak count.",
         "0..1", source=SRC_LI, missing=_miss + " or the body has fewer than 2 peaks")
    _shp("top1_share", "share of summed body intensity carried by the base peak.",
         "Peaks 1.0, 0.5, 0.5: 0.5.",
         "Dominance of one channel: a single stable fragment or an intact precursor.",
         "0..1")
    _shp("wmz_frac", "intensity-weighted mean body m/z divided by the precursor m/z.",
         "Precursor 400; peaks 100 (I 1.0) and 300 (I 1.0): 0.5.",
         "Where the charge ends up: near 1 means small neutral losses, near 0.2 means small charged pieces.",
         "0..1")
    _shp("wmz_sd_frac", "intensity-weighted standard deviation of body m/z divided by the precursor m/z.",
         "Precursor 400; peaks 100 and 300 of equal intensity: 0.25.",
         "Spread of fragment sizes: bimodal (large losses plus small ions) against concentrated.",
         "0..0.5")
    _shp("bp_mz_frac", "m/z of the base peak divided by the precursor m/z.",
         "Precursor 400, base peak 163: 0.4075.",
         "Relative size of the most stable ion.",
         "0..1")
    _shp("band_lo", "share of body intensity at m/z below one third of the precursor m/z.",
         "Precursor 300; intensity 0.4 at 80 and 0.6 at 250: 0.4.",
         "Small charged fragments: aromatic or nitrogen-stabilised cores survive as low-mass ions.",
         "0..1")
    _shp("band_mid", "share of body intensity at m/z from one third up to two thirds of the precursor m/z.",
         "Precursor 300; intensity 0.4 at 80 and 0.6 at 150: 0.6.",
         "Half-molecule cleavages (glycosidic bonds, ester and amide links between two large parts).",
         "0..1")
    _shp("band_hi", "share of body intensity at m/z from two thirds of the precursor m/z up to the precursor "
         "peak (exclusive).",
         "Precursor 300; intensity 0.4 at 80 and 0.6 at 282: 0.6.",
         "Small neutral losses from an otherwise intact ion.",
         "0..1")
    _shp("min_mz", "lowest m/z (Da) among body peaks at or above 5% of the base peak.",
         "Peaks at 55.05 (I 0.02), 91.05 (I 0.3), 301.14 (I 1.0): 91.05.",
         "Smallest major fragment; an absolute value because small ions are the same species at any precursor mass.",
         "Da", preset="f05")
    _shp("max_gap_frac", "largest gap between consecutive m/z values in (body peaks at or above 5% of the base "
         "peak, plus the precursor m/z itself), divided by the precursor m/z.",
         "Precursor 400; major peaks at 85, 127, 289: gaps 42, 162, 111, so 0.405.",
         "Largest single step in the fragmentation ladder: big for molecules that shed one large unit, "
         "small for ones that erode gradually. The gap is not looked up in any dictionary (that is F2).",
         "0..1", preset="f05")
    _shp("survival", "survival yield SY = precursor-peak intensity / summed body intensity.",
         "Precursor peak 0.5, fragments summing to 1.5: 0.25.",
         "Overall resistance to dissociation across the energies in the composite.",
         "0..1", source=SRC_SY)
    _shp("survival_low", "(this one reads the primary ion's individual spectra, not the composite) survival "
         "yield near 20 eV. Route 1: SY of the single-energy spectrum nearest 20 eV within [10, 25] eV. "
         "Route 2, when there is none: SY of the merged spectrum with the fewest energies whose lowest energy "
         "is in [10, 25] eV, times k_eff = sum over its energies E of 10 ** (-0.09 * (E - E_low) / 10), "
         "clipped at 1.",
         "Single 20 eV spectrum with precursor share 0.30: 0.30. Merged 20/50 spectrum with precursor share "
         "0.20: k_eff = 1 + 10 ** -0.27 = 1.537, so 0.307.",
         "Resistance to dissociation at the softest energy, the only unsaturated point of the breakdown curve "
         "here (median 0.12 at 20 eV, 0.00 at 40 eV). A merged spectrum is the raw-count sum of its energies and "
         "its precursor peak comes from the lowest one, so SY_low = SY_merged * (summed ion current / ion "
         "current at the lowest energy); ion current falls by a median 0.09 log10 units per 10 eV on the sample.",
         "0..1", source=SRC_SY,
         missing=f"NaN when the {_pol} primary ion has no single spectrum in [10, 25] eV and no merged "
                 "spectrum whose lowest energy is in that range")
    _shp("grass_share", "share of summed body intensity carried by peaks below 1% of the base peak (preset raw).",
         "One peak at 1.0 and 200 peaks at 0.001: 0.2 / 1.2 = 0.167.",
         "Chemical noise and co-isolated material; a high share warns that peak-count evidence is unreliable.",
         "0..1", preset="raw")

# --------------------------------------------------------------------------- brk
_BRK_MISS = "NaN when the molecule has no single-energy spectrum"
_add("qa_brk_n_energies", "breakdown",
     "Number of distinct single energies in the reference series.",
     "[M+H]+ at 20, 40, 60 eV and [M-H]- at 40, 60: reference series [M+H]+, 3.",
     "Length of the breakdown series; the slope features need two.",
     _CE, "never missing (0 when no single-energy spectrum)", "integer >= 0")
_add("qa_brk_ref_pos", "breakdown",
     "1 if the reference series adduct is positive, 0 if negative.",
     "Reference series [M+H]+: 1.",
     "Breakdown numbers differ by polarity (Spearman 0.59 for survival between polarities of one molecule); "
     "this makes the split explicit.",
     _CE, _BRK_MISS, "0/1")
_add("qa_brk_ref_protic", "breakdown",
     "1 if the reference series adduct is [M+H]+ or [M-H]-, else 0.",
     "Reference series [M+Na]+: 0.",
     "Cation and anion adducts dissociate by losing the attached ion and are not comparable with proton-driven "
     "fragmentation.",
     _CE, _BRK_MISS, "0/1")
_add("qa_brk_sy_low", "breakdown",
     "Survival yield (preset f01) at the reference-series energy nearest 20 eV within [10, 25] eV.",
     "20 eV spectrum with precursor 0.6 and fragments summing to 1.4: 0.30.",
     "Survival near 20 eV is the only unsaturated point of the breakdown curve on this instrument "
     "(median 0.12 at 20 eV, 0.00 at 40 eV on the sample).",
     _PEAKS, "NaN when the series has no energy in [10, 25] eV", "0..1", preset="f01", source=SRC_SY)
_add("qa_brk_ce50_ev", "breakdown",
     "Energy (eV) at which survival yield crosses 0.5, by linear interpolation between the series points "
     "with the physical anchor SY(0 eV) = 1: the first crossing from at-or-above to below.",
     "SY 0.30 at 20 eV: crossing between (0, 1) and (20, 0.30) at 20 * 0.5 / 0.7 = 14.3 eV.",
     "Characteristic collision energy (Memboeuf 2010): a fragile glycoside and a rigid polycyclic of equal "
     "mass differ here.",
     _PEAKS, "NaN without a single-energy spectrum, or when survival never falls below 0.5 (right-censored; "
     "see qa_brk_ce50_lo_ev)", "eV", preset="f01", source=SRC_SY)
_add("qa_brk_ce50_lo_ev", "breakdown",
     "Lower bound of the 0.5 crossing: the highest series energy below the first crossing at which SY >= 0.5 "
     "(0 when even the lowest energy is already below 0.5).",
     "SY 0.8 at 20 eV and 0.1 at 40 eV: 20.",
     "States what the data establish, including for molecules that never drop below 0.5 "
     "(then it equals the highest energy measured).",
     _PEAKS, _BRK_MISS, "eV", preset="f01", source=SRC_SY)
_add("qa_brk_ce50_per_100mz", "breakdown",
     "qa_brk_ce50_ev divided by the reference adduct's precursor m/z, times 100.",
     "CE50 14.3 eV at precursor m/z 301.14: 4.75.",
     "Characteristic energy grows linearly with precursor mass (degrees of freedom); dividing leaves "
     "the part due to bond strength.",
     _PEAKS, "NaN when qa_brk_ce50_ev is NaN", "eV per 100 m/z", preset="f01", source=SRC_SY)
_add("qa_brk_wmz_low", "breakdown",
     "Intensity-weighted mean body m/z over precursor m/z at the reference-series energy nearest 20 eV within [10, 25].",
     "20 eV spectrum, precursor 400, precursor peak share 0.3 and one fragment at 300 with share 0.7: 0.825.",
     "Where the first-generation fragments sit: a large first loss (a sugar, an acyl group) pulls it down "
     "already at 20 eV. Only 0.52 rank-correlated with the 40 eV value, so it is a separate measurement.",
     _PEAKS, "NaN when the series has no energy in [10, 25] eV", "0..1", preset="f01")
_add("qa_brk_wmz_mid", "breakdown",
     "Intensity-weighted mean body m/z over precursor m/z at the series energy nearest 40 eV, if within 25 < E <= 45.",
     "40 eV spectrum, precursor 400, peaks 100 and 300 of equal intensity: 0.5.",
     "Fragmentation depth at a fixed energy, comparable between molecules.",
     _PEAKS, "NaN when the series has no energy in (25, 45] eV", "0..1", preset="f01")
_add("qa_brk_wmz_slope", "breakdown",
     "Change of (intensity-weighted mean body m/z / precursor m/z) from the mid energy (nearest 40 eV in "
     "(25, 45]) to the high energy (nearest 60 eV in (45, 70]) of the reference series, per 10 eV.",
     "0.45 at 40 eV and 0.30 at 60 eV: -0.075 per 10 eV.",
     "Late-stage erosion: how fast the remaining ions keep shrinking once the precursor is gone; near zero "
     "for molecules that reach a stable core by 40 eV.",
     _PEAKS, "NaN unless the reference series has both a mid and a high energy", "per 10 eV", preset="f01",
     notes="First defined as a least-squares slope over all series energies; replaced by this fixed energy pair "
           "because the first version depended on which energies a molecule happened to have (split-half -0.11).")
_add("qa_brk_entropy_mid", "breakdown",
     "Spectral entropy of the body at the series energy nearest 40 eV, if within 25 < E <= 45.",
     "40 eV spectrum with four equal peaks: 1.386.",
     "Entropy at a fixed energy, without the mixing of energies in the composite.",
     _PEAKS, "NaN when the series has no energy in (25, 45] eV", "nats", preset="f01", source=SRC_LI)
_add("qa_brk_entropy_low", "breakdown",
     "Spectral entropy of the body at the reference-series energy nearest 20 eV within [10, 25].",
     "20 eV spectrum with shares 0.7 and 0.3: 0.611.",
     "Number of competing first-generation channels, before secondary fragmentation fills the spectrum.",
     _PEAKS, "NaN when the series has no energy in [10, 25] eV", "nats", preset="f01", source=SRC_LI)
_add("qa_brk_entropy_slope", "breakdown",
     "Change of spectral entropy of the body from the mid energy (nearest 40 eV in (25, 45]) to the high "
     "energy (nearest 60 eV in (45, 70]) of the reference series, per 10 eV.",
     "S 2.0 at 40 eV and 2.4 at 60 eV: +0.20 per 10 eV.",
     "Whether new channels keep opening with energy (positive) or the ion funnels into a few stable "
     "fragments (negative).",
     _PEAKS, "NaN unless the reference series has both a mid and a high energy", "nats per 10 eV",
     preset="f01", source=SRC_LI,
     notes="First defined as a least-squares slope over all series energies; replaced by a fixed energy pair.")
_add("qa_brk_npeaks_slope", "breakdown",
     "Least-squares slope of ln(number of body peaks >= 1% of base peak) against energy, per 10 eV.",
     "10 peaks at 20 eV and 40 at 60 eV: ln(4) / 4 = 0.35 per 10 eV.",
     "Growth of the fragment set with energy.",
     _PEAKS, "NaN with fewer than two distinct single energies", "per 10 eV", preset="f01")
_add("qa_brk_tic_slope", "breakdown",
     "Change of log10(per-energy TIC) from the mid energy (nearest 40 eV in (25, 45]) to the high energy "
     "(nearest 60 eV in (45, 70]) of the reference series, per 10 eV.",
     "TIC 1e6 at 40 eV and 4e5 at 60 eV: -0.20 per 10 eV.",
     "Ion current lost with energy: charge carried away on ions below the recorded m/z range or scattered. "
     "Sample median -0.09 per 10 eV.",
     _SIG, "NaN unless the reference series has both a mid and a high energy with non-null base peaks",
     "log10 per 10 eV", preset="raw",
     notes="First defined as a least-squares slope over all series energies; replaced by a fixed energy pair.")
_add("qa_brk_bp_persist", "breakdown",
     "Share of the series energies whose base peak lies within w of the most common base-peak m/z of the series.",
     "Base peak at 163.04 for 20 and 40 eV and at 135.04 for 60 eV: 2/3.",
     "One persistent base peak means a stable core ion; a moving one means sequential fragmentation.",
     _PEAKS, "NaN with fewer than two distinct single energies", "0..1", preset="f01")
_add("qa_brk_cos_adjacent", "breakdown",
     "Mean cosine similarity (square-root intensities, one-to-one peak matching within w) between spectra at "
     "adjacent energies of the reference series.",
     "20 against 40 eV: 0.6; 40 against 60 eV: 0.8; mean 0.7.",
     "Turnover of the spectrum with energy; near zero between neighbours can also mean a mis-assigned spectrum.",
     _PEAKS, "NaN with fewer than two distinct single energies", "0..1", preset="f01")

_add("qa_brk_cos_mid_high", "breakdown",
     "Cosine similarity (square-root intensities, one-to-one peak matching within w, body peaks >= 1% of base "
     "peak) between the reference-series spectra at the mid energy (nearest 40 eV in (25, 45]) and the high "
     "energy (nearest 60 eV in (45, 70]).",
     "40 eV peaks 100 and 300 (equal); 60 eV peaks 60, 100, 300 at 0.5, 1, 0.5: (1 + sqrt(0.5)) / 2 = 0.854.",
     "Turnover of the spectrum between 40 and 60 eV: high when the same stable ions persist, low when "
     "fragments keep being replaced by smaller ones.",
     _PEAKS, "NaN unless the reference series has both a mid and a high energy", "0..1", preset="f01")
# --------------------------------------------------------------------------- agr
_add("qa_agr_corrob_frac", "agreement",
     "Over adducts with at least two independent spectra: share of the composite's intensity (peaks >= 5% of "
     "base peak, fragments only) at m/z seen within w in at least two of the adduct's independent spectra "
     "(preset raw for presence). Mean over such adducts.",
     "Composite fragments 0.9 (seen at 20 and 40 eV) and 0.3 (seen once): 0.75.",
     "Peaks that recur across acquisitions are real; a low share marks noise or a mixed spectrum.",
     _PEAKS, "NaN when no adduct has two independent spectra", "0..1", preset="f05")
_add("qa_agr_xadduct_modcos", "agreement",
     "Mean, over polarities with at least two adducts, of the modified cosine (square-root intensities; a "
     "peak may match at the same m/z or shifted by the precursor m/z difference, within w) between the "
     "composite of the primary ion and the composite of every other adduct of that polarity.",
     "[M+H]+ and [M+NH4]+ composites sharing all fragments at the same m/z: 1.0.",
     "Two adducts of one molecule share fragments directly or shifted by the adduct mass; no overlap at all "
     "suggests a wrong adduct label or a co-eluting compound.",
     _PEAKS, "NaN when no polarity has two adducts", "0..1", preset="f01")
_add("qa_agr_min_sibling_sim", "agreement",
     "For each independent spectrum, the best modified cosine to any other independent spectrum of the same "
     "polarity; the feature is the minimum of these over the molecule's spectra.",
     "Three spectra with best-sibling similarities 0.8, 0.7, 0.05: 0.05.",
     "Finds the one spectrum nothing else corroborates.",
     _PEAKS, "NaN when no polarity has two independent spectra", "0..1", preset="f01")
_add("qa_agr_xpol_nl_cos", "agreement",
     "Cosine between the neutral-loss composites (precursor m/z - fragment m/z, fragments only, square-root "
     "intensities, matching within w) of the positive and the negative primary ions, when both are "
     "[M+H]+ and [M-H]-.",
     "Both polarities lose 18.011 and 162.053 with similar weights: about 1.",
     "Agreement of the two polarities on which neutral pieces leave, without naming them.",
     _PEAKS, "NaN unless the molecule has both [M+H]+ and [M-H]-", "0..1", preset="f01")
_add("qa_agr_merged_recon_cos", "agreement",
     "Mean cosine between each redundant merged spectrum and the raw-count sum of its single-energy spectra.",
     "Merged 20/40/60 equal to the sum of the three singles: 1.0.",
     "Checks the processing; below 1 when a constituent single was filtered out by the hosts.",
     _SIG, "NaN when the molecule has no redundant merged spectrum", "0..1", preset="raw", source=SRC_E180)


# --------------------------------------------------------------------------- pruning
# Numbers are from python -m features.f1_qa.validate on the 400-molecule sample (seed 0 for the
# stability splits). "split-half" is the Spearman correlation, across molecules, between the feature
# computed on two disjoint random halves of a molecule's spectra.
_DROPPED = {
    "qa_cmp_pos_no_protonated":
        "redundant, |Spearman| 1.000 with qa_cmp_has_mh (it is 1 - has_mh wherever a positive spectrum exists; "
        "qa_cmp_n_pos = 0 marks the rest).",
    "qa_cmp_neg_no_deprotonated":
        "redundant, |Spearman| 1.000 with qa_cmp_has_mh_neg (same construction; qa_cmp_n_neg = 0 marks the rest).",
    "qa_cmp_n_ce_distinct": "redundant, Spearman 0.993 with qa_brk_n_energies.",
    "qa_prec_within_adduct_spread_ppm":
        "source artefact, KS 0.64 between the two sources: enveda-180 stores one precursor value per adduct (spread "
        "exactly 0 for 42% of molecules that have the feature), np-examples one per spectrum. It measures the file "
        "format, not the molecule.",
    "qa_sig_log_tic_max": "redundant, Spearman 0.981 with qa_sig_log_tic_pos.",
    "qa_sig_logratio_nh4_h":
        "coverage 4.0% (16 molecules): too few to validate. qa_sig_protonated_share carries the same contrast "
        "for 93.5% of molecules.",
    "qa_sig_logratio_fa_mh": "coverage 3.2% (13 molecules): too few to validate.",
    "qa_sig_logratio_dehyd_h":
        "coverage 3.8% (15 molecules): too few to validate. qa_cmp_n_dehydrated keeps the presence signal.",
    "qa_brk_sy_low":
        "replaced by qa_shp_{pos,neg}_survival_low, the same number for the primary ion that also covers "
        "merged-only molecules (coverage 81% positive against 49.5%).",
    "qa_brk_ce50_ev":
        "not measurable here: survival yield is below 0.5 at 20 eV for every sample molecule ([M+H]+ maximum "
        "0.47, n 168), so the crossing is never bracketed by two measurements. The anchored interpolation is a "
        "monotone transform of survival at the first energy (Spearman 0.996 with qa_brk_sy_low) and returns "
        "20 eV for any series that starts at 40 eV.",
    "qa_brk_ce50_lo_ev": "constant 0 on the sample, for the reason given under qa_brk_ce50_ev.",
    "qa_brk_ce50_per_100mz":
        "unsupported scaling: survival at 20 eV does not grow with mass on this sample (Spearman 0.03 for "
        "[M+H]+, n 168; 0.15 and 0.02 within the two sources), so dividing by m/z only injects mass "
        "(Spearman -0.53 with the label mass).",
    "qa_brk_npeaks_slope":
        "Spearman 0.95 with qa_brk_entropy_slope when both were least-squares slopes; the entropy version is kept.",
    "qa_brk_bp_persist":
        "coarse and unstable: 8 distinct values, split-half -0.07; its value depends on how many energies the "
        "series has.",
    "qa_brk_cos_adjacent":
        "replaced by qa_brk_cos_mid_high. Averaging over whichever adjacent pairs exist made it depend on the "
        "energy set (drop-one stability 0.72, split-half -0.08).",
    "qa_agr_merged_recon_cos":
        "a processing check, not a molecule property: median 1.000, standard deviation 0.011, KS 0.39 between "
        "sources. It is how the finding that a merged spectrum is the sum of its singles was established.",
}
for _p in ("pos", "neg"):
    _DROPPED[f"qa_shp_{_p}_n_peaks_f01"] = (
        "redundant with qa_shp_*_entropy: Spearman 0.979 (positive), 0.934 (negative).")
    _DROPPED[f"qa_shp_{_p}_entropy_norm"] = (
        "nothing beyond its neighbours: Spearman 0.94 with n_peaks_f05 and 0.92 with entropy (positive).")
    _DROPPED[f"qa_shp_{_p}_wmz_sd_frac"] = (
        "energy-driven: split-half 0.005 (positive) and 0.20 (negative); rank correlation between the 20 and "
        "60 eV spectra of one [M+H]+ ion -0.07.")
    _DROPPED[f"qa_shp_{_p}_bp_mz_frac"] = (
        "energy-driven: split-half 0.25 (positive) and 0.30 (negative); 20-against-60 eV rank correlation 0.11; "
        "Spearman 0.79 with wmz_frac.")
    _DROPPED[f"qa_shp_{_p}_survival"] = (
        "replaced by qa_shp_*_survival_low: the composite's survival depends on whether a low energy went into "
        "the composite (split-half -0.12 positive, 0.02 negative) and is 0.970 / 0.962 rank-correlated with "
        "survival_low where both exist.")

_unknown = set(_DROPPED) - {s.name for s in SPECS}
assert not _unknown, _unknown
SPECS = [replace(s, status="dropped", notes=(s.notes + " " if s.notes else "") + "Dropped: " + _DROPPED[s.name])
         if s.name in _DROPPED else s for s in SPECS]

# --------------------------------------------------------------------------- interface-only columns
# Returned by compute and read by F4 (observed adduct set against a candidate's ionisable sites), but
# not proposed as ranker features: too rare on the sample to stand on their own or to be validated.
_INTERFACE = {
    "qa_cmp_has_mk": "interface only: fires for 4.0% of sample molecules (16) and no label property tracks it "
                     "(best absolute Spearman 0.17 of 37 tried). Kept so each test adduct has a column for F4.",
    "qa_cmp_has_mcl": "interface only: fires for 1.2% of sample molecules (5), under the 2% line of the charter. "
                      "Kept so each test adduct has a column for F4.",
}
assert set(_INTERFACE) <= {s.name for s in SPECS if s.status != "dropped"}
SPECS = [replace(s, status="interface", notes=(s.notes + " " if s.notes else "") + _INTERFACE[s.name])
         if s.name in _INTERFACE else s for s in SPECS]
