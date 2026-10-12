"""F3-cf ledger rows: in-silico fragmentation of a candidate against the query.

The only family that breaks bonds. Terms used by every definition below
(implementation: features/f3_cf/fragmenter.py and compute.py):

FRAGMENTS of a candidate (stereo-stripped heavy-atom graph, hydrogens kept on
their atoms):
- A depth-1 EVENT is either one cut of an acyclic single bond between two
  heavy atoms, or a ring opening: two ring bonds whose joint removal
  disconnects the molecule (two bonds of the same ring, or of one fused
  system when they lie on exactly the same cycles). Each event splits the
  molecule into two pieces; both pieces are depth-1 fragments.
- A depth-2 fragment is what is left after two different depth-1 events:
  molecule minus one piece of each, for every pair of events whose removed
  pieces are disjoint. It is always connected. If a candidate has more than
  20,000 of them, the 20,000 with the lowest (bond cost, mass) are kept.
- n_bonds of a fragment = bonds cut to isolate it (1 to 4). Bond cost = sum
  over the cut bonds of w_order * w_hetero, w_order = 1 single, 2 double,
  3 triple or aromatic; w_hetero = 1 if either atom is not carbon, else 2
  (weights of MAGMa, Ridder et al. 2012).
- Fragment mass m_f = sum of its atoms' monoisotopic masses with their own
  hydrogens (the homolytic piece).

IONS. A fragment explains a peak when |m/z_peak - (m_f + h*m_H + carrier)| is
within tol.fragment_window(m/z) (default max(0.003 Da, 10 ppm)), where
- carrier = +proton for [M+H]+, [M+NH4]+, [M-H2O+H]+, [M-2H2O+H]+ and any
  other positive adduct; +Na+ or +K+ (metal retained) or +proton (metal lost)
  for [M+Na]+ / [M+K]+; -proton for [M-H]-, [M-H2O-H]-, [M+CH2O2-H]-,
  [M+Cl]- and any other negative adduct;
- h is the hydrogen shift, an integer with |h| <= min(n_bonds, 2). h and
  n_bonds of the same parity give an even-electron ion, otherwise a radical ion;
- in negative mode the fragment must contain at least one non-carbon heavy atom;
- for the in-source water-loss adducts one (two for -2H2O) extra H2O may be
  missing from the fragment at no depth cost.
The best explanation of a peak is the one with the lowest bond cost, ties
broken by smaller |h|, then smaller mass error.

THREE NESTED VIEWS of "explained": d1 = by a depth-1 fragment; b2 = by a
fragment with at most two bonds cut (depth 1, or two acyclic cuts); d2 = by
any fragment of depth <= 2 (up to four bonds). On the sample the narrower
view separates isomers better and the wider one covers more intensity.

PEAKS. Spectra are read with clean_peaks preset 'f01' (>= 1% of base peak).
Considered peaks are those below precursor m/z - 0.5 Da. A spectrum with no
considered peak, or whose polarity cannot be told, is skipped. A merged
spectrum (several collision energies) is skipped when single-energy spectra of
the same adduct cover all of its energies (F1: it is their sum).

POOLING. Each per-spectrum quantity is averaged over the molecule's used
spectra with equal weight unless the definition says otherwise. I_p is the
peak's intensity relative to the base peak.

Worked examples use a synthetic [M+H]+ spectrum of quercetin 3-O-glucoside
(Q3G, C21H20O12, M = 464.0955): peaks at 303.0499 (Y0+, aglycone-OH2+; the
aglycone-O piece + 2H, n_bonds 1, cost 1) intensity 1.0 and 163.0601 (B+,
glucosyl oxonium; the sugar piece, h = -1, n_bonds 1, cost 1) intensity 0.5.

Import-safe without RDKit (pure data).
"""
from __future__ import annotations

from features.common.spec import FeatureSpec

FAMILY = "f3_cf"
_IN = ("ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "ionization_mode", "smiles")
_IN_CE = _IN + ("collision_energy_ev",)
_MISS = "NaN when the SMILES does not parse, the molecule has no used spectrum, or the candidate has more than 120 heavy atoms"
_SRC_MF = ("MetFrag: Wolf et al. 2010, BMC Bioinformatics 11:148 (abstract only); Ruttkies et al. 2016, "
           "J. Cheminform. 8:3 (CC BY 4.0; PMC4732001 read 2026-10-09: the exponents 1.84, 0.59 and 0.47 and the "
           "default tree depth 2 are from this paper). MetFrag itself is LGPL 2.1 or later; no code was read")
_SRC_MG = ("MAGMa: Ridder et al. 2012, Rapid Commun. Mass Spectrom. 26(20):2461-2471 (paywalled, abstract only); "
           "bond weights from NLeSC/MAGMa pars.py and their use in fragmentation_py.py (Apache-2.0), read "
           "2026-10-09/10: type weights 1 / 2 / 3 / 3, doubled when both atoms are carbon, missing-fragment "
           "penalty 10")
_SRC_K = ("Kaggle discussion 743254, read at its origin 2026-10-10 (signed out). In the comments a participant's "
          "ablation on a 241-molecule same-formula panel reports +0.030 MRR for down-weighting 2-bond cleavages, "
          "-0.002 for hand-written bond propensity weights and -0.031 for allowing 3-bond cleavages; the same "
          "participant then measured the combined gain 2.8 times smaller on held-out panels. Participant claims, "
          "not reproduced here")


def _s(name, group, definition, example, rationale, source="own", norm="[0, 1]", **kw) -> FeatureSpec:
    kw.setdefault("inputs", _IN)
    kw.setdefault("missing", _MISS)
    kw.setdefault("preset", "f01")
    kw.setdefault("needs_rdkit", True)
    kw.setdefault("cost", "low")
    kw.setdefault("status", "implemented")
    return FeatureSpec(name=name, family=FAMILY, group=group, definition=definition, example=example,
                       rationale=rationale, source=source, norm=norm, **kw)


SPECS = [
    # ---- how much of the spectrum the candidate's bonds can produce -------
    _s("cf_exp_int_d1", "explain", "Share of considered intensity explained by depth-1 fragments: sum of I_p over peaks with a depth-1 "
       "explanation / sum of I_p over considered peaks, per spectrum, then pooled.", "Q3G example: both peaks are single cuts of the glycosidic bond -> 1.0; "
       "for quercetin 7-O-glucoside the same two peaks are also single cuts -> 1.0 (position isomers of one bond are not separated by masses alone)",
       "A true structure must be able to produce the main low-energy peaks with one cleavage event; isomers with a different skeleton cannot.",
       source=_SRC_MF),
    _s("cf_exp_int_b2", "explain", "Share of considered intensity explained by fragments with at most TWO bonds cut "
       "(a depth-1 fragment, or two acyclic cuts), per spectrum, pooled.", "Q3G example -> 1.0",
       "The two-bond limit of MAGMa-style scoring: adds consecutive simple losses to the depth-1 set without opening the "
       "three- and four-bond space, where chance matches dominate.", source=_SRC_MG + "; " + _SRC_K),
    _s("cf_exp_int_d2", "explain", "Share of considered intensity explained by any fragment of depth 1 or 2 (up to four bonds cut: "
       "two ring openings), per spectrum, pooled.", "Q3G example -> 1.0",
       "The MetFrag-style coverage at tree depth 2. Fused polycycles (steroids, terpenoids) have few acyclic bonds, so "
       "their fragments need this depth.", source=_SRC_MF),
    _s("cf_exp_cnt_d1", "explain", "Share of considered PEAKS (unweighted) with a depth-1 explanation, per spectrum, pooled.",
       "Q3G example: 2 of 2 -> 1.0", "Intensity shares are dominated by one or two peaks; the count share uses the many weak peaks, which are "
       "individually noisy but numerous.", source=_SRC_MF),
    _s("cf_exp_cnt_b2", "explain", "Share of considered peaks (unweighted) explained by a fragment with at most two bonds cut, per spectrum, pooled.",
       "Q3G example -> 1.0", "Count coverage of the two-bond set; with cf_exp_cnt_d1 it shows how much of the peak list needs a second simple loss.", source=_SRC_MG),
    _s("cf_exp_int_ee", "explain", "Share of considered intensity explained by an EVEN-ELECTRON ion of a fragment with at most two bonds cut, "
       "i.e. by some such explanation whose hydrogen shift h has the parity of its n_bonds.", "Q3G example: Y0+ (n_bonds 1, h +1) and B+ (n_bonds 1, h -1) are even-electron -> 1.0",
       "Electrospray CID gives almost only even-electron fragments; an explanation that needs a radical ion is usually a coincidence of masses.",
       source="even-electron rule; Karni and Mandelbaum 1980, Org. Mass Spectrom. 15(2):53-64 (exists as cited; not read)"),
    _s("cf_exp_int_upper", "explain", "Share of intensity explained at depth 1, restricted to considered peaks above half the precursor m/z; "
       "NaN for a spectrum with no such peak.", "Q3G example: only 303.05 lies above 232.6 and it is explained -> 1.0",
       "Large fragments are formed by one event and few substructures can match them by chance, so this is the specific half of the spectrum.",
       missing=_MISS + ", or no spectrum has a considered peak above half the precursor m/z"),
    _s("cf_exp_int_d2w", "explain", "As cf_exp_int_d2, but a depth-2 fragment may additionally lose one H2O when it contains a hydroxyl "
       "(bond cost +1, n_bonds +1).", "Q3G example -> 1.0 (no gain; the extension matters for sugar and polyol fragments at 60 eV)",
       "Water loss from a fragment is the commonest third step; the extension buys it without opening the full depth-3 space, "
       "which participants found harmful.", source="own; " + _SRC_K),
    _s("cf_exp_idf", "explain", "Explained intensity (fragments with at most two bonds cut) with each peak weighted by its rarity in the candidate pool of the SAME molecule: "
       "sum over explained peaks of I_p * w_p / sum over considered peaks of I_p * w_p, w_p = log((N + 1) / (n_p + 1)), N = candidates of the "
       "molecule with a parseable structure, n_p = how many of them explain peak p the same way. Per spectrum, pooled.",
       "Pool of Q3G and one isomer that explains only 303.05: N = 2, w(303.05) = log(3/3) = 0, w(163.06) = log(3/2) = 0.405 -> Q3G 1.0, isomer 0.0",
       "Peaks that every candidate explains carry no information about which isomer is right; this puts the weight on the peaks that split the pool.",
       missing=_MISS + ", or the pool has one candidate, or no considered peak has positive weight",
       notes="Pool-relative: the value of one candidate depends on the others listed for the molecule."),
    _s("cf_exp_idf_d1", "explain", "As cf_exp_idf, with 'explained' meaning explained by a depth-1 fragment.",
       "Pool of Q3G and one isomer that explains only 303.05 -> Q3G 1.0, isomer 0.0",
       "Trial: rarity weighting on the more specific depth-1 view.", missing=_MISS + ", or the pool has one candidate, or no considered peak has positive weight",
       notes="Pool-relative."),
    # ---- how hard the explanations are -----------------------------------
    _s("cf_dep_nbonds_mean", "depth", "Intensity-weighted mean, over explained peaks (depth <= 2), of the smallest n_bonds among each peak's "
       "explanations; per spectrum, pooled.", "Q3G example: both peaks need 1 bond -> 1.0", "Parsimony: the right structure reaches its peaks with fewer "
       "broken bonds. Participants report that favouring fewer cleavages was the largest single gain in a fragmenter score.",
       source=_SRC_K + "; " + _SRC_MG, norm="1 to 4",
       missing=_MISS + ", or no considered peak is explained"),
    _s("cf_dep_d2_share", "depth", "Share of the explained intensity (depth <= 2) that has no depth-1 explanation: "
       "(cf_exp_int_d2 - cf_exp_int_d1) / cf_exp_int_d2 computed per spectrum, pooled.", "Q3G example -> 0.0",
       "Separates candidates that explain the same intensity mostly by single events from those that need two events for it.",
       missing=_MISS + ", or no considered peak is explained"),
    _s("cf_dep_cost_mean", "depth", "Intensity-weighted mean, over explained peaks (depth <= 2), of the lowest bond cost among each peak's "
       "explanations; per spectrum, pooled.", "Q3G example: both peaks cut one C-O bond, cost 1 -> 1.0",
       "Bond cost adds bond type to the count: carbon-heteroatom single bonds are cheap, aromatic and C-C bonds dear.", source=_SRC_MG,
       norm="1 to about 24", missing=_MISS + ", or no considered peak is explained"),
    # ---- combined scores from the literature -------------------------------
    _s("cf_sc_magma", "score", "MAGMa-style penalty: sum over considered peaks of I_p * c_p / sum of I_p, where c_p = min(lowest bond cost, 10) "
       "for an explained peak (depth <= 2) and 10 for an unexplained one; per spectrum, pooled. Lower is better.",
       "Q3G example: (1.0*1 + 0.5*1) / 1.5 = 1.0; a candidate that cannot explain 163.06: (1.0*1 + 0.5*10) / 1.5 = 4.0",
       "One number for coverage and difficulty together, with MAGMa's missing-fragment penalty of 10.", source=_SRC_MG, norm="1 to 10"),
    _s("cf_sc_metfrag", "score", "MetFrag-style score: sum over explained peaks (depth <= 2) of (m/z_p / precursor m/z)^1.84 * I_p^0.59 / "
       "cost_p^0.47, divided by the same sum over all considered peaks with cost 1; per spectrum, pooled. cost_p is the lowest bond cost.",
       "Q3G example: both explained at cost 1 -> 1.0", "MetFrag's fitted exponents weight heavy, intense peaks and discount expensive bond sets; "
       "the bond cost stands in for MetFrag's bond dissociation energies.", source=_SRC_MF),
    _s("cf_sc_metfrag_d1", "score", "As cf_sc_metfrag, with only depth-1 explanations in the numerator (cost = lowest depth-1 bond cost).",
       "Q3G example -> 1.0", "Trial: the MetFrag weighting on the more specific depth-1 view.", source=_SRC_MF),
    _s("cf_sc_parsimony", "score", "Sum over considered peaks of I_p * 2^(1 - n_p) / sum of I_p, n_p = smallest n_bonds explaining the peak "
       "(depth <= 2), unexplained peaks contribute 0; per spectrum, pooled.", "Q3G example: both at 1 bond -> 1.0; both at 2 bonds would give 0.5",
       "Coverage with each extra broken bond halving the credit: the down-weighting of multi-bond cleavages that participants found worth more "
       "than any bond-type weighting.", source=_SRC_K),
    # ---- the peaks that matter most ---------------------------------------
    _s("cf_top_base", "top", "Credit for the strongest considered peak of each spectrum: 1 if it is explained at depth 1, 0.5 if only at depth 2, "
       "0 if unexplained; pooled.", "Q3G example: 303.05 is a single cut -> 1.0", "A structure that cannot produce the base peak is almost certainly "
       "wrong, whatever it does with the small peaks.", norm="{0, 0.5, 1} per spectrum, mean over spectra"),
    _s("cf_top_3", "top", "Mean of the same credit (1 / 0.5 / 0) over the three strongest considered peaks of each spectrum (fewer if the spectrum "
       "has fewer); pooled.", "Q3G example: (1 + 1) / 2 = 1.0", "The base peak alone is often a trivial loss every isomer shares; the next two peaks "
       "are where skeletons start to differ."),
    _s("cf_top_unexpl_max", "top", "Intensity of the strongest considered peak with no explanation at depth <= 2 (0 when all are explained); "
       "per spectrum, pooled.", "Q3G example -> 0.0", "The glaring hole: one intense peak the candidate cannot make counts against it more than "
       "many unexplained noise peaks."),
    _s("cf_top_unexpl_b2", "top", "As cf_top_unexpl_max, counting a peak as explained only by fragments with at most two bonds cut.",
       "Q3G example -> 0.0", "Trial: the glaring hole measured against the two-bond set.", norm="[0, 1]"),
    # ---- hydrogen rearrangement burden -------------------------------------
    _s("cf_h_abs_mean", "hshift", "Intensity-weighted mean |h| of the best explanation of each explained peak (depth <= 2); per spectrum, pooled.",
       "Q3G example: |+1| and |-1| -> 1.0", "Each unit of h is a hydrogen that had to move across the broken bond; explanations of the true structure "
       "need the minimum that valence allows.", source="hydrogen shift within +-(bonds broken): MAGMa fragmentation_py.py (Apache-2.0, read 2026-10-10); the "
       "range attributed to MetFrag in the first pass was not found in Ruttkies 2016. FIORA, Nowatzky et al. 2025, "
       "Nat. Commun. 16:2298 (CC BY; code MIT) for the observed ion series", norm="0 to 2",
       missing=_MISS + ", or no considered peak is explained"),
    _s("cf_h_radical_share", "hshift", "Share of explained intensity (depth <= 2) whose best explanation is a radical ion (h and n_bonds of "
       "different parity); per spectrum, pooled.", "Q3G example -> 0.0", "Complements cf_exp_int_ee: here the cheapest explanation itself is "
       "odd-electron. Methoxy-arene candidates legitimately score above zero (CH3 radical loss).",
       missing=_MISS + ", or no considered peak is explained"),
    # ---- mass accuracy of the matches -------------------------------------
    _s("cf_err_ppm_abs", "error", "Intensity-weighted mean absolute mass error in ppm of the best explanations (depth <= 2), all used spectra "
       "of the molecule together. With compute(electron_offset=k), k x 0.45 mDa is first taken out of the signed error of every "
       "positive-mode match (the electron-mass error of the training sources; build_all passes the k it measures, 1.0 on "
       "training data, so the pipeline value is the corrected one; None, the direct-call default, reports raw errors).",
       "Q3G example: synthetic peaks at the exact masses -> 0.0 (raw). The same peaks 0.45 mDa high, as positive-mode training "
       "fragments are: 2.2 raw (1.5 ppm at m/z 303 and 2.8 ppm at m/z 163, equal intensity), 0.0 with electron_offset=1.",
       "Real fragment matches sit within the instrument's 1-3 ppm; coincidental matches spread uniformly across the 10 ppm window.",
       norm="0 to tolerance (ppm; larger below 300 m/z where the 0.003 Da floor applies)", missing=_MISS + ", or no considered peak is explained"),
    _s("cf_err_ppm_sd", "error", "Standard deviation of the signed ppm errors of the best explanations (depth <= 2) over all explained peaks of "
       "the molecule; NaN with fewer than 3 explained peaks. The errors are corrected like those of cf_err_ppm_abs when "
       "compute is given electron_offset (a constant offset in Da is not constant in ppm, so it widens the raw spread).",
       "Q3G example: 2 explained peaks -> NaN",
       "True matches share the spectrum's calibration offset, so their errors cluster; a wrong candidate's matches scatter.",
       norm="ppm, 0 to about 6", missing=_MISS + ", or fewer than 3 explained peaks"),
    # ---- which of the candidate's bonds are seen breaking -----------------
    _s("cf_cut_n_used", "cuts", "Number of distinct depth-1 events of the candidate with at least one piece matching a considered peak in any "
       "used spectrum.", "Q3G example: one event (the glycosidic C-O bond; both pieces seen) -> 1", "Counts independent cleavage sites supported by "
       "the data, as opposed to many peaks all explained through one bond.", norm="integer >= 0"),
    _s("cf_cut_cheap_recall", "cuts", "Among the candidate's cheap events (acyclic carbon-heteroatom single bonds whose two pieces both have at "
       "least 3 heavy atoms), the share with a piece matching a considered peak in any used spectrum.",
       "Q3G example: cheap events are aglycone O-C(sugar) and aglycone C-O; pieces of the first are seen, the second gives 287.055 and 179.055 "
       "which are absent -> 0.5", "The reverse direction: fragments the candidate PREDICTS but the spectrum lacks. A structure whose most labile "
       "bonds leave no trace is suspect.", missing=_MISS + ", or the candidate has no cheap event"),
    _s("cf_cut_both_sides", "cuts", "Intensity of complementary pairs: over depth-1 events for which BOTH pieces match considered peaks in the "
       "same spectrum, the largest value of min(I of the two peaks); per spectrum, pooled (0 when no event has both).",
       "Q3G example: 303.05 (1.0) and 163.06 (0.5) are the two sides of one cut -> 0.5", "Seeing both halves of one bond cleavage as ions pins "
       "that bond in the structure; a formula-level complement test cannot say the two pieces are joined by a single bond."),
    _s("cf_cut_d2_supported", "cuts", "Of the intensity explained only at depth 2, the share whose depth-2 explanation has a parent observed: "
       "one of its two events also yields a depth-1 fragment (the molecule minus one removed piece) that matches a considered peak in some used "
       "spectrum of the same polarity.", "Q3G example: nothing is explained only at depth 2 -> NaN",
       "A two-step fragment should come with its intermediate somewhere in the energy series; this is the fragmentation-tree consistency a "
       "multi-energy acquisition allows.", missing=_MISS + ", or no intensity is explained only at depth 2"),
    # ---- coherence across collision energies -------------------------------
    _s("cf_ce_depth_concord", "energy", "Concordance between collision energy and explanation depth: over all pairs of used single-energy spectra "
       "of the same adduct with different energies, the mean of sign(D_high - D_low), D = that spectrum's intensity-weighted mean smallest "
       "n_bonds over explained peaks.", "Spectra at 20 and 40 eV with D = 1.0 and 1.4 -> +1.0; D equal -> 0",
       "More energy means more consecutive cleavages. For the true structure D rises with energy; for a wrong one the matches are coincidences "
       "and D does not follow.", inputs=_IN_CE, norm="[-1, 1]",
       missing=_MISS + ", or no adduct has two single-energy spectra with different energies and explained peaks"),
    _s("cf_ce_low_d1", "energy", "cf_exp_int_d1 computed on the lowest-energy used single-energy spectrum only (ties: mean over them).",
       "Q3G example with collision energy 20 eV -> 1.0", "At the lowest energy almost everything observed is a first-generation fragment, so a "
       "single-event fragmenter is most trustworthy there.", inputs=_IN_CE, missing=_MISS + ", or no used spectrum has a single known energy"),
    _s("cf_ce_high_d2_gain", "energy", "cf_exp_int_d2 minus cf_exp_int_d1 on the highest-energy used single-energy spectrum, minus the same "
       "difference on the lowest-energy one.", "Gains of 0.05 at 20 eV and 0.30 at 60 eV -> 0.25",
       "For the true structure the need for a second event should grow with energy; a flat or negative value means depth 2 is filling in "
       "coincidences at every energy.", inputs=_IN_CE, norm="[-1, 1]",
       missing=_MISS + ", or fewer than two distinct single energies"),
    # ---- coherence across adducts and polarities ---------------------------
    _s("cf_add_pos_b2", "adduct", "cf_exp_int_b2 pooled over positive-mode spectra with a proton carrier only "
       "([M+H]+, [M+NH4]+, water-loss adducts).", "Q3G example ([M+H]+) -> 1.0", "Protonated spectra are the richest; kept apart so one polarity "
       "cannot hide the other in the pooled value.", missing=_MISS + ", or the molecule has no such spectrum"),
    _s("cf_add_neg_b2", "adduct", "cf_exp_int_b2 pooled over negative-mode spectra only.", "Q3G example has no negative spectrum -> NaN",
       "Negative-mode fragments form by different routes (charge on the acid site); a structure should explain them independently.",
       missing=_MISS + ", or the molecule has no negative-mode spectrum"),
    _s("cf_add_metal_b2", "adduct", "Share of considered intensity in [M+Na]+ and [M+K]+ spectra explained by fragments with at most two bonds cut that "
       "RETAIN the metal; pooled over those spectra.", "Sodiated Q3G with Y0+Na at 325.032 -> that peak counts",
       "Sodium stays where the oxygens can chelate it; the true structure explains sodiated spectra with metal-carrying fragments.",
       missing=_MISS + ", or the molecule has no [M+Na]+ or [M+K]+ spectrum"),
    _s("cf_add_min_class", "adduct", "Smallest cf_exp_int_b2 among the molecule's ion classes (proton-positive, metal-positive, negative), "
       "each pooled over its own spectra; needs at least two classes.", "Classes at 0.8 and 0.3 -> 0.3",
       "The same structure has to explain every adduct's spectrum; a candidate that fits only one ion type fits by accident.",
       missing=_MISS + ", or fewer than two ion classes are present"),
    _s("cf_add_cut_jaccard", "adduct", "Mean pairwise Jaccard index between the sets of depth-1 events observed (a piece matching a considered "
       "peak) in each ion class; needs at least two classes with an observed event.", "Event sets {glycosidic} in both polarities -> 1.0",
       "Labile bonds break whichever way the molecule is charged; agreement on WHICH bonds break across polarities is evidence the bonds exist.",
       missing=_MISS + ", or fewer than two ion classes have an observed event"),
    # ---- how many chances the candidate had --------------------------------
    _s("cf_opp_n_frag_d1", "opportunity", "log(1 + number of distinct depth-1 fragment masses of the candidate, rounded to 0.001 Da).",
       "Q3G: 62 events give 124 pieces with 66 distinct masses -> log(67) = 4.205", "More fragments mean more chance matches; lets the ranker discount coverage bought by sheer "
       "fragment count (flexible, many-ringed candidates).", inputs=("smiles",), preset="", norm="log count",
       missing="NaN when the SMILES does not parse or the candidate has more than 120 heavy atoms"),
    _s("cf_opp_n_frag_d2", "opportunity", "log(1 + number of depth-2 fragments generated, after the 20,000 cap).",
       "Q3G: 1,591 depth-2 fragments -> log(1592) = 7.373", "The size of the depth-2 search space; coverage at depth 2 means less when this is large.",
       inputs=("smiles",), preset="", norm="log count, at most 9.9",
       missing="NaN when the SMILES does not parse or the candidate has more than 120 heavy atoms"),
]


# --------------------------------------------------------------------------
# final statuses, from the sample diagnostics in measured.py (see REPORT.md)
# --------------------------------------------------------------------------
from dataclasses import replace  # noqa: E402

try:
    from features.f3_cf.measured import MEASURED  # noqa: E402
except ImportError:                      # measured.py is generated; the rows still load without it
    MEASURED = {}

COST_NOTE = ("Cost: the whole family takes 3.5 to 3.8 ms per pair on the sample over three runs on a shared machine "
             "(about 2.2 ms under 20 heavy atoms, 3 to 4 ms at 20-45, 7 ms above 45), fragmentation included.")
DROPPED = {
    "cf_exp_int_d2w": "Dropped: absolute Spearman 0.978 with cf_exp_int_d2 and a lower auc_isomer (0.801 against 0.814); "
                      "the extra water loss adds matches, not discrimination.",
    "cf_exp_idf_d1": "Dropped: trial variant of cf_exp_idf; Spearman 0.953 with cf_exp_int_d1 and the same auc_isomer (0.865).",
    "cf_top_unexpl_max": "Dropped in favour of cf_top_unexpl_b2, the same idea on the two-bond set, which separates better "
                         "(auc_isomer 0.174 against 0.205; lower is better for both).",
    "cf_exp_int_ee": "Dropped: Spearman 0.950 with cf_exp_int_b2 and the same auc_isomer (0.851 against 0.850). The "
                     "even-electron idea stays in cf_h_radical_share.",
}


def _final(spec: FeatureSpec) -> FeatureSpec:
    m = MEASURED.get(spec.name)
    if m is None:
        return spec
    facts = (f"Sample: coverage {100 * m['coverage']:.1f}%; auc_isomer {m['auc_isomer']:.3f} on {m['n_isomer']} molecules "
             f"({m['auc_isomer_np']:.3f} on {m['n_np']} natural-product queries, {m['auc_isomer_e180']:.3f} on {m['n_e180']} "
             f"Enveda-180 queries); auc against all decoys {m['auc_all']:.3f}; truth strictly best for {100 * m['top1']:.1f}% "
             f"of molecules.")
    if spec.name in DROPPED:
        return replace(spec, status="dropped", notes=DROPPED[spec.name] + " " + facts)
    return replace(spec, status="verified_local", notes=(spec.notes + " " if spec.notes else "") + facts + " " + COST_NOTE)


SPECS = [_final(s) for s in SPECS]
