# F3-cs report: candidate descriptors (`cs_`)

Written 2026-10-09 by the F3 agent; filed by the orchestrator from the agent's hand-back text, unedited apart from heading levels. All numbers come from `python -m features.f3_cs.diagnose_cs` on `data/fe_sample` (build seed 20261009): 10,134 unique candidate structures of 400 pseudo-molecules (200 enveda-np-examples, 200 enveda-180). Decoys are training structures within 10 ppm of the truth. The AUCs are within-molecule sanity numbers, not MRR@25.

## What was built

- `smarts.py`: 67 substructure definitions (43 seed ids, 24 added). Each has a plain-words definition, SMARTS with mapped anchor atoms, a positive molecule with its expected count and a negative molecule. Pure data.
- `compute.py`: `compute(cands, priors=None, names=None)` returns float32 indexed by `cand_key`.
  - `FEATURE_NAMES`: 109 returned columns.
  - `RANKER_FEATURES`: 70.
  - `INTERFACE_NAMES`: the 67 `cs_n_<id>` columns F4 reads.
  - Everything is computed on the stereo-stripped molecule. An unparseable SMILES gives a NaN row.
- `priors.py`: `PriorTables` built from training structures only (`python -m features.f3_cs.priors` builds the sample cache in 330 s). It holds scaffold, ring-system and formula counts, plus packed 1,024-bit Morgan fingerprints with a popcount-bounded nearest-neighbour search.
- `specs.py`: 111 rows. Statuses and notes are filled from `measured.py`, which `diagnose_cs.py` regenerates.
- `tests/test_cs.py`: 78 tests.

Counts are distinct anchor atoms, so symmetric matches never double count.

## Status counts

| Status | Rows |
| --- | ---: |
| `verified_local` (ranker) | 70 |
| `interface` | 39 |
| `dropped` | 2 |

Ranker features by group: substructure 29, formula 10, skeleton 12, ionisation 6, lability 5, score 4, prior 4.

Rule used for substructure counts: a count is a ranker feature when it is non-zero in at least 2% of sample candidates or 4% of the 400 sample truths, and is not a plain subset of another ranker count. `methyl_ester` and `n_acetyl` are demoted as subsets. Everything else is `interface`.

## Cost

- Without priors: 3.9 to 5.0 ms per candidate over two runs on a shared machine (`low`).
- With priors: 33.6 ms per candidate, almost all of it `cs_prior_max_tanimoto` (`med`).

## Diagnostics: ranker features

Columns: share of candidates non-zero (%), share of the 400 truths non-zero (%), within-molecule AUC against all decoys, AUC against same-formula decoys, share of molecules whose value changes under tautomer canonicalisation (%).

| Feature | Group | Cand % | Truth % | auc_all | auc_isomer | Taut % |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| cs_n_oh_aliphatic | substructure | 14.3 | 31.0 | 0.552 | 0.528 | 0.00 |
| cs_n_oh_phenol | substructure | 8.1 | 16.0 | 0.530 | 0.514 | 0.50 |
| cs_n_cooh | substructure | 15.2 | 13.2 | 0.474 | 0.472 | 0.00 |
| cs_n_ester | substructure | 5.7 | 10.8 | 0.501 | 0.485 | 0.00 |
| cs_n_lactone | substructure | 2.3 | 10.0 | 0.531 | 0.520 | 0.08 |
| cs_n_methoxy_aryl | substructure | 12.7 | 14.8 | 0.510 | 0.500 | 0.00 |
| cs_n_methoxy_alkyl | substructure | 4.1 | 5.5 | 0.505 | 0.501 | 0.00 |
| cs_n_amide | substructure | 61.3 | 42.8 | 0.458 | 0.484 | 1.42 |
| cs_n_amine_primary | substructure | 3.0 | 4.8 | 0.505 | 0.504 | 0.00 |
| cs_n_amine_secondary | substructure | 9.8 | 8.8 | 0.496 | 0.499 | 0.17 |
| cs_n_amine_tertiary | substructure | 21.7 | 17.5 | 0.490 | 0.503 | 0.00 |
| cs_n_n_methyl | substructure | 18.8 | 17.8 | 0.498 | 0.513 | 0.00 |
| cs_n_nitrile | substructure | 3.2 | 1.8 | 0.496 | 0.496 | 0.00 |
| cs_n_ketone | substructure | 6.3 | 16.0 | 0.524 | 0.505 | 0.50 |
| cs_n_sulfonyl | substructure | 10.6 | 6.8 | 0.489 | 0.502 | 0.00 |
| cs_n_thioether | substructure | 3.1 | 3.5 | 0.501 | 0.504 | 0.00 |
| cs_n_chloro | substructure | 8.3 | 7.8 | 0.498 | 0.500 | 0.00 |
| cs_n_bromo | substructure | 2.4 | 2.0 | 0.497 | 0.500 | 0.00 |
| cs_n_fluoro | substructure | 15.5 | 10.8 | 0.485 | 0.500 | 0.00 |
| cs_n_hexoside_o | substructure | 1.6 | 6.0 | 0.512 | 0.502 | 0.00 |
| cs_n_tert_butyl | substructure | 2.6 | 1.5 | 0.495 | 0.496 | 0.00 |
| cs_n_isopropyl | substructure | 6.9 | 6.2 | 0.496 | 0.499 | 0.08 |
| cs_n_amide_primary | substructure | 3.5 | 2.2 | 0.495 | 0.494 | 0.00 |
| cs_n_ethoxy | substructure | 2.8 | 2.5 | 0.501 | 0.502 | 0.00 |
| cs_n_n_arom | substructure | 59.5 | 45.5 | 0.470 | 0.503 | 0.50 |
| cs_n_indole | substructure | 2.2 | 4.0 | 0.505 | 0.506 | 0.08 |
| cs_n_catechol | substructure | 1.4 | 4.8 | 0.511 | 0.506 | 0.17 |
| cs_n_sugar_any | substructure | 2.4 | 9.0 | 0.521 | 0.506 | 0.00 |
| cs_n_piperidine | substructure | 15.7 | 15.0 | 0.500 | 0.507 | 0.00 |
| cs_f_n_c | formula | 100.0 | 100.0 | 0.501 | 0.500 | 0.00 |
| cs_f_n_h | formula | 100.0 | 100.0 | 0.519 | 0.500 | 0.00 |
| cs_f_n_n | formula | 90.4 | 73.2 | 0.458 | 0.500 | 0.00 |
| cs_f_n_o | formula | 98.5 | 98.5 | 0.544 | 0.500 | 0.00 |
| cs_f_n_s | formula | 22.5 | 16.2 | 0.483 | 0.500 | 0.00 |
| cs_f_rdbe | formula | 100.0 | 100.0 | 0.482 | 0.500 | 0.00 |
| cs_f_h_per_c | formula | 100.0 | 100.0 | 0.505 | 0.500 | 0.00 |
| cs_f_o_per_c | formula | 98.5 | 98.5 | 0.540 | 0.500 | 0.00 |
| cs_f_rel_mass_defect | formula | 100.0 | 100.0 | 0.493 | 0.500 | 0.00 |
| cs_f_iso_m2 | formula | 100.0 | 100.0 | 0.504 | 0.500 | 0.00 |
| cs_sk_n_rings | skeleton | 99.0 | 98.5 | 0.552 | 0.559 | 0.00 |
| cs_sk_n_arom_rings | skeleton | 94.7 | 85.2 | 0.477 | 0.492 | 0.83 |
| cs_sk_n_ring_systems | skeleton | 99.0 | 98.5 | 0.465 | 0.496 | 0.00 |
| cs_sk_largest_ring_system | skeleton | 99.0 | 98.5 | 0.574 | 0.547 | 0.00 |
| cs_sk_n_spiro | skeleton | 2.9 | 7.0 | 0.517 | 0.511 | 0.00 |
| cs_sk_n_bridgehead | skeleton | 1.9 | 5.5 | 0.504 | 0.505 | 0.00 |
| cs_sk_fsp3 | skeleton | 98.9 | 97.2 | 0.545 | 0.548 | 1.33 |
| cs_sk_n_rot | skeleton | 98.9 | 95.2 | 0.432 | 0.441 | 0.33 |
| cs_sk_n_stereo | skeleton | 59.3 | 68.0 | 0.581 | 0.558 | 1.08 |
| cs_sk_scaffold_frac | skeleton | 99.0 | 98.5 | 0.503 | 0.540 | 2.17 |
| cs_sk_max_ring_size | skeleton | 99.0 | 98.5 | 0.514 | 0.515 | 0.00 |
| cs_sk_n_cc_double | skeleton | 7.2 | 18.8 | 0.516 | 0.497 | 0.83 |
| cs_ion_n_basic_n | ionisation | 21.5 | 21.0 | 0.500 | 0.510 | 0.17 |
| cs_ion_pa_class | ionisation | 100.0 | 100.0 | 0.474 | 0.510 | 1.08 |
| cs_ion_acid_class | ionisation | 80.4 | 82.2 | 0.486 | 0.469 | 0.33 |
| cs_ion_zwitterion | ionisation | 3.1 | 3.2 | 0.496 | 0.501 | 0.00 |
| cs_ion_n_chelate | ionisation | 19.4 | 35.0 | 0.550 | 0.512 | 0.00 |
| cs_ion_n_hbd | ionisation | 80.3 | 82.2 | 0.528 | 0.504 | 1.33 |
| cs_lab_n_glycosidic | lability | 2.0 | 7.8 | 0.518 | 0.506 | 0.00 |
| cs_lab_n_activated | lability | 54.7 | 55.5 | 0.495 | 0.497 | 1.33 |
| cs_lab_n_hetero_cut | lability | 94.5 | 80.5 | 0.446 | 0.455 | 0.92 |
| cs_lab_rigid_frac | lability | 100.0 | 100.0 | 0.592 | 0.562 | 0.33 |
| cs_lab_cut_balance | lability | 100.0 | 99.8 | 0.430 | 0.450 | 0.67 |
| cs_sc_np_like | score | 100.0 | 100.0 | 0.605 | 0.578 | 6.67 |
| cs_sc_sa | score | 100.0 | 100.0 | 0.565 | 0.548 | 6.67 |
| cs_sc_tpsa | score | 100.0 | 100.0 | 0.513 | 0.496 | 3.00 |
| cs_sc_logp | score | 100.0 | 100.0 | 0.456 | 0.445 | 3.58 |
| cs_prior_scaffold_logn | prior | 65.0 | 72.8 | 0.545 | 0.519 | not measured |
| cs_prior_ringsys_logn | prior | 97.9 | 95.2 | 0.465 | 0.482 | not measured |
| cs_prior_formula_logn | prior | 96.1 | 92.2 | 0.511 | 0.500 | not measured |
| cs_prior_max_tanimoto | prior | 100.0 | 100.0 | 0.587 | 0.577 | not measured |

How to read it:

- As expected, no `cs_` column ranks isomers by itself. Formula columns are exactly 0.500 against same-formula decoys.
- The columns that move (NP-likeness, rigid fraction, stereocentres, ring counts, rotatable bonds, logP) say that the truths are more natural-product-like than the decoys. Half the truths are natural products while the mass-window decoys are mostly Enveda-180 screening compounds. That direction should hold against PubChem decoys, but the size of the effect is a property of this sample.
- No pair of returned columns reaches absolute Spearman 0.97.

## Interface columns (39)

Non-zero share of candidates / of truths, in %:

methyl_ester 2.3/3.8; acetyl_ester 0.7/2.0; n_acetyl 2.1/0.8; n_quaternary 0.1/0.2; nitro 0.3/0.8; aldehyde 0.3/0.8; sulfate 0.0/0.0; thiol 0.1/0.0; phosphate 0.2/0.5; iodo 0.1/0.2; hexoside_c 0.2/0.5; deoxyhexoside 0.4/1.8; pentoside 0.1/0.5; glucuronide 0.1/0.2; hexnac 0.0/0.0; malonyl_ester 0.0/0.0; caffeoyl_ester 0.1/0.5; coumaroyl_ester 0.1/0.2; feruloyl_ester 0.1/0.0; galloyl_ester 0.0/0.5; prenyl 0.4/1.5; methylenedioxy 0.9/1.5; n_dimethyl 1.5/1.5; n_trimethyl 0.1/0.2; s_methyl 0.5/0.0; guanidine 0.1/0.2; pentoside_n 0.1/0.5; phosphocholine 0.0/0.2; hydroxybenzyl 0.8/1.2; methoxybenzyl 1.5/1.2; flav_a57 0.6/2.5; tropane 0.1/0.8; thiq 1.1/1.8; adenine 0.3/1.0; guanine 0.1/0.8; quinic_acid 0.1/0.5; benzoyl 0.6/0.8; tigloyl_ester 0.1/0.0; `cs_ion_n_perm_pos` 0.2/0.2.

Columns that are zero or nearly zero on the sample (sulfate, hexnac, malonyl_ester, feruloyl_ester, phosphocholine, tigloyl_ester) are verified only by their positive and negative test molecules, not by sample data.

## Tautomer stability

Method: for the 400 truths plus 800 random candidates (seed 1), compute every non-prior column on the stored SMILES and on the metric's canonical tautomer, and count molecules whose value differs.

- 80 of the 1,200 molecules (6.7%) are stored in a form other than the canonical tautomer.
- 77 of 107 columns never changed.
- Changed, as a share of all 1,200 molecules:
  - `cs_sc_np_like`, `cs_sc_sa` 6.67% (every changed tautomer moves these continuous scores; mean shift 0.20 and 0.18)
  - `cs_sc_logp` 3.58%, `cs_sc_tpsa` 3.00%, `cs_sk_scaffold_frac` 2.17%
  - `cs_n_amide` 1.42% (lactam and lactim forms)
  - `cs_sk_fsp3`, `cs_ion_n_hbd`, `cs_lab_n_activated` 1.33%
  - `cs_sk_n_stereo`, `cs_ion_pa_class` 1.08%
  - `cs_lab_n_hetero_cut` 0.92%, `cs_sk_n_arom_rings`, `cs_sk_n_cc_double` 0.83%, `cs_lab_cut_balance` 0.67%
  - `cs_n_ketone`, `cs_n_n_arom`, `cs_n_oh_phenol` 0.50%
  - `cs_ion_acid_class`, `cs_lab_rigid_frac`, `cs_sk_n_rot` 0.33%
  - `cs_n_catechol`, `cs_ion_n_basic_n`, `cs_n_amine_secondary` 0.17%
  - `cs_n_indole`, `cs_n_prenyl`, `cs_n_isopropyl`, `cs_n_guanidine`, `cs_n_lactone`, `cs_n_benzoyl` about 0.1%
- Design choices that kept counts stable: ketone and aldehyde include their enol forms; phenol excludes hydroxyls next to a ring heteroatom (lactim forms); guanidine is defined on the carbon; the zwitterion flag does not depend on drawn charges.
- Not done: enumerating all tautomers. The comparison above is against the one form the metric uses, which is the practical case.

## Priors (4 of the 8 allowed)

- Columns: `cs_prior_scaffold_logn`, `cs_prior_ringsys_logn`, `cs_prior_formula_logn`, `cs_prior_max_tanimoto`. All carry `prior=True, needs_library=True, leakage="oof"`.
- Leave-one-structure-out: the candidate's own training row is found by the first InChIKey block of the stereo-stripped molecule and removed from every count and from the neighbour search. On 500 sampled candidates the stored `inchikey14` equalled the recomputed block for all 500, and all 500 were found in the table.
- Known gap: a tautomer of the candidate stored under a different InChIKey is not removed (1.7% of sample candidates have a stored key that differs from the metric key).
- They read training structures only, never spectra. On the sample every candidate is a training structure, so the sample cannot show how these behave for candidates outside training. Ablate them separately.

## Tried and dropped

- `cs_f_golden_viol` (Seven Golden Rules violation count): constant 0 on all 10,134 candidates, so nothing could be verified. Its limits were written from memory and not re-read; the fetch of the paper failed.
- `cs_f_iso_m1`: Spearman 0.980 with `cs_f_n_c`. F4 can call `chem.isotope_ratios`.
- Planned but never built, to stay under the ceiling: halogen count, N/C ratio, ring-fusion atom count, aromatic atom fraction, net charge, longest chain, Bertz complexity, a separate allylic count (merged into `cs_lab_n_activated`).

## Things other families should know

- `ester` is the acyclic ester only; `lactone` is the ring ester. Sum them for any ester.
- `cs_n_amine_*` include aryl amines. For basicity read `cs_ion_n_basic_n`.
- The typed sugar counts need the anomeric oxygen bonded to carbon; a free reducing sugar counts only in `sugar_any`.
- Acyl esters (caffeoyl, coumaroyl, feruloyl, galloyl) need free ring hydroxyls and an ester link.
- Quercetin 3-O-glucoside has four phenolic hydroxyls (the 3-OH carries the sugar) and four aliphatic ones. The orchestrator's brief said five; the test asserts four.

## Sources and licences

- RDKit 2026.03.3, BSD-3-Clause, including Contrib NP_Score (Ertl, Roggo and Schuffenhauer 2008) and SA_Score (Ertl and Schuffenhauer 2009).
- Kind and Fiehn 2007 for ratio ranges (from memory; the feature built on its limits is dropped).
- Bemis and Murcko 1996 for scaffolds.
- Hunter and Lias 1998 for the ordering of site classes by gas-phase basicity (ordering only, no values taken).
- MAGMa (Ridder et al. 2012) for the cheap-bond classes in `cs_lab_n_hetero_cut`.
- All SMARTS are the agent's own.

## Open questions

- Whether `hexoside_o`, `catechol` and `bromo` should count as ranker features. They pass the rule narrowly and put the family exactly at 70.
- F4 asked for amine counts without anilines. Orchestrator ruling, 2026-10-09: the published definition stands (anilines included); F4 reads `cs_ion_n_basic_n` for basicity.
- F2 may add more ions; each needs a matching id.
- The priors' behaviour on candidates outside training is untested here.

## Addendum 2026-10-11: sourcing and chemistry validation

Written by the orchestrator from the loose-ends agent's working notes and tables; the agent was cut off before it wrote this section. The full sourcing and chemistry tables are in [../LOOSE_ENDS.md](../LOOSE_ENDS.md). No `cs_` value changed: the 68 `cs_` ranker columns that existed before and after are bit-identical in the rebuilt sample matrices of both regimes.

**Ledger change.** `cs_f_rel_mass_defect` was dropped by the cross-family audit on 2026-10-09 (absolute Spearman 1.000 with F1's `qa_prec_rmd_ppm` on the pair grid). `cs_` has 69 ranker features.

**SMARTS read on real matches.** The agent ran every pattern on all 275,810 training structures and read about 200 matched structures over 37 ids. No pattern contradicted its definition. Counts are in `validation_census.csv` and each `cs_n_` note now carries its census sentence. Against looser yardstick patterns: sulfate 258 (262 loose; the 4 extra are adenosine phosphosulfates and cyclic sulfate diesters, correctly excluded), hexnac 638 (642), malonyl_ester 77 (81), feruloyl_ester 73 (251; the loose pattern also takes dimethoxycinnamoyl, amides and the free acid), caffeoyl_ester 98 (130), galloyl_ester 102 (119), glucuronide 462 (481), hexoside_c 150 (164), tropane 91 (419; nortropanes are excluded by design, and the tropane ion's recall is 0.82 on this definition against 0.36 on the loose one), phosphocholine 1,450, tigloyl_ester 241 (246), prenyl 984, phosphate 4,942.

**Three design limits, recorded and left alone.** `hexoside_c` needs an aromatic anchor (14 training structures left out). `glucuronide` is O-linked only; N-glucuronides count in `sugar_any`. `prenyl` has no S-prenyl form (5 structures).

**How rare the rare groups are on timsTOF.** Training holds no timsTOF spectrum under a test adduct for any sulfate, N-acetylhexosamine, malonyl, feruloyl or tigloyl ester, and one to four structures for most other rare groups. The counts for those groups are therefore verified by test molecules and by reading matches, not by timsTOF spectra.

**A gap for a later pass.** F2's formaldehyde loss tracks a primary alcohol (CH2OH), and F3 has no id for it. F4's map keeps the entry at the floor weight until one exists.

**Sources.** Kind and Fiehn 2007: the limits were re-read and are right; the dropped feature's note is corrected (the silicon ratio and Senior's second condition are not coded). Hunter and Lias 1998 was not opened; only the textbook order of site classes is used. MAGMa's bond classes were verified in its code (`pars.py`, Apache-2.0).
