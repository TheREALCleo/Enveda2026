# Loose ends: sourcing and chemistry validation

Work done on 2026-10-09 and 2026-10-10 by one agent after the five-family build, to close two gaps the family reports named themselves: sources that were cited without being opened, and chemistry the 400-molecule sample could not validate. Sections 1 to 3 below are the agent's own text, unedited. The agent was cut off by the session limit while writing its hand-back, after all code, tests and tables were finished; the orchestrator filed this from the agent's saved report parts on 2026-10-11.

**Orchestrator decisions on 2026-10-11, which change two numbers in section 1.**

- The agent extended F2's status rule with a "carrier clause" that promoted 11 detectors from interface to ranker, and left the choice to the orchestrator. The promotion is switched off (`CARRIER_CLAUSE_PROMOTES = False` in `features/f2_qc/specs.py`). On the sample the 11 fire for 8 to 27 molecules each with 0 to 2 true positives, their carrier evidence is from other instruments, and the candidate-side counts they would have to interact with are interface columns. They keep working through F4's agreement scores, now with measured weights. The ledger therefore stands at **426 ranker features and 87 interface-only columns**, not 437 and 76.
- Everything else in the agent's work is accepted as is: the corrected source fields, the four new interface ions, the revised evidence map with measured weights, the electron-mass switch for the two fragmentation error features, and keeping the 10 ppm tolerance.

The per-family consequences are in an addendum at the end of each family report.



## 1. Summary

**State.** Tests: 315 passed (305 before; 10 added). Ledger check: exit 0. Ranker features 437 (was 426; ceiling 500), interface 76 (83), dropped 114, ledger rows 627 (623). [Orchestrator: after the decision above, 426 ranker features and 87 interface columns.]

**Sourcing.** 55 sources are in the table; 53 were opened at their origin. Two citations were wrong: Sugimura et al. is Eur J Mass Spectrom 2015, 21(5):725-731, not "21:91", and Costalunga et al. is Anal Chim Acta 2022, 1204:339402, not "2024, Anal Bioanal Chem". Seventeen attributions were wrong or imprecise and are numbered in the table. The worst: the 1.6 Da precursor guard is not in Li 2021; Flash entropy search does no binning; matchms breaks ties the opposite way to what F5 said; MS2Query has no margin feature; the hydrogen-shift range is MAGMa's, not MetFrag's; thread 746954 is a Kaggle staff post, not the hosts. One participant claim is no longer on its page. Twenty-six sources were read as abstracts or bibliographic records only, so their content is unverified.

**Licences.** Nothing incompatible is used. ModiFinder is academic-only (no code taken), MetFrag is LGPL (three published constants), the TIMS-Bench text is CC BY-NC-ND (two thresholds). Three items trace to NIST-related work without being NIST data; flags follow the table.

**Chemistry.** Training holds no timsTOF carrier of sulfate, N-acetylhexosamine, malonyl, feruloyl or tigloyl esters and one to four of most other rare groups. Validation ran on other high-resolution instruments (6,721 pseudo-molecules, 42,169 spectra, seed 20261010). Every named detector fires more for carriers than for controls (lift 5.5 to 289); none was demoted or dropped. Eleven F2 detectors moved from interface to ranker under a carrier clause I added to `_stands_alone`. That is an extension of the rule and yours to accept or revert. Four hydroxycinnamoyl ions were added as interface columns; they show no signal on the sample. `qc_ion_hso4` on sulfur-free structures is bisulfate background in non-timsTOF records. F4's map membership was revised and its weights measured: `pm_ev_agree_share` 0.665 to 0.676, `pm_ev_agree_total` 0.648 to 0.648, `pm_ev_conflict_total` 0.391 to 0.365 (auc_isomer; lower is better for the last).

**Small fixes.** The electron-mass switch reaches `cf_err_ppm_abs` (auc_isomer 0.396 to 0.377, lower is better) and `cf_err_ppm_sd`. At 8 ppm F2 loses fires with no gain in precision, cf is flat and pm gains at most 0.011, so 10 ppm stays.

**End to end.** Of 426 columns present before and after, 404 are bit-identical in both regimes. The 22 that moved are the two cf error columns and 20 `pm_ev_` columns. No feature is dead, constant or infinite.

**Deviations and limits.**

- My first rebuild ran both regimes at once, against the one-process rule. A sequential rerun on the final tree reproduced it cell for cell.
- The map revision removed members from 18 existing entries of `vocab.EVIDENCE_TO_SUBSTRUCTURE`; id vocabularies were only appended to.
- On the sample's natural products the promoted detectors fire for 3% to 12% of molecules without the group, so carrier-table lifts overstate precision there.
- timsTOF behaviour of the rare chemistries is untested.
- F4's weights are label-derived constants.

## 2. Sourcing table

How to read it. Dates are 2026. "Record" means the Europe PMC or Crossref entry (title, authors, journal, pages, abstract where there is one). Web pages were read through the fetch tool, which returns a small model's reading of the page and truncates long papers at about 100,000 characters; I asked it for exact passages, but "verified" means the stated passage was found, not that I read the whole text. Exceptions read directly: the five Kaggle threads and one notebook (browser pane, own tab, signed out), the two Enveda-180 calibration files (matching lines printed from the raw files) and the RDKit files in the installed wheel. Bracketed numbers [1] to [17] count the wrong or imprecise attributions; C1 and C2 are the wrong citations. All are corrected in `source` fields, rationales or comments unless the row says "report only".

| # | Source | Opened at | Read | Depth | Licence | Verdict on each claim |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Li et al. 2021, Nat Methods 18:1524 | pmc.ncbi.nlm.nih.gov/articles/PMC11492813/ | 10-09, 10-10 | full text (author manuscript) | article; no reuse licence on the page | Entropy similarity (Eq. 2), weighting I^(0.25 + 0.25 S) for S < 3 (Eq. 3), 1% floor, spectral entropy (Eq. 1, used by F1): verified. Precursor removal at 1.6 Da: WRONG [1], not in this paper. "About 15% wrong at 0.9 because of isomers": IMPRECISE [12]; the paper reports about 15% false discoveries at 0.9 for spectra with entropy above 1 on its NIST20 benchmark with exact-structure matching, and under 10% once one-bond isomers count. |
| 2 | Li and Fiehn 2023, Nat Methods 20:1475 (Flash entropy search) | pmc.ncbi.nlm.nih.gov/articles/PMC11511675/ | 10-09 | full text (author manuscript) | code Apache-2.0 | Open, neutral-loss and hybrid search: verified. "Binning for speed": WRONG [2]; the paper says the method needs no binning. The 1.6 Da window is here; the authors say they took it from the NIST MS Search 3.0 settings. |
| 3 | ms_entropy | github.com/YuanyueLi/MSEntropy; msentropy.readthedocs.io/en/latest/entropy_search_basic_usage.html | 10-09 | README, two documentation pages | Apache-2.0 | Cleaning defaults (noise 0.01, merge 0.05 Da) and precursor removal at 1.6 Da: verified. |
| 4 | matchms | github.com/matchms/matchms; CosineGreedy API page; raw `ModifiedCosineGreedy.py` and `spectrum_similarity_functions.py` | 10-09, 10-10 | README, one API page, two source files | Apache-2.0 | Greedy assignment: verified. Square-root cosine attributed to matchms: IMPRECISE [3]; its defaults are intensity power 1, m/z power 0, tolerance 0.1. "A tie goes to the direct pair, as matchms does": WRONG [4]; matchms sorts with a reversed stable sort, so an exact tie goes to the shifted pair. F5's rule is its own; no value changes. The old ModifiedCosine API page is gone (class renamed). |
| 5 | Watrous et al. 2012, PNAS 109(26):E1743 | Europe PMC full text, PMC3387089 | 10-10 | full text (first 100k of 115k characters) | free in PMC | Modified cosine, square-root intensities, edges at cosine 0.7 with 6 matched peaks: verified. |
| 6 | MS2Query, de Jonge et al. 2023, Nat Commun 14:1752 | pmc.ncbi.nlm.nih.gov/articles/PMC10060387/; github.com/iomega/ms2query | 10-09 | full text (first 100k of 106k), README | CC BY 4.0; code Apache-2.0 | "Idea of hit-reliability features": IMPRECISE [5]. Its five inputs hold no margin or competitor score; `pl_hit_margin` and `pl_hit_best_other` are F5's own. |
| 7 | TIMS-Bench, Rajkumar et al. 2026, bioRxiv 10.64898/2026.05.23.724673 | biorxiv.org/content/10.64898/2026.05.23.724673v1.full; github.com/enveda/tims-bench | 10-09 | full text (first 100k of 127k), README | text CC BY-NC-ND 4.0; code Apache-2.0 | Similarity 0.7 and at least 3 matched fragments: verified in the Methods (the README has neither). Its libraries include NIST23; not touched. It removes fragments at or below 10 counts. |
| 8 | Scheubert et al. 2017, Nat Commun 8:1494 | pmc.ncbi.nlm.nih.gov/articles/PMC5684233/ | 10-09 | full text | CC BY 4.0 | "Empirical null": IMPRECISE [6]; the paper uses decoy libraries and a mixture model. "Threshold depends on the search space": WRONG [7]; it shows that thresholds differ between projects. GNPS default of cosine 0.7 and 6 matched ions: verified. |
| 9 | ModiFinder, Shahneh et al. 2024, J Am Soc Mass Spectrom 35(11):2564-2578 | github.com/Wang-Bioinformatics-Lab/ModiFinder_base | 10-09 | README and licence | academic and non-profit use only: INCOMPATIBLE | "Academic-only; not used": verified. Idea only; no code taken. |
| 10 | Stein and Scott 1994, J Am Soc Mass Spectrom 5(9):859-866 | Europe PMC record, PMID 24222034 | 10-09 | abstract only | paywalled | Square-root intensity scaling: verified from the abstract. "The classic NIST/MassBank weighting uses that": IMPRECISE [10]; the paper's best mass power is 2 to 3, F5 uses 1. Its exponents were not taken. |
| 11 | "NIST reverse-match idea" (`pl_own_revcos_max`) | no single origin | - | nothing to open | - | Wording implied a NIST dependency: reworded [11]. A published scoring idea; no NIST data, software or constant is used. |
| 12 | prvsiyan, Kaggle notebook "Analog Propagation - CASMI 2026 baseline", version 33 | kaggle.com/code/prvsiyan/analog-propagation-casmi-2026-baseline | 10-10 | notebook page and body, searched for the scoring rule | Apache 2.0 | Similarity cubed times Tanimoto over analogs within 200 Da: verified. Rebuilt; no code copied. |
| 13 | Kaggle thread 742087 (participant) | kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742087 | 10-10 | full thread | forum post | "6.9% of non-Enveda rows": WRONG [13]; the post counts 174,977 of 2,532,125 rows, which is nearly the whole file. Not reproduced here. |
| 14 | Kaggle thread 744893 (participant) | .../discussion/744893 | 10-10 | full thread | forum post | "No hidden-test molecule is in Enveda-180": NOT FOUND. The page lists three probes without results and two comments are deleted. The claim rests on the research notes of 10-08. |
| 15 | dmitriigluzdov notebook (57,642 byte-identical spectra) | not opened | - | could not verify | - | Participant count quoted through the research notes: unverified. |
| 16 | Boecker and Duehrkop 2016, J Cheminform 8:5 | pmc.ncbi.nlm.nih.gov/articles/PMC4736045/ | 10-09 | full text (first 100k of 152k: through Methods, Tables 2 and 3) | CC BY 4.0 | Eight allowed radical losses, implausible losses, carbon-only and nitrogen-only penalty, 10 ppm with an absolute value below 200 Da, fragment RDBE prior: verified. All 15 losses F2 attributes to it are in Table 3: verified. The group each loss indicates is not from the paper. |
| 17 | Kind and Fiehn 2007, BMC Bioinformatics 8:105 | Europe PMC full text, PMC1851972 | 10-09 | full text (first 100k of 149k) | CC BY 2.0 | Ratio limits and element-count table: verified. F3 wrote them from memory and got them right (Si/C and Senior's second condition are not coded; the feature is dropped). F2's formula limits: verified. |
| 18 | MIST, Goldman et al. 2023 | github.com/samgoldman97/mist | 10-09 | README | MIT | Licence verified. The sub-formula method as F4 describes it is not in the README: UNVERIFIED. Its public data include NIST spectra; none used. |
| 19 | msbuddy | github.com/Philipbear/msbuddy | 10-09 | README | Apache-2.0 | Licence verified; nothing adopted. |
| 20 | Cech and Enke 2001, Mass Spectrom Rev 20(6):362-387 | Europe PMC record | 10-09 | abstract only | paywalled | Exists as cited. The rules in the `pm_ad_` rows were not checked against the text. |
| 21 | Sugimura et al. 2015 | Europe PMC record, PMID 26579928 | 10-09 | abstract only | paywalled | CITATION WRONG (C1): "Eur J Mass Spectrom 21:91" is 2015, 21(5):725-731, doi 10.1255/ejms.1389. The nitrogen-oxygen rule is in the abstract. |
| 22 | Costalunga et al. 2022 | Europe PMC record, PMID 35397906; research.uni-luebeck.de publication page | 10-09 | abstract only | paywalled | CITATION WRONG (C2): "2024, Anal Bioanal Chem" is Analytica Chimica Acta 2022, 1204:339402, doi 10.1016/j.aca.2021.339402. |
| 23 | Cai and Cole 2002, Anal Chem 74(5):985-991 | Europe PMC record | 10-09 | abstract only | paywalled | Exists; the abstract agrees with the anion-adduct rule. |
| 24 | Demarque et al. 2016, Nat Prod Rep 33(3):432-455 | Europe PMC record | 10-09 | abstract only | paywalled | Exists. No rule verified. |
| 25 | Levsen et al. 2007, J Mass Spectrom 42(8):1024-1044 | Europe PMC record | 10-09 | abstract only | paywalled | Exists. No rule verified. |
| 26 | Domon and Costello 1988, Glycoconj J 5(4):397-409 | Crossref record | 10-10 | record only | paywalled | Exists. Nomenclature not read. |
| 27 | Cuyckens and Claeys 2004, J Mass Spectrom 39(1):1-15 | Europe PMC record | 10-09 | abstract only | paywalled | Exists. Ion assignments (F2, F4) NOT verified at the source. |
| 28 | Clifford et al. 2003, J Agric Food Chem 51(10):2900-2911 | Europe PMC record | 10-09 | abstract only | paywalled | Exists. No rule verified. |
| 29 | Fabre et al. 2001, J Am Soc Mass Spectrom 12(6):707-715 | Europe PMC record | 10-09 | abstract only | paywalled | Exists. Its C3O2 loss was tested on carriers and rejected (recall 0.08). |
| 30 | Niessen and Correa 2017, Wiley, doi 10.1002/9781119294269 | Crossref record | 10-09 | record only | commercial book | Exists. Not read. |
| 31 | MAGMa code | github.com/NLeSC/MAGMa; raw `pars.py`, `fragmentation_py.py` | 10-09, 10-10 | README, two source files | Apache-2.0 | Bond weights 1, 2, 3, 3, doubled for carbon-carbon bonds, missing-fragment penalty 10: verified. Hydrogen offsets within plus or minus the number of broken bonds: verified in code. |
| 32 | Ridder et al. 2012, Rapid Commun Mass Spectrom 26(20):2461-2471 | Europe PMC record | 10-09 | abstract only | paywalled | Exists. Text not read. |
| 33 | Ruttkies et al. 2016, J Cheminform 8:3 (MetFrag relaunched) | pmc.ncbi.nlm.nih.gov/articles/PMC4732001/ | 10-09 | full text (first 100k of 115k) | CC BY 4.0; MetFrag software LGPL 2.1 or later | Exponents 1.84, 0.59, 0.47 and tree depth 2: verified, and they are from this paper. "Hydrogen-shift ranges from MetFrag": NOT FOUND [8]; attribution removed. |
| 34 | Wolf et al. 2010, BMC Bioinformatics 11:148 | Europe PMC record, PMC2853470 | 10-09 | abstract only | CC BY | Exists. |
| 35 | FIORA, Nowatzky et al. 2025, Nat Commun 16:2298 | Europe PMC record, PMC11889238; github.com/BAMeScience/fiora | 10-09 | abstract, README | CC BY; code MIT | Citation and licence verified. What F3 took from the paper's text was not re-read. |
| 36 | ms-pred | github.com/coleygroup/ms-pred; raw LICENSE; raw `src/ms_pred/magma/fragmentation.py` | 10-09, 10-10 | README, licence, one source file | MIT, copyright 2023 Samuel Goldman | Bit-mask fragments and hydrogen shifts within plus or minus the maximum number of broken bonds: verified. |
| 37 | Karni and Mandelbaum 1980, Org Mass Spectrom 15(2):53-64 | Crossref record | 10-09 | record only | paywalled | Exists (cited by a dropped feature). |
| 38 | Hunter and Lias 1998, J Phys Chem Ref Data 27(3):413-656 | Crossref record | 10-09 | record only | published for NIST | "Ordered as tabulated by": IMPRECISE [16]; never opened. Only the textbook order of site classes is used, no value. |
| 39 | Kaggle thread 743254 (participant post and participant comments) | .../discussion/743254 | 10-10 | full thread | forum post | Same-formula wrong winners about 98% of the time: verified as stated. A commenter's ablation on a 241-molecule panel (down-weighting 2-bond cleavages +0.030 MRR, bond propensity weights -0.002, allowing 3-bond cleavages -0.031): verified as stated. "Third-generation finding": IMPRECISE [15]; the test was 3-bond cleavages. The same commenter then measured the combined gain 2.8 times smaller on held-out panels. |
| 40 | Bemis and Murcko 1996, J Med Chem 39(15):2887-2893 | Crossref record | 10-10 | record only | paywalled | Exists as cited. |
| 41 | Ertl, Roggo and Schuffenhauer 2008, J Chem Inf Model 48(1):68-74 | Crossref record | 10-10 | record only | paywalled | Exists as cited. |
| 42 | Ertl and Schuffenhauer 2009, J Cheminform 1:8 | Europe PMC record, PMC3225829 | 10-10 | record only | CC BY | Exists as cited. |
| 43 | Ertl, Rohde and Selzer 2000, J Med Chem 43(20):3714-3717 | Crossref record | 10-10 | record only | paywalled | Exists as cited. |
| 44 | RDKit Contrib NP_Score and SA_Score | raw GitHub files; the installed 2026.03.3 wheel | 10-10 | file headers and licence blocks | BSD-3-Clause (wheel metadata; Novartis copyright in each file) | "BSD-3-Clause, including Contrib": verified. The NP model's header says it was trained on openly available data only (about 50,000 natural products, about 1 million ZINC molecules). |
| 45 | Du et al. 2024, Molecules 29(13):2953 | pmc.ncbi.nlm.nih.gov/articles/PMC11243344/ | 10-09 | full text | CC BY 4.0 | Losses of 120 and 90 Da from C-glycosides: verified, in positive mode. The formulas and the X-type labels are not in the paper; the source field now says so and names the authors. |
| 46 | MS2LDA and MotifDB (van der Hooft et al. 2016 and 2017; Rogers et al. 2019) | Europe PMC records; ms2lda.org/motifdb returned 503 | 10-09 | abstracts only; site could not be opened | - | Idea only (co-occurring fragments and losses). No motif set was downloaded or used. |
| 47 | MS-DIAL and MS-FINDER (MsdialWorkbench) | raw README | 10-10 | README | source LGPL v3; assemblies CC BY 4.0 | F2's licence statement: verified. No list copied. |
| 48 | MassQL | GitHub licence record of mwang87/MassQueryLanguage | 10-10 | licence record | MIT | "The page states no licence": IMPRECISE [17] (report only); the repository is MIT. Nothing adopted. |
| 49 | Kaggle thread 743395 (participant; reply by a host) | .../discussion/743395 | 10-10 | full thread | forum post | Participant report of the electron-mass offset (fragments 0.49 mDa higher in [M+H]+ than in [M-H]-; neutral sodium mass in the calibrant list): verified as stated. The host replied that the team was tracking down which test spectra were processed with that version. |
| 50 | Kaggle thread 746954 | .../discussion/746954 | 10-10 | full thread (one sentence, no comments) | forum post | "The hosts say the rerun test was corrected": IMPRECISE [14]. The author carries the Kaggle Staff badge, and the post says the rerun test data were updated to fix an electron-mass error "in some of peak mass". F1 had this right. |
| 51 | enveda-180 code | github.com/enveda/enveda-180; raw `extract.py`, `ms_prepper/calibration.py`, `ms_prepper/pipeline.py`, LICENSE | 10-09, 10-10 | README, three source files | MIT | Merged spectrum is intensity summed over energies, then centroided; precursor is the mean: verified. Positive calibrants use the neutral sodium mass 22.989769 (lines 14 and 45): verified. One m/z calibrator goes to MS1 signals, MS2 fragments and precursor values (lines 271 to 296): verified. |
| 52 | Memboeuf et al. 2010, Anal Chem 82(6):2294-2302 | Europe PMC record | 10-09 | abstract only | paywalled | "Characteristic collision energy linear in precursor mass": IMPRECISE [9]; shown for PEG, PTHF and peptides up to 4.5 kDa, not for small molecules. |
| 53 | Kertesz et al. 2009, J Am Soc Mass Spectrom 20(9):1759-1767 | Europe PMC record | 10-09 | abstract only | paywalled | The CE50 paper F1 could not locate exists. Abstract: CE50 separates isomers and is orthogonal to mass. Now cited. |
| 54 | Kendrick 1963, Anal Chem 35(13):2146-2154 | Crossref record | 10-10 | record only | paywalled | Exists as cited. |
| 55 | Sleno 2012, J Mass Spectrom 47(2):226-236 | Europe PMC record | 10-09 | abstract only | paywalled | Exists as cited. |

### Licence flags for the owner

Incompatible or restrictive licences, none of which is used as code or data:

- **ModiFinder: academic and non-profit use only.** Two F5 features cite it for an idea. No code was read or taken. Keep it that way.
- **MetFrag: LGPL 2.1 or later.** `cf_sc_metfrag` and `cf_sc_metfrag_d1` use three published exponents and no code.
- **MsdialWorkbench: LGPL v3.** Nothing copied.
- **TIMS-Bench preprint text: CC BY-NC-ND.** F5 uses two thresholds from it (0.7 and 3 matched fragments), which are facts. Its code is Apache-2.0 and unused.

NIST-related, none of which is NIST data or a model trained on it. The hosts forbid NIST-derived data and models, so the owner should decide whether these published constants are acceptable:

- **F5's 1.6 Da precursor guard.** The value comes from ms_entropy and Li and Fiehn 2023, who say they took it from the NIST MS Search 3.0 software settings. It is one constant. F3-cf uses 0.5 Da for the same purpose, so a value chosen on the sample is an easy replacement.
- **Weighted entropy similarity (0.25 + 0.25 S below S = 3).** A published formula whose constants were chosen on a benchmark that included NIST20. The hosts' own TIMS-Bench uses the same similarity. Unweighted variants exist in F5 as dropped columns.
- **A rationale in F5 quotes a statistic** (about 15% false discoveries at 0.9) that Li 2021 measured on NIST20. Text only.
- Stein and Scott's exponents were tuned on a NIST library and are not used. Hunter and Lias 1998 is a NIST evaluation; only the textbook order of site classes is used. MIST's public data and TIMS-Bench's library contain NIST spectra; neither was downloaded.

Compatible, worth knowing: `cs_sc_np_like` reads a pretrained fragment model that ships inside the RDKit wheel (BSD-3-Clause, trained on open data per its header), so the wheel bundled for Kaggle must include `rdkit/Contrib`.

## 3. Chemistry table

Set and estimator. F3's SMARTS were run on all 275,810 training structures (none unparseable). "Carriers" counts structures; "timsTOF" counts those with a timsTOF spectrum under one of the ten test adducts. The detector numbers come from a case-control set drawn in one bounded pass over `train.parquet` (seed 20261010): 6,721 pseudo-molecules and 42,169 spectra, 157 to 1,159 Da, at most 16 spectra each. A pseudo-molecule is one structure seen through one source library and one instrument class: timsTOF (2,182, of which 1,937 enveda-180 and 245 enveda-np-examples) or another high-resolution instrument (4,539, from pluskal_ms2, gnps, spectraverse, massbank, riken, mona and msdial). Each class has 1,200 random controls and up to 150 carriers per named group.

Each cell reads "carriers firing / carriers where the detector was observable; controls firing / random controls without the group". Recall is the first ratio. Base is the share of carriers among training structures of that class. Precision is Bayes at that base rate, and lift is precision over base. With fewer than 10 carriers no precision is given. "Fires" is strength above 0. Status: R = ranker before, R+ = promoted now, I = interface, I+ = new interface column. Full table: `features/f2_qc/validation_carriers.csv`.

| Group (F3 id) | Carriers | timsTOF | Detector | Status | timsTOF | Other instruments | Base | Precision | Lift |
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

Base, precision and lift in the last three columns are for the other instruments. On timsTOF, where 10 or more carriers exist: tropane ion lift 23.1 (base 0.012%, precision 0.003); `qc_nl_c5h8` 57.2 (0.032%, 0.018); `qc_nl_c4h8` 15.0 (2.8%, 0.422); `qc_nl_deoxyhexose` 64.4, `qc_ion_dhex_oxonium` 21.3, `qc_ion_dhex_oxonium_h2o` 25.2 (0.006%; 0.004, 0.001, 0.001); `qc_nl_hexose` 76.2 (0.016%, 0.012); `qc_ion_hex_oxonium` 38.0 (0.016%, 0.006). The timsTOF base rates are tiny because Enveda-180 holds almost no natural products.

Four things the table does not say:

1. **The timsTOF sugar carriers are mostly the sample's own molecules** (24 of the 28 O-hexosides, 7 of the 10 deoxyhexosides). Independent timsTOF evidence exists for tropane (22 carriers, 3 in the sample), prenyl (57, 6) and benzoyl (63, 3).
2. **Other instruments are a stand-in, and a conservative one where it can be checked.** In the 57 detector and group pairs with 10 or more carriers in both classes, timsTOF recall is higher in 42 and lower in 15 (median 0.42 against 0.28). Controls fire less often on timsTOF in 83 of 100 pairs and more often in 15 (median 0.8% against 1.5%).
3. **Lift against random training structures is not precision on natural products.** On the sample, molecules without the group fire a mapped detector in 4.80% of molecule-detector pairs among the 200 natural products and in 2.01% among the 200 Enveda-180 molecules (657 of 13,682 and 277 of 13,765; `features/f2_qc/validation_sample_sources.csv`). For the 11 promoted detectors the natural-product rate is 2.8% to 12.1%, which puts their likelihood ratios at 4.9 to 31 instead of the lifts of 16 to 57 above.
4. **`qc_ion_hso4` without sulfur.** Among sulfur-free pseudo-molecules with a negative spectrum it fires for 75 of 185 'ESI-QFT' records (MoNA and RIKEN), 20 of 934 Orbitrap, 10 of 186 LC-ESI-QTOF, 5 of 165 qtof, 4 of 48 'orbitrap' and 0 of 693 timsTOF. In F2's library check, 27 of the 33 firing structures were ESI-QFT records with a peak at m/z 96.9588 or 96.9590 whatever the compound, CHO-only compounds included. It is bisulfate background in those records, not a fragment. `qc_ion_so3_rad` shares it (73 of 185, 0 of 693). On real sulfate esters `qc_ion_hso4` fires for 84 of 146.

Promotions rest on a rule I extended, and I applied it to existing columns only:

- Rule. `specs._stands_alone` now also accepts, where F2's library check has fewer than 20 carriers, a detector that passes the unchanged sample gate (fires in 2% of sample molecules and in at least 6) and has 10 or more true positives in the carrier set at lift 3 on timsTOF (when timsTOF has 20 or more carriers) or lift 10 on the other instruments. This is F2's existing clause of "10 library true positives at lift 3" applied to a larger library with a stricter lift. Passing `carriers=None` in `specs._status` undoes it and returns the count to 426.
- The 11 promoted detectors fire for 8 to 27 sample molecules each with 0 to 2 true positives there.
- 26 interface detectors also pass the carrier test and stay interface: 21 fire in too few sample molecules, 1 is contradicted by F2's library check (`qc_ion_hydroxybenzyl`), and 4 are the new ions.
- The four new ions show no signal on the sample (no feruloyl ester and one coumaroyl ester there). With and without them the sample summaries of F4 differ by at most 0.002. They are interface columns on the strength of the carrier set alone. If the brief's "signal on the sample" condition was meant to cover interface columns too, they should be retired from the map.

Judged on the carrier set and not added: a C5H10O5 loss for C-glycosides (recall 0.40, no better than the pair in use); HexNAc ions at 126.055, 138.055, 168.066 and 186.076 (recall 0.79 to 0.90 against 0.66 for 204.087, but 43 carriers in all of training); choline at 104.107 (recall 0.37; the phosphocholine ion already finds the same lipids at 0.97); the C3O2 loss of flavonoids (recall 0.08); a tigloyl acylium ion C5H7O+ (7.6% of controls fire); acid-form losses of the hydroxycinnamoyl esters (recall 0.34 to 0.40, no better than the ketene forms); nortropane C7H12N+ (7% of controls); prenyl cation C5H9+ (8% to 15% of controls); an MS2Query-style similarity to the candidate's structural neighbours for F5 (not built: it mirrors `pl_ana_` and needs work inside F5's compute). One recommendation for F3: an id for a primary alcohol (CH2OH). F4 maps the CH2O loss to aryl methyl ethers and methylenedioxy groups, which the data do not support (1 of 164 carriers alone against 27 of 924 on timsTOF); F2's own truth group for it holds (lift 7.3 on timsTOF, 2.8 on other instruments).
