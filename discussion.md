# Discussion evidence and participant observations

Reviewed directly on Kaggle: **2026-09-29**. The first four threads below were read again on **2026-10-08**, and the others were first read that day, when the full discussion list (88 threads) was scanned by title. Only details relevant to input availability, permitted data, validation, and inference are retained. Host replies are distinguished from participant experiments; votes, relative post ages, and collaboration requests are omitted.

| Source | Evidence and where it is recorded |
| --- | --- |
| [743368: Are ion-mobility / CCS fields available for the evaluation spectra?](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743368) | David Healey, marked Competition Host, confirmed CCS was intentionally excluded. See [host clarifications](competition.md#host-clarifications-verified-on-2026-09-29). |
| [743569: Is Enveda's public Enveda-180 Zenodo release allowed as external data?](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743569) | David Healey approved use of the named release; Marie Killian, also marked Competition Host, confirmed no 1/K0 or CCS and unchanged test column names. See [competition.md](competition.md#host-clarifications-verified-on-2026-09-29) and [data.md](data.md). |
| [744172: A sharper trap hiding inside “don't analyze the visible test file”](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/744172) | Participant interface kotian described a lookup prefiltered to placeholder target masses/formulas. The failure hypothesis and its practical implications are below. |
| [743254: Lessons from ~30 submissions: where the MRR actually goes](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743254) | Udam Liyanage's original post matches the supplied excerpt. His empirical claims remain unreproduced here. |
| [744470: Chasing medals with price ineligible sources](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/744470) | Read on 2026-10-08. David Healey, marked Competition Host, ruled that NIST and anything trained on it is not permitted. See [competition.md](competition.md#host-clarification-read-on-2026-10-08). |
| [744011: Test is 100% timsTOF, train is 46%](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/744011) | Read on 2026-10-08. Participant Md Kishor Morol's metadata comparison of train and the visible test; summarized [below](#md-kishor-morol-train-and-visible-test-metadata). |
| [741359: Welcome to CASMI 2026!](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741359) | Host post with the licensing note on external data and tools. See [competition.md](competition.md#host-clarification-read-on-2026-10-08). |
| [741857](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741857), [741912](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741912), [743774](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743774), [745228](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745228), [745148](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745148) | Host replies on PubChem, CFM-ID and its predicted spectra, newer releases of public libraries, and Enveda-180 structures missing from training. See [competition.md](competition.md#host-clarification-read-on-2026-10-08). |
| [745134: ICEBERG PubChem atlas](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745134), [745615: Non-commercial inputs](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745615) | Participant questions with no host reply when read on 2026-10-08. |
| [741874: 139K harmonized MassBank spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741874), [744417: the answer usually isn't in the library](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/744417) | Participant posts about datasets and retrieval; summarized [below](#participant-datasets-and-retrieval-reports). |

## Udam Liyanage: lessons from about 30 submissions

Source: [Lessons from ~30 submissions: where the MRR actually goes](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743254). The page showed **3rd in this Competition** beside his name when checked on 2026-09-29 and **517th** on 2026-10-08. The earlier rank could not be re-confirmed after the fact. Rank is a time-stamped observation and does not make the reported measurements universal or official; do not weight these notes by it.

These are one participant's reported observations, not organizer guarantees or results reproduced by this repository. Numerical claims below retain that attribution.

| Reported observation | Development implication to investigate |
| --- | --- |
| Visible test data are training-derived placeholders, replaced during reruns. | Use visible files for interface checks only. This warning is also present in the official data description. |
| About 8% of their holdout molecules had tautomer copies of the truth under different PubChem keys. | Deduplicate with the metric's tautomer-canonicalized key; raw database keys can waste candidate slots. |
| When truth was retrieved but not first, the wrong winner had the same molecular formula about 98% of the time. | Evaluate same-formula constitutional-isomer ranking with a panel containing truth and difficult isomers. |
| About 99% of instrument-matched timsTOF precursor masses were within roughly 5 ppm; 8.5 versus 10 ppm scarcely changed candidate counts. | Test mass-window sensitivity locally rather than treating a wider window as the main ranking improvement. |
| ChEBI, LIPID MAPS, and NPAtlas added no coverage for their public-library molecules missing from PubChem union COCONUT; curated-database membership flags hurt leaderboard performance despite good holdouts. | Measure incremental coverage and distribution shift before adding databases or membership features. This does not establish zero coverage for all molecules. |
| Artificially deleting database truth overstated derivative-generation reach by roughly 3x versus naturally absent molecules. Generated candidates had not improved their leaderboard result. | Validate novelty methods on genuinely database-absent structures; artificial deletion alone is weak evidence. |
| One test molecule was worth roughly 0.0025 MRR; retraining a GBDT ranker across seeds moved holdout MRR by up to plus/minus 0.007. | Compare seed averages and scrutinize changes below roughly 0.005. The per-molecule figure assumes about 400 scored molecules and a full zero-to-rank-one change. |
| A public-library class-2-style holdout and a small timsTOF natural-product panel sometimes predicted different gains. Natural-product-specific changes tracked the timsTOF panel better for them. | Retain both validation views and report disagreement. |
| Connectivity-sensitive evidence, including in-silico fragmentation, helped after formula-based and less structure-sensitive signals plateaued. | Investigate structural evidence for isomer ranking; this repository does not yet validate any such method. |

### Follow-up replies read on 2026-10-08

Later replies in the same thread, from Udam Liyanage and participant NeckBeard. These are also unreproduced participant claims.

| Reported observation | Development implication to investigate |
| --- | --- |
| The public leaderboard covers roughly 130 molecules, giving a standard error of about 0.016 for the difference between two submissions. Offline gains below about 0.03 on the full-list scale were invisible there. | Treat a single leaderboard comparison as unable to resolve small changes. The public and private split sizes are not published by the organizers. |
| A fragmentation-scorer gain of +0.065 MRR measured on the panel used for tuning fell to +0.023 on four held-out panels with the configuration frozen. | Never report a gain from the set used to tune it. Hold out molecules the scorer has not seen. |
| A panel gain shrinks before reaching the leaderboard: only isomer-limited molecules can move (about a third in Udam's setup), and part of a new signal overlaps existing features. | Convert panel gains to an expected end-to-end gain before spending a submission. |
| Adding a larger candidate pool helped only together with a ranking step able to separate same-formula decoys; NeckBeard cites a public report of a leaderboard drop from 0.335 to 0.205 after a full-PubChem expansion. | Evaluate pool expansion and isomer ranking jointly, not as separate single-variable tests. |
| In a simple fragmenter, favouring candidates that need fewer bond cleavages helped; hand-written bond-propensity weights did not. | A lead for isomer ranking, not an established method. |

Any future experiment inspired by these notes should record its split, data provenance, seed, metric implementation, runtime, and observed result. Keep new experimental findings distinct from the original participant's claims.

## Md Kishor Morol: train and visible-test metadata

Source: [discussion 744011](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/744011), read on **2026-10-08**. The post had no replies. These are one participant's counts and suggestions. The visible test is a placeholder, so its adduct and precursor ranges say nothing certain about the hidden set.

| Reported observation | Development implication to investigate |
| --- | --- |
| Training is 46% timsTOF and 30% Orbitrap, the rest QTOF, ion trap and QqQ; the visible test is 100% timsTOF. | The timsTOF share was reproduced locally on 2026-10-08 (1,154,969 of 2,539,608 spectra, 45.5%); see [external-data.md](external-data.md#instrument-and-laboratory-coverage). Weighting or filtering references by instrument is his suggestion, not a tested result. |
| Instrument names come in about 15 spellings (`QTOF`, `qTof`, `qtof`, `LC-ESI-QTOF`). | Normalize instrument strings before using them as a feature or filter. |
| 13% of training spectra are dimer adducts such as `[2M+H]+`; none appear in the visible test. Training precursor m/z ranges from 2 to about 2.4 million. | Check adduct and precursor sanity before building a reference library. The official test adduct list in [data.md](data.md#organizer-test-cleaning) has no dimers. |
| The same collision energy is written as `60`, `60.0` and `[60.0]`. | Parse collision energy to numbers; prefer `collision_energy_ev`. |

## Participant datasets and retrieval reports

Read on **2026-10-08**. Participant claims, not reproduced here.

| Reported observation | Development implication to investigate |
| --- | --- |
| NicholasOOO ([745148](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745148)): 816 structures with standard-adduct spectra in the Enveda-180 Zenodo release (3,193 spectra) are absent from `train.parquet` under the metric key, and about 2,900 more appear only with in-source-fragment adducts such as `[M-H2O+H]+`. | The only reported source of additional timsTOF structures. A host confirmed the release may be used. Not measured here. |
| Samar Talwar ([741874](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741874)): a Kaggle dataset packages 139,744 MassBank spectra for 20,204 structures, including 648 from CASMI 2012 and 2016. | Training already contains MassBank. The MassBank 2026.03 measurement in [external-data.md](external-data.md#held-locally) found its electrospray content almost entirely covered; most of its other structures are electron-ionization GC-MS records. |
| Truthseeking ([744417](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/744417)): library matching scores zero once whole structures are held out; PubChem contains the answer for about 96% of their held-out spectra but leaves around 10,000 candidates each; single-bond fragmentation gave 16.7% top-25 against 8.9% for a mismatched-spectrum control. | Consistent with treating PubChem as a candidate pool that needs a strong isomer ranker. Their held-out molecules come from public libraries, which favours PubChem coverage. |
| Amin ([745615](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745615)): several high-scoring public notebooks attach Kaggle datasets licensed "Other (non-commercial)" or CC BY-NC-SA, such as mirrors of ChEBI and LIPID MAPS and some model and candidate-pool datasets. | Check the licence of any Kaggle-hosted dataset before attaching it; a public notebook using it is not evidence that it is allowed. |

### Threads seen by title only

Not read. They may contain further host rulings: 741607 and 743234 (COCONUT), 741844, 742193, 742265, 742275, 742991, 744338, 745604, 745832, 745841 and 746430 (pretrained weights and their training data), 745072 (non-commercial Kaggle datasets), 741876 (private external compute), 743236 (delivering trained models), 745715, 741756 and 742278 (visible test spectra and IDs appearing in training), 745758 and 741815 (test-set composition), 744446 (duplicate spectra with conflicting labels in training), 741471 (re-download training data, posted before the local download), 746878 (metric update for stereochemistry removal).

## Static candidate caches filtered to placeholder targets

Source: interface kotian's [discussion 744172](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/744172), read on **2026-09-29**. The participant reports that a static candidate source keyed/filtered to masses or formulas from visible `test.parquet` contributed essentially no candidates after hidden-test replacement. The pipeline still ran and fell back to its baseline, obscuring the failure.

Relevant engineering implications, not reproduced leaderboard findings:

- Compute target-dependent selection from the test file present during the scored run, including indirect dependencies through cached prefetches.
- Precomputed general candidate databases/indexes remain useful; bundle them for offline inference and query/filter locally for the current targets.
- Exercise retrieval with a replacement test fixture containing different IDs and masses/formulas. Check source candidate coverage instead of accepting successful execution or a nonempty database as proof the source contributes.
- Matching a previous leaderboard score to three decimals may motivate debugging, but does not by itself establish this cause or prove an expected model gain.
