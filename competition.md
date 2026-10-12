# Competition reference: Enveda CASMI 2026

Reference snapshot: **2026-09-29**, re-verified against the live Kaggle pages on **2026-10-08**. This document records competition facts, not model hypotheses.

## Sources and authority

- [Official overview](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview): task, evaluation, submission, timeline, prizes, and execution requirements.
- [Official data page](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data): dataset and hidden-test description; detailed in [data.md](data.md).
- [Official rules](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/rules): governing terms; summarized in [Rules summary](#rules-summary).
- [Official metric notebook](https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank): scoring implementation; summarized in [Official metric implementation](#official-metric-implementation).

The overview and data text were first supplied by the repository owner on 2026-09-29. On 2026-10-08 the overview, data page, full rules, and metric notebook (version 14) were read directly on Kaggle and matched this document, apart from the additions marked with that date below. Organizers can change any of these pages; consult the current pages when rules or dates matter.

Participant observations are kept separately in [discussion.md](discussion.md). Local file observations belong in [data.md](data.md) and [data-manifest.json](data-manifest.json). Neither overrides the official competition rules.

### Host clarifications verified on 2026-09-29

The following replies were read directly on Kaggle, with their authors marked **Competition Host**, and were read again unchanged on 2026-10-08.

- **No ion mobility / CCS inputs:** David Healey confirmed intentional exclusion of CCS in [discussion 743368](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743368). Marie Killian explicitly confirmed no 1/K0 or CCS and the same columns as the provided `test.parquet` in [discussion 743569](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743569). Do not design inference around measured mobility fields absent from the inputs.
- **Enveda-180 Zenodo release allowed:** In response to a question about using the public release for model training and as an inference reference library, David Healey confirmed that it may be used in [discussion 743569](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743569). This is permission for the named release, not a blanket approval of all external resources. The question named [Zenodo record 21346580](https://zenodo.org/records/21346580); on 2026-10-08 that record was Enveda-180 version 3, published 2026-07-13 under CC BY 4.0.

### Host clarification read on 2026-10-08

- **NIST is prohibited:** In [discussion 744470](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/744470), David Healey, marked Competition Host, wrote that the NIST dataset is not permitted and that any solution using or trained on NIST will be disqualified. His stated reasons were that it is not freely available and that its licence restricts redistribution of the data and of derivatives, including model weights. Pretrained weights or processed datasets derived from NIST fall under the same reply. The host named only NIST; the two reasons are the test to apply to other commercial libraries. Participants in the thread noted that non-prize entrants are not required to disclose methods; that is their observation about enforcement, not a relaxation of the rule.
- **Licensing note in the welcome post:** In [discussion 741359](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741359), David Healey wrote that any external data, models, or tools a winning solution relies on must be compatible with the licence the winner grants, that datasets whose terms restrict commercial use or redistribution "should be avoided", and that solutions built on data or tools that cannot be commercially licensed will not be eligible to win. The host reserves the right to disqualify a submission that does not comply or cannot be reproduced with allowed data and tools. This is stricter in practice than the rules' exemption for incompatible input licences; treat non-commercial data as unusable for a prize-eligible solution.
- **PubChem structures are acceptable:** In [discussion 741857](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741857), asked whether a formula-filtered PubChem subset packaged as a public Kaggle Dataset is prize-eligible, David Healey replied that PubChem structures for retrieval are acceptable for prize-eligible solutions.
- **CFM-ID and its predicted spectra are acceptable:** In [discussion 741912](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741912), David Healey wrote that spectra generated from COCONUT structures with CFM-ID comply with the external data policy and that an LGPL-licensed runtime dependency is fine, adding that this is eligibility guidance and not legal advice. In [discussion 743774](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743774), a participant pointed out that the stock CFM-ID 4 models were trained on METLIN and produced the public ISDB libraries; he replied that CFM-ID 4 is fine, on the assumption that its authors had permission to distribute the weights.
- **Newer releases of public libraries are acceptable:** In [discussion 745228](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745228), a participant proposed using current GNPS, MassBank, and MoNA releases while dropping non-commercial, no-derivatives, NIST-derived, and HMDB-derived records. Marie Killian, marked Competition Host, replied that newer releases of public datasets are fine to use and that CC BY-SA records are acceptable. She did not address non-commercial records; the welcome post covers those.
- **Enveda-180 structures missing from training may be used:** In [discussion 745148](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745148), a participant reported structures in the Zenodo release that are absent from `train.parquet`. Marie Killian replied that they were likely filtered out when `train.parquet` was prepared and that data in the Zenodo release are fine to use. The participant's counts are in [external-data.md](external-data.md#prospective-downloads).
- **Unanswered when read:** whether the ICEBERG PubChem atlas, predicted with weights trained on NIST'23, may be used ([discussion 745134](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745134)), and whether non-commercial inputs cost only prize eligibility or also leaderboard standing ([discussion 745615](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745615)). Treat both as not permitted until a host answers.

## Objective

Identify the 2D chemical structure of an unknown molecule from LC-MS/MS spectra. Predict structures as SMILES, including molecules absent from reference spectral libraries. Each molecule can have several spectra at different collision energies or adducts; pool this evidence into one ranked candidate list per molecule.

The challenge focuses on nature-like chemistry: confirmed or hypothesized natural products, natural product analogs, and synthetic structures plausibly occurring in nature. Intended applications include natural-product discovery, medicine discovery, and biomarker identification.

## Evaluation: MRR@25

For each molecule, let `r_i` be the one-based rank of its first correct candidate among the first 25 guesses. Its reciprocal rank is `1 / r_i`, or zero if no guess matches. The score is the mean over all scored molecules:

```text
MRR@25 = (1 / N) * sum_i RR_i
RR_i = 1 / r_i if a correct candidate occurs at rank r_i <= 25, otherwise 0
```

There is exactly one correct structure per molecule. A correct guess at ranks 1, 2, and 25 contributes 1.0, 0.5, and 0.04 respectively. Later correct duplicates do not add credit.

Both predicted and reference SMILES undergo **RDKit tautomer canonicalization, pinned to RDKit 2026.03.3**, followed by extraction of the first InChIKey block (`InChIKey14`). Matching keys receive credit. Stereochemistry and equivalent tautomer forms do not need to match. This does not make constitutional isomers interchangeable.

The overview uses glucose to illustrate stereochemistry-independent matching: `OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O` and `OCC1OC(O)C(O)C(O)C1O` both reduce to `WQZGKKKJIJFFOK`.

Implementation implication: candidate deduplication and local validation must use the same canonicalization as scoring. Do not assume the training file's existing `inchikey14` is already the metric's tautomer-canonicalized key.

### Official metric implementation

Read on 2026-10-08 from [CASMI: Mean Reciprocal Rank](https://www.kaggle.com/code/metric/casmi-mean-reciprocal-rank), version 14, Apache 2.0, last changed within the preceding 24 hours. The overview prose omits several behaviors that the code defines. Recheck the notebook version before relying on these details, since it is still being revised.

The key for one SMILES is computed as:

```python
mol = Chem.MolFromSmiles(smiles)
Chem.RemoveStereochemistry(mol)
canonical = rdMolStandardize.TautomerEnumerator().Canonicalize(mol)
key = Chem.MolToInchiKey(canonical)[:14]
```

- **Stereochemistry is removed before tautomer canonicalization**, not merely dropped by truncating the InChIKey. The notebook documents a case where the same skeleton with and without a stereocentre canonicalized to different tautomers (`UMCVTKGFWFSNGJ` versus `PUSIBJUZNMNGHT`) before this step was added. A local scorer that skips `RemoveStereochemistry` will disagree with the leaderboard on such molecules.
- The enumerator uses RDKit defaults. `rdkit.__version__` reports `2026.03.3`; PyPI names the same release `2026.3.3`.
- A guess that fails to parse, or raises during canonicalization, is a non-match for that rank. It does not invalidate the submission, and it still occupies its rank.
- Guesses are split on `;`, stripped of surrounding whitespace, and empty pieces are discarded before counting. A row with no remaining guess raises an error, as do more than 25 guesses.
- A cheap heavy-atom element-count gate skips canonicalization for guesses whose heavy-atom composition differs from the answer. Charge and hydrogen count are not gated, so protomers and zwitterions that share a key still match.
- A `molecule_id` missing from the submission scores zero for that molecule. Unknown IDs are only printed. The exactly-once coverage requirement is therefore partly enforced as a score penalty, not a rejection.
- The solution's `smiles` field is split on commas, so the answer key can accept more than one structure per molecule. Scoring still stops at the first match.
- The solution carries a `Usage` column separating public from private leaderboard molecules. The split sizes are not published.
- RDKit is not in the Kaggle Python image. The metric installs it offline from the wheel dataset mounted at `/kaggle/input/datasets/metric/rdkit-2026-3-3-wheel`; a submission notebook that canonicalizes candidates needs the same wheel attached.

## Submission contract

Write **`submission.csv`** with the header `molecule_id,smiles`. Every current test `molecule_id` must occur exactly once. Put up to 25 candidate SMILES into one semicolon-separated field, best guess first:

```csv
molecule_id,smiles
m_0014ef,CC1=CC(=O)C=CC1=O;OC(=O)c1ccccc1O;CN1C=NC2=C1C(=O)N(C)C(=O)N2C
m_004d06,NCCc1ccc(O)cc1;CC(=O)Nc1ccc(O)cc1;OCC(O)CO
```

Fewer than 25 guesses are allowed. Wrong guesses have no extra penalty beyond occupying a rank. The evaluation text explicitly rejects submissions that:

- Omit `molecule_id` or `smiles`.
- Are empty or contain nulls in either column.
- Repeat a `molecule_id`.
- Contain more than 25 semicolon-separated guesses for any molecule.

Additionally, enforce the stated requirement to cover every test molecule exactly once. Load the current rerun's inputs; never hard-code placeholder IDs, row counts, or predictions. See [data.md](data.md#starter-notebook-entry-and-exit-points) for the supplied notebook's paths.

## Notebook execution requirements

| Requirement | Supplied official constraint |
| --- | --- |
| Submission method | Kaggle Notebooks |
| CPU notebook runtime | At most 9 hours |
| GPU notebook runtime | At most 9 hours |
| Internet during submission | Disabled |
| External data and pretrained models | Freely and publicly available resources allowed, subject to the full Rules |
| Output filename | `submission.csv` |

Availability alone does not establish compliance with every external-data rule; see the rules summary below. Downloading local competition data is separate from the offline submission execution environment.

## Rules summary

Read in full on 2026-10-08 from the [official rules](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/rules). This is a working summary of the clauses that affect engineering decisions, not a substitute for the rules. Kaggle's foundational rules override the competition-specific ones where they conflict.

| Topic | Rule |
| --- | --- |
| Sponsor | Enveda Therapeutics, Inc. |
| Team size | At most five. Mergers allowed until the merger deadline, subject to the combined submission count. |
| Submissions | At most five per day; up to two final submissions selected for judging. |
| Accounts | One Kaggle account per person. |
| Competition data | CC BY-NC 4.0; non-commercial use only. Do not transmit, publish, or redistribute it to anyone who has not accepted the rules. |
| Code sharing | No private sharing of competition code outside the team. Public sharing is permitted only on Kaggle's competition forum or notebooks, and is then deemed licensed under an OSI-approved licence permitting commercial use. |
| Open-source dependencies | Open-source code used to generate a submission must carry an OSI-approved licence that does not limit commercial use. |
| External data and tools | Allowed unless the host prohibits them, if publicly available to all participants at no or minimal cost under the host's reasonableness standard. The host has prohibited NIST and anything trained on it; see [the 2026-10-08 clarification](#host-clarification-read-on-2026-10-08). |
| Hand labelling | Submissions may not use hand labelling or human prediction of test records. |
| Winner licence | Winning submission and its source code licensed under an OSI-approved licence permitting commercial use (listed as Open Source - MIT). Input data or pretrained models with incompatible licences are exempt from that grant. The host's welcome post nonetheless says solutions built on data or tools that cannot be commercially licensed will not be eligible to win; see [the 2026-10-08 clarifications](#host-clarification-read-on-2026-10-08). |
| Winner obligations | Deliver training code, inference code, environment description, and a reproducible methodology write-up. |
| Leaderboards | Public leaderboard scores a sample of the test data; the private leaderboard alone decides final standing. Ties go to the earlier submission. |

Consequences for this repository: keep it private once it holds competition code, never commit competition data, and check the licence of every tool or model before a submission depends on it. A non-commercial licence on a code dependency conflicts with the open-source clause even when the resource is free.

## Timeline

| Milestone | Date |
| --- | --- |
| Start | September 14, 2026 |
| Entry / rules acceptance deadline | December 7, 2026 |
| Team merger deadline | December 7, 2026 |
| Final submission deadline | December 14, 2026 |

All deadlines are **23:59 UTC** on the listed date unless the organizers specify otherwise. Organizers may update the timeline. Relative labels such as “three months to go” are not retained as dates.

## Prizes

Total: **USD 50,000**.

| Place | Prize |
| --- | ---: |
| 1 | $16,000 |
| 2 | $12,000 |
| 3 | $9,000 |
| 4 | $7,000 |
| 5 | $6,000 |

## Mass-spectrometry vocabulary

- **Ionization / adduct:** a molecule gains or loses charged species. Examples include protonated `[M+H]+`, ammonium `[M+NH4]+`, and deprotonated `[M-H]-` forms.
- **Precursor m/z:** the mass-to-charge ratio of the selected intact ion. Small-molecule ions commonly have charge magnitude one; the adduct must still be accounted for when inferring neutral mass or formula.
- **Fragmentation / collision energy:** collisions with neutral gas break precursor ions into fragments. The resulting spectrum records each fragment's m/z and abundance; changing energy changes the observed fragmentation.
- **Peak:** one fragment m/z and intensity pair. The **base peak** is the most intense peak. An intact precursor peak may remain or may be absent after fragmentation.

## Attribution

CASMI (Critical Assessment of Small Molecule Identification) was founded in 2012 by Emma Schymanski and Steffen Neumann, ran through 2022 under academic teams, and is revived with their permission.

Competition citation supplied by the organizers:

David Healey, Christoph Krettler, Tobias Kind, Marie Killian, Seth Drake, Erik DeBloois, Ivy Lightheart, Yojana Gadiya, Pelle Simpson, Daniel Domingo-Fernandez, Viswa Colluru, August Allen, Walter Reade, Ashley Oldacre. *Enveda CASMI 2026 - Molecule ID From Mass Spectra*. Kaggle, 2026. https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra

## Open verification items

- Recheck the metric notebook version before building or trusting a local scorer; version 14 was current on 2026-10-08 and had been published within the preceding 24 hours.
- Reproduce the metric locally with RDKit 2026.03.3 and confirm it against the notebook's doctest cases. Nothing in this repository has executed it yet.
- Confirm with the host, if it becomes relevant, whether a specific external tool or database meets the licence and reasonableness clauses. Rulings read so far are listed under the host clarifications. More than a dozen further threads on pretrained weights, licences, and COCONUT were seen by title on 2026-10-08 and not read; [discussion.md](discussion.md#threads-seen-by-title-only) lists them.
- Recheck official dates and requirements before entry or submission.
