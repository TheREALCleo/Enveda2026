# Data reference

Reference snapshot: **2026-09-29**. Source: the repository owner's supplied [official data-page text](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data), which matched the live page when read directly on **2026-10-08**. See [competition.md](competition.md#sources-and-authority) for verification status and authority. File observations are explicitly distinguished below.

The data page lists the competition data licence as **CC BY-NC 4.0**, and the rules forbid redistributing it; see the [rules summary](competition.md#rules-summary). On 2026-10-08 the three files downloaded on 2026-09-29 were re-hashed and re-inspected with PyArrow 25.0.1. Every value in [data-manifest.json](data-manifest.json) was reproduced: sizes, SHA-256 hashes, both schemas, row counts, per-library spectrum and stored-key counts, and the test and sample integrity flags. The files were not downloaded again, so this confirms the manifest describes the local bytes, not that Kaggle still serves the same bytes; the page's stated `sample_submission.csv` size (43.62 kB) is consistent with the local 43,619 bytes.

The same inspection found that the visible placeholder test uses seven adducts (`[M+H]+`, `[M+NH4]+`, `[M+Na]+`, `[M+K]+`, `[M-H]-`, `[M+CH2O2-H]-`, `[M+Cl]-`), has `timsTOF` and `eV` throughout, and has 1 to 9 spectra per molecule with a median of 3. These describe the placeholder only.

## Files and unit of prediction

| File | Supplied description |
| --- | --- |
| `train.parquet` | Roughly 2.5 million labeled MS/MS spectra covering roughly 275,000 structures; one row per spectrum. |
| `test.parquet` | Unlabeled spectra; one row per spectrum. The visible file is drawn from training data and replaced with hidden data during submission rerun. |
| `sample_submission.csv` | Submission-format example: `molecule_id,smiles`. |

The prediction unit is **the molecule**, not an individual spectrum. Aggregate spectra across collision energies and adducts before returning one ranked list per `molecule_id`.

The local downloads live in ignored `data/raw/`. [data-manifest.json](data-manifest.json) preserves their SHA-256 hashes, sizes, actual schemas, counts, and inspection time from the initial setup. It identifies the downloaded bytes; KaggleHub's “latest” download is not an immutable upstream version identifier. The one-time setup scripts have been removed. After an intentional data refresh, independently recheck these properties and update the manifest and this document together; do not treat the retained snapshot as a live validation result.

## Downloaded-file observations

Downloaded and inspected on **2026-09-29** using KaggleHub 1.0.2 and PyArrow 25.0.1:

| File | Bytes | Rows | Columns | Observed identity count |
| --- | ---: | ---: | ---: | --- |
| `train.parquet` | 3,033,286,496 | 2,539,608 | 18 | 275,810 distinct non-null stored `inchikey14` values |
| `test.parquet` | 4,848,729 | 1,213 | 12 | 400 distinct `molecule_id` values |
| `sample_submission.csv` | 43,619 | 400 | 2 | 400 unique IDs, matching the visible test |

The visible test has non-null molecule IDs, unique spectrum IDs, and aligned m/z/intensity arrays. The sample has nonempty required fields and at most 25 candidates. No model was scored and no chemistry validation was performed in this inspection.

Observed differences from the supplied prose:

- Training has **no `molecule_id` or `spectrum_id`**. It shares ten fields with test and has eight training-only fields, which explains its actual 18-column schema. Do not require test IDs in a training loader; use structure identity for grouping and leakage-aware splits.
- `enveda-np-examples` has **1,184 spectra**, rather than the supplied table's 1,151, for the same 250 stored structure keys. This accounts for all 33 extra training rows relative to the supplied library-count sum of 2,539,575. Other per-library row and stored-key counts match the supplied table.
- Both Parquet files store peak and energy arrays as lists of doubles. Numeric scalar measurements are doubles; training `num_peaks` is int64. Training text fields are Arrow strings; test text fields are large strings. Full field order and types are in the manifest.

The global structure count uses existing stored keys, without applying the official metric's tautomer canonicalization; metric-equivalence counts may differ.

Do not interpret visible-test counts or integrity checks as observations of the hidden scored test set.

## Hidden test set: organizer description

- Approximately **1,500 spectra** representing **400 molecules**, with **1–16 spectra per molecule**, median **3**.
- Acquired on **Bruker timsTOF**.
- **No measured 1/K0 or CCS inputs:** competition hosts confirmed deliberate exclusion and that hidden test has the same columns as supplied `test.parquet`. Verified on 2026-09-29 in [743368](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743368) and [743569](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743569). The instrument name does not imply mobility features are available to a submission.
- Neutral monoisotopic masses **157–1,159 Da**, median **348 Da**. These are not the same as measured adduct precursor m/z values.
- Nature-like molecules: confirmed/hypothesized natural products, analogs, and synthetic molecules plausibly occurring in natural samples.

| Novelty class | Definition / accessible evidence |
| --- | --- |
| 1: public reference spectra | Structure has publicly available reference MS/MS spectra; spectral-library matching may retrieve it. |
| 2: known structure, no public spectra | No public spectra, but structure occurs in PubChem or COCONUT; database retrieval may reach it. |
| 3: novel structure | Structure absent from PubChem; described by organizers as requiring de novo prediction. |

Class proportions and molecule-to-class assignments remain hidden during the competition. The class-3 wording specifically names absence from PubChem; do not invent a stronger database-absence guarantee.

### Organizer test cleaning

Spectra were removed when precursor mass disagreed with the known structure/adduct or the raw base peak was below 1,000 counts. Peaks above precursor m/z + 2 Da were removed. Beyond this, cleaning was intentionally minimal.

The supplied list contains **ten** test adducts:

```text
[M+H]+       [M+NH4]+      [M-H2O+H]+    [M-2H2O+H]+  [M+Na]+
[M+K]+       [M-H]-        [M-H2O-H]-    [M+CH2O2-H]- [M+Cl]-
```

The training set includes additional adducts. The later phrase “one of the seven above” is inconsistent with the explicit ten-item list and is retained here as a source discrepancy, not a seven-adduct constraint.

## Test fields and shared spectrum fields

The supplied description lists 12 test fields and calls them shared with training. In the downloaded files, the two ID columns are test-only; the remaining ten are shared. Actual file types and field availability are recorded in the manifest.

| Field | Meaning |
| --- | --- |
| `molecule_id` | Test-only anonymous compound identifier; group for prediction. Absent from training. |
| `spectrum_id` | Test-only unique spectrum identifier. Absent from training. |
| `ms2_mzs` | Array of fragment mass-to-charge ratios. |
| `ms2_normalized_intensities` | Aligned array; the i-th entry pairs with the i-th m/z. Base peak normalized to 1.0. |
| `base_peak_intensity` | Raw largest-peak intensity before normalization; may signal spectral quality. Null for training sources that shipped pre-normalized spectra. |
| `adduct` | Standardized precursor adduct. |
| `ionization_mode` | `positive` or `negative`. |
| `instrument_type` | Described as `timsTOF` in hidden test. Training values are free text, sometimes null. |
| `precursor_mz` | Measured precursor m/z. |
| `collision_energy_ev` | List of collision energies in eV; `[20]` is a single acquisition and `[20, 40, 60, 80]` is merged across energies. Null when conversion is unresolved. |
| `collision_energy_orig` | Source's original collision-energy notation, retained as a string. |
| `collision_energy_orig_units` | `eV`, `NCE`, `V`, or `unknown` in training; described as always `eV` in hidden test. |

## Additional training fields in supplied description

| Field | Meaning |
| --- | --- |
| `normalized_smiles` | Structure label, standardized using RDKit. |
| `inchikey` | Structure's full InChIKey. |
| `inchikey14` | First InChIKey block, independent of stereochemistry. Do not assume metric tautomer canonicalization has been applied. |
| `molecular_formula` | Neutral molecular formula. |
| `ingest_lib` | Primary credited source library. |
| `adduct_orig` | Original adduct notation, before standardization. |
| `precursor_error_ppm` | Measured versus structure/adduct-implied precursor error. Uncleaned; can be useful for assessing label quality. |
| `num_peaks` | Number of fragment peaks. |

**Resolved schema discrepancy:** the source heading says “train.parquet (18 columns)” while claiming all 12 test fields plus these eight training fields. The actual file contains ten shared fields plus these eight: the two test ID columns are absent. The heading is correct for this download; the “test columns above, plus” description is not.

Only `enveda-180` and `enveda-np-examples` are described as uniformly labeled `timsTOF`. Training instrument names from other sources need interpretation, not simple assumptions based on a common string.

## Training libraries: organizer-reported counts

These counts are from the supplied description, not from a new local analysis. Compound overlap makes the sum of per-library structure counts larger than the global count of 275,810 reported in that description. Exact duplicate spectra were removed and credited to one primary source; independently acquired spectra for the same compound remain.

| `ingest_lib` | Spectra | Unique structures | Characteristics |
| --- | ---: | ---: | --- |
| `enveda-180` | 1,153,785 | 182,941 | Same Bruker timsTOF as test, consistent acquisition; synthetic drug-like screening chemistry differs from target natural-product chemistry. |
| `pluskal_ms2` | 527,581 | 46,821 | Pluskal lab MSnLib; Orbitrap spectra of screening and bioactive libraries, consistent multi-energy protocol. |
| `riken` | 347,171 | 15,892 | Strong plant specialized-metabolite focus. |
| `gnps` | 220,849 | 45,750 | Large, heterogeneous, community-contributed natural-product reference collection. |
| `massbank` | 101,727 | 9,180 | Curated consortium library across labs and instruments. |
| `mona` | 92,416 | 11,681 | MassBank of North America, hosted by the Fiehn Lab at UC Davis. |
| `spectraverse` | 50,933 | 9,631 | Harmonized public-library aggregation, including some obscure sources. |
| `msdial` | 40,765 | 9,127 | Public collections distributed with MS-DIAL, spanning instruments. |
| `drug_plus` | 2,545 | 2,539 | Pharmaceutical library, roughly one spectrum per drug, no collision-energy metadata. |
| `enveda-np-examples` | 1,151 | 250 | Common natural products measured and processed like test; closest domain reference, with overlap in other libraries. |
| `masaryk` | 652 | 416 | RECETOX / Masaryk University chemical standards. |

The table preserves the supplied organizer snapshot. For this download, replace only the `enveda-np-examples` spectrum count with 1,184 when computing actual totals; see the observations above and the manifest.

Upstream preprocessing, energy conventions, m/z precision, and instruments differ by library. This is a convenience aggregation, not a uniformly processed benchmark. Use structure-disjoint validation across library boundaries to avoid compound leakage; matching instrument alone does not match chemical space.

## Collision energy

Higher collision energy generally yields more fragmentation and smaller fragments. Training sources use incompatible conventions:

- `collision_energy_orig` preserves strings such as `40`, `[20 40 60]`, `35HCD`, and `6V`; multiple values indicate merged acquisitions.
- `collision_energy_orig_units` is inferred first from the declared notation, then documented library conventions, then analyzer family. MSnLib is described as NCE; Enveda-180 as eV.
- `collision_energy_ev` is the provided best-effort conversion to the test convention. Nominal Thermo conversion is `NCE * precursor_mz / 500 * charge_factor`. The actual conversion depends on tuning; do not treat the approximation as exact or invent charge-factor values.

Use `collision_energy_ev` when consuming collision energy, with explicit missing-value handling. Do not interpret NCE percentages as raw eV.

## Optional preprocessing choices

These are common approaches from the data description, **not mandatory settings or validated choices for this repository**:

| Method | Examples / considerations |
| --- | --- |
| Relative-intensity floor | 2%, 1%, or 0.1% of base peak; trade weak evidence against noise. |
| Precursor ceiling | Remove peaks above precursor, allowing 1–2 Da for isotopes when appropriate. |
| Minimum peaks | Roughly 5–6 is common; low-peak spectra may contain little information. Preserve molecule coverage even if a molecule loses every usable spectrum. |
| Peak cap | Global top 128 by intensity, or roughly six peaks per 50 Da window to retain local low-mass evidence. |
| Deisotoping | Carbon-13 companions occur roughly 1.0033 Da above singly charged fragments. |
| Intensity transform | Square root or logarithm to reduce domination by intense peaks. |

Filter and reorder m/z and intensity arrays together. Apply compatible preprocessing to training and inference, record settings, and validate their effect on molecule-level MRR@25.

## External resources

The Enveda-180 row comes from a host reply in the discussion forum; the remaining rows are the data page's "Other resources" list.

| Resource | Described use / caveat |
| --- | --- |
| Public Enveda-180 Zenodo release | Host David Healey confirmed use is allowed in [discussion 743569](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743569), verified 2026-09-29. Training already contains `enveda-180`; measure overlap before importing it. A participant reported on Kaggle that 816 structures with standard-adduct spectra in the release are absent from training, and a host replied, in a comment shown as three days old on 2026-10-08, that they were likely filtered out and may be used; see [external-data.md](external-data.md#prospective-downloads). [Zenodo record 21346580](https://zenodo.org/records/21346580), checked 2026-10-08, is version 3 (2026-07-13), CC BY 4.0, and describes 184,944 unique compounds with collision cross section values. Those CCS values have no counterpart in the test inputs. |
| MIST-CF and SIRIUS | Learned/rule-based formula annotation; formula-first conditioning can narrow structure candidates. |
| matchms | Spectrum cleaning, curation, and similarity tools. |
| GNPS propagated / suspect annotations | Similarity-transferred labels; excluded from training because they are inferred rather than measured. |
| MassIVE | Very large raw metabolomics repository with unannotated spectra, potentially useful for self-supervised learning. |
| GeMS and DreaMS | Curated unannotated spectrum corpus and pretrained spectrum embeddings. |
| FragHub | Harmonized open libraries; heavy overlap with training, with possible additional measured/predicted spectra. |

These names are a source inventory, not a verified dependency list or blanket license approval. On 2026-10-08 the Enveda-180 record, FragHub, GeMS, and several sources the data page does not list (PubChem, COCONUT, MSnLib, MassSpecGym, Spectraverse's own release, MassBank 2026.03, ISDB, past CASMI sets, a generated-structure set, and two timsTOF libraries on GNPS) were checked at the source and, where files were fetched, measured against training. What is held locally, what was rejected, and the measured overlap are in [external-data.md](external-data.md). MIST-CF, SIRIUS, matchms, MassIVE, DreaMS, and the GNPS propagated annotations were not checked. Record provenance, public availability, licenses, overlap, and access dates before adding external data or pretrained models, and check code dependencies against the rules' requirement for an OSI-approved licence permitting commercial use.

### Candidate artifacts and hidden reruns

Participant interface kotian reported a candidate-source failure caused by precomputing a lookup filtered to visible-test masses/formulas in [discussion 744172](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/744172), read on 2026-09-29. Their reported leaderboard effect is not reproduced here.

Engineering implication: bundle a general, target-independent candidate database or index, then perform target-dependent mass/formula selection from the actual `test.parquet` inside the offline scored run. This permits precomputed general indexes; it does not permit network fetching during inference. Validate the retrieval path with replacement IDs and masses/formulas, and inspect candidate coverage so an empty added source cannot silently masquerade as an ineffective model change. An identical leaderboard score alone is not proof of this failure.

## Starter notebook entry and exit points

The owner supplied `casmi-denovo-tutorial-notebook.ipynb` and reported a **0.00** score. It was inspected only to identify interfaces. Its training architecture, generated candidates, fallback, and validation procedure are not an adopted solution or benchmark for this repository; the notebook is not executed or copied into the project.

The supplied notebook sets:

```python
COMP_DIR = '/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra'
TRAIN_PATH = f'{COMP_DIR}/train.parquet'
TEST_PATH = f'{COMP_DIR}/test.parquet'
SAMPLE_SUBMISSION_PATH = f'{COMP_DIR}/sample_submission.csv'
SUBMISSION_PATH = '/kaggle/working/submission.csv'
```

These are observed notebook paths; confirm the mount in a new Kaggle session. Local equivalents are the three files under `data/raw/`. The official metric notebook reads its RDKit wheel from `/kaggle/input/datasets/metric/rdkit-2026-3-3-wheel` because RDKit is not in the Kaggle Python image.

At inference, load the current `test.parquet`, retain `molecule_id` through processing, and aggregate per-spectrum evidence into one ranked list for each molecule. The notebook loads the current sample submission for output IDs and writes CSV with `index=False`. A future pipeline should check those IDs against the current test and enforce the [submission contract](competition.md#submission-contract).

## Access and credential handling

The initial authorized download used KaggleHub 1.0.2 and inspection used PyArrow 25.0.1 under Python 3.11. The downloaded files and manifest remain; the setup scripts and their dedicated dependency file have been removed at the owner's request. No download or refresh is needed to use the existing local files.

If a future task needs another download, use a hidden prompt or process-scoped authentication, clear it afterward, and avoid credential-persisting login helpers. A child process cannot clear its parent's environment. Never put tokens in source, notebooks, shell history, `.env`, or credential files. Data and local environments remain excluded from Git. Competition downloads remain subject to Kaggle access and accepted rules.
