# External data reference

Snapshot: **2026-10-08**, two passes on the same day. This document lists every non-Kaggle dataset considered so far: what is held locally, what was rejected and why, what is worth fetching next, and what was measured about each. No model was trained or scored with any of it. Competition rules are in [competition.md](competition.md); the Kaggle files are described in [data.md](data.md).

External files live in ignored `data/<source>/`, one directory per source, each with a `source_manifest.json` (URL, size, hashes, download time). [external-data-manifest.json](external-data-manifest.json) is the tracked copy of those hashes. The download budget was 10 GB; 5.11 GB (5,113,017,383 bytes) was used, not counting one interrupted transfer of about 11 MB that was retried.

The owner's acquisition rules for these passes: reputable hosts only, check for malware, and skip any source that is already more than 90% covered by what is held.

## Rules that bound external data

Host rulings are quoted and linked in [competition.md](competition.md#host-clarification-read-on-2026-10-08). In short:

- External data must be publicly available to all participants and usable under terms that allow commercial use and redistribution. Non-commercial data makes a solution ineligible to win.
- **Prohibited:** NIST and anything trained on or derived from it. Commercial libraries that are not freely available were not considered: METLIN, mzCloud, Wiley, Bruker MetaboBASE, SCIEX.
- **Cleared by a host:** PubChem structures for retrieval; spectra predicted with CFM-ID, including the stock CFM-ID 4 models that produced ISDB; newer releases of the public libraries already in training, with CC BY-SA records acceptable; the Enveda-180 Zenodo release, including structures missing from `train.parquet`.
- **Named by the data page:** COCONUT and PubChem define novelty class 2; FragHub, GeMS, MassIVE and GNPS propagated annotations are listed as other resources.
- **Unanswered:** the ICEBERG PubChem atlas, and whether non-commercial inputs cost more than prize eligibility. Treat both as not permitted.
- Everything else below is unreviewed by the host.

## How overlap was measured

Overlap means structure overlap with `train.parquet`, the share of a source's structures that training already contains.

- Identity is the first InChIKey block as each source stores it, compared with the 275,810 stored `inchikey14` values in training. This is **not** the metric key: no tautomer canonicalization was applied, so metric-level overlap can differ slightly.
- Sources that give only SMILES were compared with an approximate key computed without a chemistry toolkit: heavy-atom formula, hydrogen count corrected for net charge, and a Weisfeiler-Lehman hash of the element-labelled heavy-atom graph of the largest fragment. Checked against training on 2026-10-08: all 277,566 distinct structure and SMILES pairs parsed, the heavy-atom formula agreed with `molecular_formula` for 100.00% and the full formula for 99.77%, no stored key was split across two approximate keys, and 1.31% of approximate keys covered more than one stored key. The approximate key can therefore overstate overlap slightly and never understates it on training structures.
- RDKit could not be used on this machine. Windows code-integrity policy blocks its unsigned native libraries, as the earlier workspace recorded on 2026-09-30. The policy was left alone.
- The scripts were one-off and are not kept in the repository.

Training context for the percentages below: 180,653 of the 275,810 structures occur only in `enveda-180`; 95,157 occur in at least one other library.

## Held locally

| Directory | Source and version | Licence as stated by the source | Bytes | What it is | Overlap with training |
| --- | --- | --- | ---: | --- | --- |
| `data/pubchem` | [PubChem Compound Extras](https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/), files last modified upstream 2026-09-27: `CID-SMILES.gz`, `CID-Mass.gz`, `README-Extras` | Not restated in `README-Extras`; a participant reports NCBI's policy page says some records carry depositor copyright. Host cleared PubChem structures for retrieval. | 2,878,639,614 | Structure database. 124,717,116 compounds; 119,958,099 have a monoisotopic mass of 157 to 1,159 Da, the range the organizers give for the hidden test. `CID-Mass.gz` carries formula and monoisotopic mass per CID. | Not measured. Candidate pool, not spectra. |
| `data/coconut` | [COCONUT](https://coconut.naturalproducts.net/download) September 2026 full CSV, copied from the earlier workspace, not downloaded again | CC0 on the download page, read 2026-10-08; the earlier manifest notes that the terms of service keep contributor restrictions | 247,982,286 | Natural-product structure database. 738,827 rows, 479,721 distinct first-block keys, with NP-likeness, NPClassifier classes, organisms and source collections. | 26,140 structures (5.4%) are in training. 249 of the 250 `enveda-np-examples` structures are in COCONUT; 51 `enveda-180` structures are. |
| `data/isdb_lotus` | [ISDB v5.0.0](https://zenodo.org/records/14887271), LOTUS subset, summed-energy files for both polarities | CC BY 4.0. Host cleared CFM-ID 4 predictions. | 1,663,722,331 | **Predicted** spectra, not measurements. Each record says `PREDICTED BY CFM-ID 4.4.7`. One `[M+H]+` spectrum for each of 149,176 natural-product structures and one `[M-H]-` spectrum for each of 148,908. | Positive file: 10,904 structures (7.3%) are in training, so 138,272 natural products have a predicted spectrum and no measured one. Negative file: 11,437 (7.7%) in training, 137,471 not. |
| `data/casmi_past` | CASMI 2016 and CASMI 2022 raw archives, from the [MassFormer public data record](https://zenodo.org/records/8399738) | CC BY 4.0 on the Zenodo record; the original CASMI terms are not restated there | 60,338,186 | Past challenge spectra with answers. Archives were listed, not unpacked. | CASMI 2016: all 188 challenge and 284 training structures are in training. CASMI 2022: 103 of 497 structures (20.7%) are in training, leaving 394 measured structures training lacks. |
| `data/emi_pickaxe` | [Pickaxe-generated SMILES](https://zenodo.org/records/13884784), Earth Metabolome Initiative, 2024-10-03 | CC BY 4.0 | 47,466,596 | **Generated** structures, not observed ones. 77,343 natural-product starting structures and 1,931,479 distinct reaction-rule products. The record has no description, so the rules used are undocumented. | Of the products, 1,991 are in training and 12,759 are in COCONUT; 1,918,095 are in neither. Whether they are in PubChem is unmeasured. |
| `data/massbank_2026_03` | [MassBank release 2026.03](https://github.com/MassBank/MassBank-data/releases/tag/2026.03), NIST-format MSP export | Per record; the release notes state none | 137,309,196 | Measured spectra with the instrument model per record. 139,006 spectra, of which 116,978 are MS2; 18,025 structures. | 57.4% in training, but the new structures are almost all electron-ionization or chemical-ionization GC-MS records (6,870 from instrument type `EI-B`). Electrospray types add few: 146 for `LC-ESI-QFT`, 70 for `LC-ESI-Q`, 34 for `LC-ESI-QTOF`, 19 for `LC-ESI-ITFT`. Kept mainly as an instrument key; see [below](#instrument-and-laboratory-coverage). |
| `data/gnps_timstof_ccs` | [GNPS Ion Mobility Library 1](https://zenodo.org/records/17676464) and [GNPS ReFRAME Drug CCS Library](https://zenodo.org/records/17676480), MGF files only | CC BY 4.0 | 40,844,163 | Measured spectra from the Dorrestein Lab, UC San Diego, on a Bruker timsTOF Pro 2, positive mode. 18,237 and 7,219 spectra; 5,531 and 5,351 structures. | 100% of structures, and 99.7% and 99.8% of spectra, are already in training under `gnps`. Kept only as a provenance key. |
| `data/msnlib` | [MSnLib](https://zenodo.org/records/21105617), record published 2026-07-01, detected-compound table only | CC BY 4.0 | 57,597,860 | Compound annotations, no spectra. 52,068 rows, 46,909 structures, with NPClassifier and ClassyFire classes, LOTUS taxa and a natural-product flag. | 99.9% in training. All 46,821 `pluskal_ms2` structures are in it. |
| `data/spectraverse` | [Spectraverse v1.0.2](https://zenodo.org/records/19927403), metadata table only | CC BY 4.0 | 25,221,064 | Per-spectrum metadata without peaks: 488,797 rows, 44,234 structures, source library, instrument class and collision energies. Downloaded as an overlap probe. | 98.9% in training. By source: GNPS 99.7%, MoNA 99.9%, RIKEN 99.9%, MassBank 98.6%, MSnLib 98.6%, MS-DIAL 97.9%. |
| `data/massspecgym` | [MassSpecGym](https://huggingface.co/datasets/roman-bushuiev/MassSpecGym) ClassyFire table only | MIT on the dataset card | 22,916,126 | Molecule list with ClassyFire classes for 27,605 structures. Downloaded as an overlap probe. | 99.3% in training. |
| `data/fraghub` | [FragHub March 2026](https://zenodo.org/records/18888110), negative-mode CSV only | CC BY 4.0 | 178,962,247 | Harmonized aggregate of open libraries. 610,800 spectra, 140,427 structures. Downloaded as an overlap probe. | 23.3% in training, but see the note below: the measured part is about 99% covered. |

The Kaggle files in `data/raw/` were copied from the earlier workspace and their SHA-256 hashes match [data-manifest.json](data-manifest.json).

Four independent probes (FragHub, Spectraverse, MassSpecGym, MassBank 2026.03) agree: the current open electrospray libraries add about 1% to 3% in new structures over `train.parquet`. More open library spectra would add acquisitions of known structures, not new chemistry.

### FragHub: the new structures are rule-generated lipids

FragHub's record says this release holds only experimental spectra, and every row carries `PREDICTED = false`. Grouping the negative-mode rows by their `FILENAME` column shows otherwise for one input:

| FragHub input | Structures | In training |
| --- | ---: | ---: |
| `ALL_GNPS.json` | 22,710 | 99.5% |
| MSnLib files (nine) | 908 to 6,946 each | 99.6% to 100% |
| `MassBank_RIKENformat.msp`, `MassBank_NISTformat.msp` | 3,841 and 2,827 | 99.9% and 99.6% |
| `MoNA-export-Experimental_Spectra.msp` | 1,805 | 90.8% |
| `Metaboanalyst_NEG.csv` | 115,487 | 6.9% |

Of the 107,480 new structures from the MetaboAnalyst input, 95,607 have spectrum IDs starting `MSDIAL_AtlasNeg_`, 9,574 start `LipidBlast2022_` and 4,737 start `MSDIAL_Mix_Neg_`. The sampled rows are enumerated lipid species (ceramides, DGDG) with templated relative intensities such as 1.0, 0.06006006 and 0.07007007, which are rule-based library spectra, not acquisitions. Only a few dozen of the new structures in that input come from measured sources. The positive-mode file was therefore not downloaded. `MassBank_NISTformat.msp` is MassBank data in NIST file format, not NIST data.

## Prospective downloads

Not fetched, in priority order. The first is the one worth overriding the 90% rule for.

| Priority | Source | Size | Why it was not fetched | Why it is worth having |
| ---: | --- | ---: | --- | --- |
| 1 | [Enveda-180 on Zenodo](https://zenodo.org/records/21346580), `enveda-180-filtered.parquet.gz` (or the unfiltered `enveda-180.parquet.gz`) | 366 MB (2.64 GB) | About 98% covered, so the 90% rule excluded it | The only known source of additional timsTOF structures. A participant reports 816 structures with standard-adduct spectra (3,193 spectra) absent from training and about 2,900 more seen only with in-source-fragment adducts, some of which are on the test adduct list. Host approved twice. Not measured here. |
| 2 | PubChem `CID-InChI-Key.gz` | 6.9 GB | Over the remaining budget | Exact structure keys for all 124.7M compounds. Needed to deduplicate candidates, measure how much of COCONUT is outside PubChem, and label held-out molecules by novelty class without RDKit. |
| 3 | [ISDB v5.0.0](https://zenodo.org/records/14887271) Wikidata files, `isdb_wikidata_pos_energySum.mgf` and `isdb_wikidata_neg_energySum.mgf` | 4.37 GB and 3.45 GB | Over the remaining budget together | CFM-ID 4 predictions for nearly all compounds in Wikidata, far beyond the LOTUS natural products held. Host cleared CFM-ID 4. |
| 4 | PubChem `CID-Date.gz`, `CID-Parent.gz`, `CID-PMID.gz` | 315 MB, 520 MB, 311 MB | Not considered in the first pass | Creation date per compound, to emulate "absent from PubChem" at an earlier date when validating novel-structure methods; salt-to-parent mapping; literature counts as a prior. `CID-Patent.gz` (6.1 GB) is the patent-count equivalent and is over budget. |
| 5 | [Spectraverse](https://zenodo.org/records/19927403) candidate files, `Spectraverse-1.0.2-candidates-formula.json` and `-candidates-mass.json` | 3.8 GB and 8.1 GB | Over the remaining budget | Ready-made candidate lists for 44,234 molecules that are 98.9% in training: hard decoys for training and validating an isomer ranker. The MassSpecGym equivalents are 370 MB and 454 MB. Both can be regenerated from the PubChem files held. |
| 6 | [GeMS](https://huggingface.co/datasets/roman-bushuiev/GeMS) `GeMS_A10.hdf5` | 14.6 GB | Over the whole budget | Unlabelled spectra for self-supervised pretraining. Only useful if a pretraining run is planned; the DreaMS weights trained on it are the cheaper route and were not reviewed here. Avoid the file in `DreaMS_Atlas` named for NIST20. |
| 7 | [Open Mass Spectrometry reference library](https://zenodo.org/records/21257250), IPB Halle, `POS_LC.mgf` and `NEG_LC.mgf` | 2.88 GB and 723 MB | No licence on the record; likely about 99% covered by structure | One deduplicated file of GNPS, MoNA and MassBank as of March 2026 plus MS-DIAL, without quality filtering. Adds spectra for known structures, not structures. Low priority. |

Sources on Kaggle that need a signed-in account and were only seen in a dataset search on 2026-10-08. Participant uploads; check each licence and provenance before attaching one:

| Kaggle dataset | Size | What the title says |
| --- | ---: | --- |
| `dariushafshar/casmi26-coconut-scorer-keys-rdkit-2026-03-3` | 115 MB | COCONUT with metric keys computed by RDKit 2026.03.3, which this machine cannot compute |
| `dmitriigluzdov/casmi26-pubchem-popularity-prior` | 1 GB | PubChem popularity prior |
| `dmitriigluzdov/casmi26-natural-product-knowledge-table` | 28 MB | Natural-product knowledge table |
| `aidensong123/casmi26-coconut-202609`, `aidensong123/casmi26-offline-rdkit-2026033` | 44 MB, 37 MB | COCONUT September 2026; offline RDKit wheel |
| `samartalwar/casmi-2026-spectral-library-massbankharmonized` | 38 MB | 139,744 MassBank spectra, harmonized |
| `kitopl/casmi-2026-scoring-keys-and-contamination-map` | 8 MB | Scoring keys and a contamination map |

## Evaluated and rejected

| Source | Size | Decision and evidence |
| --- | ---: | --- |
| MSnLib spectra | 12 MB to 2.5 GB per file | Covered, 99.9% of structures. The MSn files add MS3 and deeper stages for the same compounds; the test is MS2 only. |
| Spectraverse spectra, `spectraverse-1.0.2.mgf` | 1.38 GB | Covered, 98.9% of structures. |
| MassSpecGym spectra | 262 MB | Covered, 99.3% of structures. |
| MassSpecGym candidate pools: 1M, 4M and 118M molecules | 291 MB; 309 MB; 11.4 GB | The 118M pool is PubChem as of 2024-05-31 according to the paper, older than the snapshot held. The 1M and 4M pools are described as biologically significant molecule sets and were not compared with PubChem. |
| FragHub positive mode and `fraghubSirius.zip` | 744 MB; 9.3 GB | See the FragHub note above. |
| MassBank 2026.03 `MassBank.json` | 534 MB | Same records as the MSP export held. |
| LOTUS and NPAtlas standalone releases | not checked | Both are COCONUT collections: `Wikidata Natural Products` holds 146,068 structures and `NPAtlas` 32,037 in the September release. Their current standalone releases were not compared. |
| COCONUT October 2026 | 208 MB | The September release is held. The difference was not measured. |
| ICEBERG PubChem atlas, [iceberg-ms.mit.edu](https://iceberg-ms.mit.edu/) | not checked | Predicted spectra for 91,424,208 PubChem structures. A participant reports the weights were trained on NIST'23 and the page states no data licence. The host has not answered whether it may be used. Do not download. |
| MassFormer record: `proc_nist20_outlier.tgz` | 98 MB | Derived from NIST. Do not download. |
| WFSR food-toxicant library (1,001 compounds, Orbitrap) | not checked | Reported to be on GNPS, whose structures are 99.5% to 99.7% covered. No licence found. |
| BMDMS-NP | not checked | The Zenodo record's files are restricted. A MassSpecGym paper lists it among GNPS libraries; not verified. |
| HMDB experimental spectra | not checked | Not queried. Spectraverse's HMDB-sourced structures are 100% in training. A participant planned to drop HMDB-derived records on licence grounds. |
| Generated natural-product-like database, Tay et al. 2023 (67 million structures) | not found | The paper was located; the hosting location and licence could not be read. |
| CASMI 2017 | not found | No verified download location. |
| Hugging Face dataset search for mass spectra | n/a | Nothing beyond MassSpecGym and GeMS. One result is named after the competition and may mirror its files, which the rules forbid redistributing; do not use it. |
| GitHub search for this competition | n/a | 263 repositories, mostly empty participant entries. None of the 18 most recently updated described a dataset. |

## Instrument and laboratory coverage

The hidden test is Bruker timsTOF with collision energies in eV. Training spectra by instrument family, from a case-insensitive substring match on `instrument_type` run on 2026-10-08:

| Family | Spectra | Where |
| --- | ---: | --- |
| timsTOF | 1,154,969 | `enveda-180` 1,153,785 and `enveda-np-examples` 1,184; both Enveda |
| Orbitrap and other FT | 808,487 | `pluskal_ms2` 527,581, plus parts of `gnps`, `riken`, `mona`, `massbank` |
| Other QTOF or TOF | 330,023 | `riken`, `gnps`, `massbank`, `mona`, `spectraverse` |
| Unclassified strings | 166,147 | |
| QqQ or ion trap | 38,507 | |
| Null | 33,350 | |
| Bruker QTOF, not timsTOF | 8,125 | `Maxis II HD Q-TOF Bruker` in `mona` and `riken` |

Findings:

- **Training already contains timsTOF spectra from a second laboratory, labelled `ToF`.** The two Dorrestein Lab libraries were acquired on a timsTOF Pro 2 according to their Zenodo records, the ReFRAME library at 20 and 40 eV. Matching on precursor m/z and base-peak m/z to two decimals, 18,191 of 18,237 and 7,203 of 7,219 of their spectra correspond to a training `gnps` row, most of them rows whose `instrument_type` is `ToF` (26,534 such rows in total). The match is coarse, and some keys also hit rows with other instrument strings. Collision energy for `gnps` is `unknown` throughout training.
- Those libraries share 63 and 59 structures with `enveda-np-examples` and one with `enveda-180`, by the approximate key. That is a small set of molecules measured on timsTOF in two laboratories.
- **MassBank holds timsTOF records from a third source.** The 2026.03 export has 291 spectra from contributor `MSBNK-mFam` whose instrument is a Bruker timsTOF: 277 labelled `TIMS-TOF Pro` (169 structures) and 14 labelled `Bruker timsTOF` (12 structures), recorded at 50 eV (277 spectra) or 20/50 eV (14). All of those structures are in training. Whether the spectra themselves are among the training `massbank` rows was not matched.
- **MassBank names the instrument model, which training does not.** Training labels these rows only by type, such as `LC-ESI-QTOF`. The export identifies about 11,000 spectra from Bruker QTOF instruments other than timsTOF, the largest being `Bruker maXis Impact` (5,158 spectra, 855 structures), `Bruker impact HD` (1,318), `maXis (Bruker Daltonics)` (1,107), `impact II` (946) and `maXis plus UHR-ToF-MS` (903). Nearly all of their structures are in training.
- No other open timsTOF reference library was found in searches of Zenodo, GitHub, Hugging Face and the web on 2026-10-08. Bruker's own libraries are commercial. The Enveda-180 Zenodo release remains the only route to more timsTOF structures.
- The compound names in the Dorrestein MGF files carry collision cross section values. The test has no such input.
- ISDB spectra are predictions and have no instrument. The CASMI 2022 spectra cite Thermo `.raw` source files in their comments, so they are not timsTOF. The CASMI 2016 instruments were not checked.

## Safety checks

- Every download used HTTPS from `ftp.ncbi.nlm.nih.gov`, `zenodo.org`, `github.com` release assets, or `huggingface.co` and its CDN. COCONUT came from the earlier workspace, originally from `coconut.s3.uni-jena.de`.
- Each file's MD5 matched the value published by Zenodo or NCBI. No published checksum was available for the MassSpecGym table, the MassBank export and `README-Extras`; their sizes matched and their SHA-256 hashes are recorded. The COCONUT copy matched the SHA-256 in its manifest.
- File signatures match their extensions. Archives were listed, not unpacked; the two CASMI archives contain only `.csv`, `.txt`, `.msp` and one nested `.zip`, with no absolute paths or links. Nothing downloaded was executed.
- Bruker `.brkrlib` binaries, model checkpoints and pickle files offered beside these datasets were not downloaded.
- Windows Defender real-time protection was on during the downloads. A custom scan of each of the eleven directories afterwards, with signatures dated 2026-10-07, reported no threats.
- After the last download every file was re-hashed and matched the SHA-256 recorded when it was fetched.

## Open items

- Overlap on the metric key, with tautomer canonicalization, is unmeasured because RDKit cannot run on this machine.
- How much of COCONUT, and of the generated structures in `data/emi_pickaxe`, is absent from PubChem is unmeasured. PubChem ships SMILES without InChIKeys in the files held.
- The date of the PubChem snapshot the organizers used to define novelty class 3 is unknown. The local snapshot is from 2026-09-27.
- The participant's Enveda-180 counts (816 and about 2,900 structures) are unverified until the release is downloaded.
- The host has not said whether non-commercial inputs affect more than prize eligibility, or whether the ICEBERG atlas may be used.
- MassBank records carry individual licences that the MSP export omits. Check them before training on the new electrospray records.
- The CASMI 2022 metadata sheet has a header row marking some columns `DO NOT SHARE`. The contest ended in 2022 and the sheet is in a public CC BY record, but treat it as a local validation resource and do not republish it.
- CASMI 2022 spectra are whole-run MSP files. Extracting the spectrum for each answer needs the retention time and precursor m/z in the metadata sheet.
- Files that proved redundant and can be deleted to save space: `data/fraghub`, `data/massspecgym`, `data/spectraverse`, and `casmi_2016.tgz`.
