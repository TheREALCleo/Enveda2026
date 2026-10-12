# Research synthesis: the three novelty classes

Snapshot: **2026-10-08**, updated **2026-10-09** after a second pass. This file ties together three research reports, one per novelty class, each written by a separate agent:

- [class-1-public-spectra.md](class-1-public-spectra.md): structures with public reference spectra (library matching).
- [class-2-known-structure.md](class-2-known-structure.md): structures in PubChem or COCONUT with no public spectra (database retrieval).
- [class-3-novel-structure.md](class-3-novel-structure.md): structures absent from PubChem and COCONUT (de novo).

Everything here is reading. Nothing was run, trained, downloaded or submitted, so no number below is a measurement of ours. The reports label each statement as a host ruling, a paper's claim, a Kaggle participant's unreproduced claim, or the agent's own judgement; this file keeps those labels. Where a class has no clear winner the reports lay out options and this file leaves the choice open.

I re-checked four things at the source myself; they are listed under [Spot checks](#spot-checks). Everything else is as the agents reported it.

**Second pass.** After the first version of this file the agents went back to close gaps: the public notebooks sorted by public score, with their code read; the discussion threads nobody had read; and sources that had been blocked or skipped. All three reports were updated in place, and each opens with a dated note saying what moved. The class 1 and class 3 passes finished on 2026-10-08; the class 2 pass was interrupted by a usage limit and finished on 2026-10-09. This file reflects all three.

## The short version

1. **Your plan mostly survives, with two changes of shape.** The reranker that has evidence behind it is a forward spectrum simulator (structure in, predicted spectrum out, compared with the measured one), and the generator that has evidence behind it is conditioned on a predicted fingerprint and formula, not on the spectrum end to end. Class 1 needs neither model. The second pass adds a caution and a second use: off-the-shelf simulators have added between nothing and about 0.01 in this competition so far, so retraining one for timsTOF is a hypothesis to test, and the best clean published retrieval result is a fingerprint encoder trained mostly on simulator-generated spectra, not direct reranking.
2. **Two models are shared across classes.** A spectrum-to-fingerprint encoder serves the class-2 first stage and is the input to the class-3 generator. A forward simulator ranks class-2 isomers and scores class-3 generated candidates. Building each once covers both.
3. **All three reports arrive independently at the same fusion rule:** put every candidate from every source on one calibrated probability scale and sort. Fixed slots per source are a workaround for uncalibrated scores.
4. **No published number measures this test.** Library papers do not test timsTOF queries against Orbitrap references; retrieval benchmarks are made of well-studied compounds, which class 2 by construction is not; de novo benchmarks are made of database-listed molecules, which class 3 by definition is not. Each report therefore ends in a cheap local experiment, and those experiments, not the literature, decide the open choices.
5. **Expected value falls steeply from class 1 to class 3.** A correct library hit is worth 1.0 and is cheap to get. Class 2 is where most of the modelling effort pays. The class-3 agent's own estimate for a legal pipeline is 2 to 10% top-25 recall on class-3 molecules, which may be below public-leaderboard noise unless class 3 is large.
6. **Class 1 looks like about a sixth of the test, and a better similarity score would add little there** (second pass, participant figures, unreproduced). A library-only submission scored 0.151 on the public leaderboard, and plain entropy matching reportedly reaches 0.92 to 0.98 MRR on timsTOF natural-product queries against other-instrument references. If both hold, a perfect similarity engine adds about 0.01. The class-1 points are in the decision about whether a hit is real, and in cleaning the library.
7. **The public notebooks top out at 0.428 and are one program.** Every notebook the agents opened from 0.428 down to 0.409 is the same two-engine stack with different constants, and identical code scored 0.428, 0.423 and 0.423, so the spread among the top ten is noise. Exact library matching behind one hard threshold, a fingerprint network, a gradient-boosted ranker, a popularity prior and off-the-shelf ICEBERG/GLACIER rescoring are all in it, so none of those is a differentiator as they stand. See [What the public pipeline does](#what-the-public-pipeline-does).
8. **Compliance has teeth.** A host wrote that the final check may remove teams from the leaderboard, not only from prizes. Several popular Kaggle datasets and released checkpoints are non-commercial or unlicensed and unruled, including the dataset that holds the engine every top notebook imports. The safe reading is: reuse code under MIT or Apache-2.0, retrain weights.

## How this bears on the tentative plan

| Your idea | What the reports found | What changes |
| --- | --- | --- |
| A transformer reranker | On MassSpecGym's same-formula track (up to 256 isomers), top-1 is about 10 to 14% for fingerprint and contrastive models, 22.7% for the best joint-attention contrastive model (FLARE), 44.4% for ICEBERG 2.0 and 49.9% for GLACIER [paper]. GLACIER is a single-stage transformer over molecular graphs, MIT-licensed, about 1.3 ms per spectrum. | The reranker becomes a forward simulator. A generic cross-encoder trained from scratch on 276k structures is the riskier bet. The published checkpoints were trained on `[M+H]+` and `[M+Na]+` only, and in this competition they have added little [participant], so the gain depends on retraining. |
| A contrastive retriever as first stage | The best contrastive loss finds the truth in the top 20 of 256 isomers 46.5% of the time [paper]. Results above 60% on that benchmark are very likely artifacts; one seed paper (SpecBridge) is withdrawn. A fingerprint encoder goes from 9.6% to 53.8% top-1 on the same track when trained with simulator-generated spectra for PubChem structures [paper, audit Table 1]. | Usable only with a cut hundreds wide. The class-2 report now rates the simulated-spectra fingerprint encoder as co-equal with direct simulator reranking; both need the simulator first. |
| A transformer de novo generator | End-to-end spectrum-to-SMILES models reach 1 to 3% top-1 on MassSpecGym with the true formula given; the host's own tutorial notebook scores 0.000. Everything above 10% is a fingerprint predictor feeding a molecule language model pretrained on 10^8 or more unlabelled structures [paper]. | Fingerprint-and-formula-conditioned decoder, retrained. Worth building only if the fingerprint model is good on timsTOF; a go/no-go test is defined. |
| Several models | Class 1 is a nearest-neighbour problem plus a calibration problem. A tuned classical score tied a learned encoder in the one independent comparison found [paper, preprint]. | Class 1 can be classical scores plus gradient-boosted trees. A learned spectrum encoder there has to earn its place in a cross-instrument test. |

## What the public pipeline does

Added in the second pass. The Code tab was sorted by public score on 2026-10-08 and showed about 60 notebooks from 0.428 down to 0.406. This describes what other participants run so that its weak points are known; none of it is a recommendation. The full account, with the top-ten table, is in section 6 of the class 1 and class 2 reports and section 7 of the class 3 report.

**One lineage.** Everything at 0.40 and above combines:

- an engine by Ahmed Berat Özer ("v4n"): a spectrum-to-fingerprint network, a gradient-boosted ranker and an analog-based structure generator. Its source is not in the notebooks. It is imported from the Kaggle dataset `ahmedberatozer/casmi26-v4b-models`, which its author describes as non-commercial and whose code folder does not open signed out, so **no agent read it**;
- prvsiyan's analog-propagation engine, whose source is embedded in the notebooks and was read in full for its library search;
- a PubChem-only channel, a popularity prior, ICEBERG and GLACIER rescoring of same-formula candidates, and rank fusion of the two engines.

Forks differ in constants and post-processing: the popularity weight, a cap on same-formula candidates, rules that lock rank 1, the number of seeds. The only other lineages found are prvsiyan's engine alone (0.335 to 0.340) and the host's de novo tutorial (0.000).

**Library matching, as coded.**

- The library is the raw training file: all 2,539,608 rows, dimers included, no cleaning.
- It is keyed by the stored `inchikey14`, not the metric key. The final deduplication step canonicalises tautomers without first removing stereochemistry, which the metric has required since its update. The top notebook's log shows RDKit 2025.03.6, not the pinned release.
- Scoring is entropy similarity at 0.01 Da inside a 10 ppm neutral-mass window. Collision energy and instrument are ignored and a molecule's spectra are never merged.
- One hard gate decides class 1: the best similarity of any query spectrum to any library row is at least 0.9. There is no margin over the runner-up, no isomer check, no count of agreeing spectra, and no calibration. At that threshold a paper measured about 15% wrong exact-structure matches.
- When the gate fires, the newest forks force the ranker's first candidate to rank 1 without checking that it is the structure that matched.

**Generated structures, as coded.**

- They are scored by the same ranker in one list with database candidates. There are no reserved slots and no test for whether a molecule looks novel.
- They receive no popularity bonus while documented structures do, and well-documented PubChem candidates are interleaved at fixed slots or promoted to rank 1. Each of these rewards being catalogued, which a class-3 answer never is.
- GLACIER rescoring covers `[M+H]+` only.
- The generator alone is never measured. The only validation is a replay that removes the truth from the pool for 250 well-known natural products, and its author says the leaderboard did not confirm it.

**Candidates and ranking, as coded.**

- The main pool is about 711,000 structures (training plus COCONUT) within 10 ppm, with a 30 ppm fallback and no formula step. The second engine adds ChEBI and LIPID MAPS.
- A separate PubChem channel covers about 105M structures and is scored by fingerprint only. It keeps the top 5,000 by a partial fingerprint score plus the 200 most popular, then the best 25 outside the pool.
- The main ranker is four prebuilt LightGBM boosters over 160 features. How its negatives were built, and whether upstream scores were out-of-fold, is not visible; the authors say the models saw all of training.
- Simulator rescoring adds standardised ranker, ICEBERG and GLACIER scores inside same-formula groups and is switched off when library similarity is at least 0.9. In practice the top notebooks run only GLACIER on `[M+H]+` over the fused top 40; a code comment says ICEBERG cost 0.009.
- The popularity prior is 0.25 × (log of substance count + log of PubMed count), added to standardised scores.
- The final list comes from fixed slots (4, 8, 12, 16, 20) or promotion to rank 1 on hand-set thresholds, rank fusion of the engines, a cap of five per formula in ranks 8 to 25, and padding.

Weak points visible there:

- The setup cell installs the first RDKit wheel that an unordered file match returns, so a fork that attaches the 2025.3.6 wheel can compute keys with the wrong release.
- Thresholds were tuned on the 250 natural products the models were trained on.
- The merged-spectrum fingerprint branch is fed a constant collision energy.
- Silent error handling hid a wheel mismatch that had disabled both simulators.

**The authors' own evidence that their validation misleads.** Switching the forward models off for library hits left the public score at 0.404 either way. A promotion rule tuned to 0.718 on the replay lowered the leaderboard score. The public fingerprint model scores 89% top-1 on training structures and 42% on timsTOF natural products it was not fitted on.

**How deeply this was read.** The class 2 agent read the rank-1 notebook in full, including the second engine's embedded modules, and compared the others by cell hash, headers and configuration lines; it also sampled ranks 16, 21, 23, 27 and 42. The class 1 agent opened eight of the top ten and read the second engine's library code in full. The class 3 agent read the main cells of the rank-1 notebook in full and the others by function inventory. The first engine's own source was read by nobody.

## Component map

"Favoured" means the reports found clear evidence. "Open" means the options are close and the choice is yours.

| Component | Serves | Status |
| --- | --- | --- |
| Reference library keyed by the metric key, cleaned (dimers, adduct-mass mismatches, identical spectra with conflicting labels) | All | Favoured. Needs RDKit 2026.03.3, which cannot run on this machine. |
| Neutral mass from adducts; formula as a soft feature, never a hard filter | 2, 3 | Favoured. Formula accuracy from MS2 alone ranges from 19% to 95% across sources and is unmeasured on timsTOF. MetFrag's authors make the same point, which verifies your seed note. A participant found the precursor's M+1 isotope peak usable for about 41% of molecules, worth +0.011 MRR. |
| Library search engine | 1 | **Open**, with lower stakes after the second pass. Four options: classical entropy and cosine; DreaMS embeddings; your own contrastive encoder trained on `train.parquet`; MS2DeepScore 2. They can also all be features of one model. The class-1 agent now ranks a dedicated encoder last, because the ceiling on a better score is about 0.01. For DreaMS, only `ssl_model.ckpt` and `embedding_model.ckpt` are NIST-free; its fluorine and property heads were trained with NIST20. |
| Hit-confidence model: probability that a library hit is correct | 1, and routing for all | Favoured, and the clearest place to beat the public pipeline, which uses one hard threshold of 0.9. Nothing published does this for small molecules. |
| First-stage candidate cut from PubChem ∪ COCONUT | 2 | **Open.** Fingerprint encoder trained with simulated spectra; contrastive retriever with a wide cut; plain fingerprint predictor. After the second pass the first of these has the best clean published number (53.8% top-1 on the same-formula track), but it needs the simulator to exist first. |
| Forward simulator retrained on `train.parquet` for timsTOF, eV energies, all ten adducts, both polarities | 2, 3 | Favoured as the first class-2 build, as a hypothesis: no one has shown it pays on timsTOF. It has two uses, direct reranking and generating training spectra for the fingerprint encoder. GLACIER or ICEBERG is open. ICEBERG's code supports nine of the ten test adducts (all but formate); the limit of the published checkpoints is their training data. Training on private cloud compute is permitted by a host (741876), so cost is a money question, not a Kaggle quota question. |
| Fusion ranker over all scores, trained on out-of-fold scores, output calibrated | All | Favoured. Already universal in public notebooks; the gain is in fold-safe training and calibration. |
| Rule-based modification of top analogs into the low-value slots | 3 | Favoured as cheap and low-risk, with modest expectations. The public lineage already does a version of it. A new natural product's nearest earlier neighbour sits at a median Tanimoto of about 0.65, several edits away, and choosing the right regioisomer is hard [paper]. |
| Lookup in precomputed generated-structure libraries (the Pickaxe set held locally, the Tay et al. 67M set) | 3 | **Open.** Measure recall on genuinely novel structures first; decoys dilute ranking. |
| Fingerprint-and-formula-conditioned decoder | 3, with a class-2 side benefit | **Open.** Conditional on the fingerprint model's quality. Cheaper than the first pass said: MassSpecGym v1.5 ships 2.5M and 50M structure sets for pretraining, and the audit shows a 2.5M decoder within a few points of a 50M one. A wrong formula is costly: one preprint falls from 20.0% to 4.9% top-1 with predicted formulas. |
| Simulator-guided refinement of generated candidates | 3 | Last, and only gated to probable class-3 molecules (86 s per spectrum in FRIGID's full mode). |
| Popularity and natural-product-likeness priors | 2 | **Open**, and weaker after the second pass. Strong on benchmarks of famous compounds; the hosts co-authored a paper calling that a shortcut; CASMI 2016's own paper says metadata helps less for true unknowns. In the best-documented public notebook the prior lifted the PubChem channel from 40% to 93% top-1 on 250 famous natural products, and the leaderboard rewarded it only modestly. |

## Decisions that are yours

1. **Class-1 engine.** Classical only, or add a learned encoder. Settled by experiment 1 below. After the second pass this choice matters less than the confidence model does.
2. **Which forward simulator to retrain, and whether the training cost is affordable.** GLACIER is about eight times faster than ICEBERG at inference [paper]. Neither has been trained on timsTOF data by anyone public. A host confirmed that training on private cloud compute is allowed (741876).
3. **First stage for class 2, and what the simulator is for.** The class-2 agent's reading after the second pass: build the simulator first, use a simple wide first stage meanwhile, and expect the simulator's most valuable use to be generating training spectra for the fingerprint encoder, with direct reranking second. Experiment 4 below decides both.
4. **How far to go on class 3.** The class-3 agent's stopping rule: if a small retrained decoder gets under about 3% top-25 on date-held-out natural products, stop at analog modification and spend the effort on class 2.
5. **Whether to use priors at all**, and with what cap.
6. **Whether to ask the hosts** the open questions listed below. Posting is your call; no agent posted anything.

## Experiments that settle them, cheapest first

All need the official metric key, so they have to run on Kaggle or a Linux machine. Details and split designs are in each report's last section.

| # | Experiment | Decides | Source |
| --- | --- | --- | --- |
| 1 | Cross-instrument library test: timsTOF spectra as queries (the 250 `enveda-np-examples`, about 2,288 Enveda-180 structures also present in other libraries, the Dorrestein timsTOF rows inside `gnps`) against every non-timsTOF training spectrum. Compare entropy, cosine and DreaMS. | Class-1 engine | Class 1, §10 |
| 2 | Same queries with the true structure deleted from the library, to get best-wrong hits; train and calibrate the hit-confidence model. Report merged-ranking MRR at assumed class-1 shares of 10, 25 and 40%. | Routing | Class 1, §10 |
| 3 | Count PubChem + COCONUT isomers per formula for held-out natural products. | Whether "formula has no database isomer" is a usable class-3 signal | Class 3, §11 |
| 4 | Run the public MassSpecGym GLACIER checkpoint on `[M+H]+` timsTOF panels against full same-formula PubChem sets, then fine-tune on Enveda-180 `[M+H]+` and repeat. | Whether the simulator bet transfers to timsTOF, for both reranking and generating training spectra. Measure the gain against the existing ranker, not alone | Class 2, §10 |
| 5 | Recall of the truth at 100, 300 and 1,000 candidates for a fingerprint or contrastive first stage on mass-window pools. | Width of the cut | Class 2, §10 |
| 6 | Popularity prior, stratified by how well studied the true compound is, with a spectrum-masked control. | Priors | Class 2, §10 |
| 7 | Date split on PubChem (`CID-Date.gz`, 315 MB, not yet downloaded): test on structures first deposited after a cutoff, with the cutoff applied to the candidate pool, the analog seeds and any decoder corpus. Stratify by similarity to the nearest earlier structure. | Honest class-3 yield for analog modification, virtual libraries and a decoder | Class 3, §11 |
| 8 | Fingerprint similarity of the spectrum-to-fingerprint model on held-out timsTOF structures. FRIGID's curve has exact match near zero below 0.25 and common only above 0.75 [paper]. | Go or no-go for the decoder | Class 3, §11 |

Validation rules repeated by all three reports: hold out by the metric key across every library and check for zero self-matches; resample held-out molecules to the test's spectra count; never report a gain on the panel used to tune it (a participant measured a 2.8-fold inflation doing so).

## Host rulings found that are not yet in `competition.md`

Read on Kaggle on 2026-10-08. "Read by" lists which agents read the thread at the source. I have not edited `competition.md` or `discussion.md`; these belong there.

| Thread | Author | Ruling | Read by |
| --- | --- | --- | --- |
| [742274](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742274) | David Healey, host | Class 3 is absent from both PubChem and COCONUT. Empty entries in a guess list are discarded before ranking. | 1, 2, 3 |
| [745841](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745841) | David Healey, host | GLACIER and ICEBERG checkpoints trained on MassSpecGym, DreaMS, ChEBI and LIPID MAPS are fine. `train.parquet` can be treated as effectively open-source, including models and redistributed artifacts derived from it. He believes the final compliance check can remove teams from the leaderboard entirely. | 1, 2, 3 |
| [744338](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/744338) | David Healey, host | GLACIER and ICEBERG MassSpecGym checkpoints are fine. | 2 |
| [745604](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745604) | Marie Killian, host | DreaMS weights are allowed. | 1, 2 |
| [742991](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742991), [742193](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742193) | David Healey, host | MassSpecGym, and models trained on it and released under permissive licences, are fair game. NIST, METLIN and vendor libraries are to be avoided. | 2, 3 |
| [742265](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742265) | David Healey and Marie Killian, hosts | Open models trained on `train.parquet` are fair game. The live scorer equals the published metric. P100 GPUs are retired. | 2, 3 |
| [743234](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743234) | David Healey, host | COCONUT's own licence is sufficient. | 2 |
| [741844](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741844) | David Healey, host | For pretrained weights, the test is whether the training data's licence allows redistribution of derivatives. | 2 |
| [745832](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745832) | David Healey, host | Data on GNPS since about six months before the competition and not taken down is fair game even where its annotations came from matching against NIST. | 1, 2, 3 |
| [745758](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745758) | Marie Killian, host | No class breakdown will be given; the hosts hope there are enough novel structures to be worth working on. | 1, 2, 3 |
| [745715](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745715) | Kaggle staff | No ID overlap between the placeholder test and the rerun test; the test set is small, so do not read noise as signal. | 1 only; the page stayed blank for agent 2 |
| [746954](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/746954) | Kaggle staff | The rerun test data was updated to fix an electron-mass error in some peak masses, and all submissions were rerun. | 1, 2, 3 |
| [743395](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743395) | David Healey, host, replying to a participant | A participant traced a positive-mode offset of about 0.5 mDa to Enveda-180's calibration code. The host replied that they were finding which test spectra were processed with that version; the fix above followed. Nothing says `train.parquet` was corrected. It does not matter at a 0.01 Da tolerance; it does for ppm-level fragment-formula work. | 1 (second pass) |
| [746878](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/746878) | Kaggle staff | The metric now removes stereochemistry before canonicalisation, applied retroactively. Already reflected in `competition.md`. | 1 (second pass) |
| [741876](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741876) | David Healey, host | Competition training data may be uploaded to private cloud storage, trained on there, and the weights brought back. | 2 (second pass) |
| [743236](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/743236) | David Healey, host | `train.parquet` is a compilation of open-source databases, so models trained on it can be open-sourced. Winning solutions should be open-sourced. Private datasets rebuilt from public sources "seem acceptable". The test data, when released, will be non-commercial. | 2 (second pass) |

Still unanswered by a host when read: the ICEBERG PubChem atlas (745134), non-commercial inputs and Kaggle datasets (745615, 745072), FRIGID's CC BY-NC checkpoints (746430), and a participant's question on whether the hidden test has 1,500 or 2,500 spectra and whether the public/private split is balanced by class (745103).

One tension the class-2 agent noted: METLIN is named as something to avoid, yet CFM-ID 4, which a participant says was trained on METLIN, was cleared on the assumption that its authors may distribute the weights.

Questions only a host can answer, collected from the three reports:

- Which libraries define class 1, and is every class-1 structure present in `train.parquet`?
- What are the PubChem and COCONUT snapshot dates behind the class-3 definition?
- May the TIMS-Bench plant natural-product spike-in (45 compounds on timsTOF, from Enveda and the Dorrestein lab) be used, given that the same Zenodo record contains a NIST-derived library file?
- Are structure-only corpora such as the SAFE-GPT set or the Tay et al. generated library acceptable?

## Discrepancies and things to treat with care

- **ICEBERG on the MassSpecGym same-formula track:** 44.4% top-1 in the GLACIER paper, 36.2% in the audit paper (which imputes collision energies). The 36.2% pipeline is documented; which pipeline produced 44.4% is still unresolved.
- **Simulators: benchmark against competition.** The same-formula benchmark puts simulators three to four times ahead of fingerprint and contrastive rankers. In this competition one team measured ICEBERG as a ranker feature at +0.0015 MRR, public notebooks report +0.006 to +0.013 per simulator in single submissions, and the top notebooks switch ICEBERG off. The benchmark checkpoints cover two adducts on other instruments, so this does not refute the retraining hypothesis; it means the hypothesis is untested.
- **Public notebook scores.** The first pass read them at different times as 0.41 to 0.43. Sorted by score in the second pass, the top was 0.428. The class-2 agent also read the leaderboard top at 0.481 and the 50th team at 0.434. Treat the public floor as about 0.42; differences of 0.005 are inside the noise participants measured (about 0.016 standard error on the public subset), as the identical-code scores show.
- **Hidden test size:** the data page says about 1,500 spectra; the launch press release says roughly 2,500. A participant asked the hosts which is right (745103); no reply when read.
- **Class shares** are unknown. The "16%" for class 1 comes from a library-only submission scoring 0.151 divided by a simulated 0.93; the same forum reply concedes that the 45% and 39% quoted for classes 2 and 3 do not follow from its arithmetic. The earlier 0.275 probe used the pipeline's best library-derived candidate, which need not be an exact match, so it overstates class 1.
- **How class 1 was labelled** is unknown. In CASMI 2016, where one of the present hosts won a category, the challenge set was defined by excluding anything with a MassBank match above 0.85 similarity. If 2026 was labelled similarly, the label rests on a library set and threshold we cannot see.
- **Two de novo headline numbers are unverified.** CoRe-Gen's 20.0% and the line-graph diffusion paper's 23.9% top-1 on MassSpecGym both rest on a released encoder checkpoint that the audit could not reproduce; with its authors' own encoder CoRe-Gen scores 1.23%. FRIGID at 18.3% remains the reference.
- **Two FRIGID-related retrieval figures** come from different rows of the audit's table: 53.8% for a fingerprint encoder trained mostly on simulated spectra (class-2 report) and 45.3% for generative retrieval (class-3 report). In the second pass the class-2 agent checked the rendered table and found the 53.8% row is not among those the audit greys out as affected by an evaluation issue.
- **GLMR's 64 to 68%** matches the design of a baseline the audit shows falling from 63.9% to 7.6% once SMILES formatting is made uniform, and GLMR's paper does not describe canonicalisation. The audit does not name GLMR; the link is the class-2 agent's inference.
- **An unverified premise from my own brief.** I told the agents that CSI:FingerID and MIST weights were trained wholly or partly on NIST. Two passes could not confirm it. MIST's and msbuddy's READMEs do not state their training data; MIST-CF's paper does not say which variant was released, and one variant includes NIST20; the SIRIUS terms page returned an error twice, and its documentation says the web-service features need an account and licence. Treat all of these as unknown, which still means do not use the released weights. FIORA is MIT and its README says version 1.0 was trained on MSnLib.
- **MS2Mol and EnvedaDark** (the hosts' de novo paper and its 226 novel natural products) were read only through search extracts and a press article, because ChemRxiv blocked the preprint. The inference that class 3 was assembled the same way is the class-3 agent's judgement; a participant makes the same guess in thread 745029.
- **The NIST20 remark attributed to FlexMS** in your notes was not found in the 100,000 of 135,000 characters the class-2 agent read. What it found is that the benchmark excludes NIST for its commercial restrictions.

## Spot checks

Done by me at the source on 2026-10-08:

- **SpecBridge is withdrawn.** The arXiv listing for 2601.17204 shows version 3, dated 2026-03-03, marked withdrawn by Yinkai Wang.
- **The audit paper exists and two hosts are authors.** arXiv 2606.19624, "MassSpecGym in the Wild", 15 authors including Ivy Lightheart and David Healey. Its abstract says at least 17 of 26 papers reporting MassSpecGym results have evaluation issues.
- **GLACIER's numbers match the class-2 report.** arXiv 2606.29161 version 2 (revised 2026-10-05), Table 1, same-formula track top-1: GLACIER 49.88% with contrastive fine-tuning and 48.49% without, ICEBERG 2.0 44.35%, MARASON 34.03%, FraGNNet 31.93%. Same-mass track: GLACIER 69.95%, ICEBERG 2.0 63.95%. Table 3: 1.3 ms per spectrum against 10.8 ms. I read the first 100,000 of about 157,000 characters; the page did not say which adducts the MassSpecGym checkpoint supports.
- **MetFrag relaunched:** I could not read it (the publisher redirected to a login). The class-2 agent later read it through Europe PMC and verified the warning; that is its reading, not mine.

## What was not read

State after the second pass.

- **The first engine's source.** It sits in a Kaggle dataset whose nested files do not open signed out, so its library search, its ranker's full feature list and training rows, and its generator were read only through what the notebooks call and print, plus the dataset's manifest. Reading it would need a signed-in session, which the agents were told not to use.
- **Notebooks.** The rank-1 notebook and the embedded second engine were read in full. The rest of the top ten were compared by cell hash, headers, configuration lines and targeted reads, not line by line. Below rank 10, five were sampled; ranks 11, 13 to 15, 17 to 20, 22, 24 to 26 and 28 to 30 were not opened.
- **Kaggle threads.** Every thread on the earlier unread list has now been read by at least one agent.
- **Still blocked:** ChemRxiv sits behind a bot check the agents did not interact with, so the Enveda-180 preprint and the MS2Mol preprint remain unread; that leaves the exact-match figure on EnvedaDark, and whether EnvedaDark is public, unknown. No PRISM paper was found. The DSTA report still returns 403. The SIRIUS terms page returned an error twice.
- **Unread on both passes:** the two recommender-system references on your list (one PDF could not be converted to text, the other URL returned 404).
- **Abstract or search summary only:** King et al. 2022, SpecEmbedding and MSBERT (neither reports a cosine or entropy baseline on its split), DeepSPInN, Spectra to Structure, MolRGen, OMG, VInSMoC, MetFrag with statistical learning, BUDDY, FraGNNet, the FIORA paper. CLERMS could not be verified. No FraGNNet code or licence was found.
- **Partly read:** long papers were read to the first 100,000 characters, which loses appendix tails. That left GLACIER's training compute and the adduct list of its MassSpecGym checkpoint, and FRIGID's encoder-training section, unextracted.
- **Numbers that exist only in figures:** DreaMS's library-retrieval result, Hoang et al.'s per-vendor scores, the audit's leakage figure.
- **Licences checked in the second pass:** matchms, Spec2Vec and MS2Query code are Apache-2.0; MSBERT and FIORA are MIT; SIMBA's public weights are CC BY-NC 4.0 and ModiFinder is academic-only, so neither is usable; BioTransformer is LGPL but says commercial use needs permission; MINE-Database is MIT. **Still unchecked:** the Tay et al. dataset on figshare (403), RetroRules, the per-file licences of MassSpecGym v1.5's pretraining sets, and the Kaggle datasets other than the core engine's.

## Your seed list: status of every link

From `CASMI 2026 Relevant Papers.md` (2026-10-08). Status is after both passes. Long papers were read to the first 100,000 characters, so appendix tails may be missing.

### Benchmarks and past CASMI contests

| Seed | Status | Finding |
| --- | --- | --- |
| [MassSpecGym](https://arxiv.org/html/2410.23326v3) | Read by all three | No library-matching baseline; 98% Orbitrap or QTOF; only `[M+H]+` and `[M+Na]+` spectra, about half without collision energy. Its own SMILES and SELFIES transformer baselines score 0.00% on de novo. Many later leaderboard numbers are corrected by the audit, arXiv 2606.19624, which also releases MassSpecGym v1.5. |
| [CASMI 2016 automated methods](https://research.aalto.fi/en/publications/critical-assessment-of-small-molecule-identification-2016-automat/) | Read (classes 1 and 2, second pass) | Best automated top-1 just over 30% without metadata, about 70% with; the paper itself says metadata helps less for true unknowns. The challenge set was defined by excluding anything with a MassBank match above 0.85. Tobias Kind, now a host, won the full-information category with MS-FINDER plus library search. |
| [CASMI: And the Winner is ..](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3901266/) | Abstract and library-related paragraphs (class 1, second pass) | Concludes that no automated method could compete with spectral searching when the compound was in a library. |
| [FingerID on CASMI](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3901273/) | Read (class 2, second pass) | Historical; the class-2 report draws no finding from it. |
| [MIST-CF](https://arxiv.org/pdf/2307.08240) | Full text (class 2, second pass) | 74.1% top-1 formula accuracy on NPLIB1 from MS2 alone against 48% for SIRIUS, positive mode only, weaker on rarer adducts. Per the audit, a leak-free version gets 50.5% top-1 and 73.2% top-5 on MassSpecGym. The paper does not say which variant was released, and one variant includes NIST20. |

### Retrieval and reranking

| Seed | Status | Finding |
| --- | --- | --- |
| [What are we optimizing for?](https://arxiv.org/pdf/2602.16507) | Main text and Table 1 read (class 2); preprint | Best loss (Emb-Cos) reaches 13.6 / 26.3 / 46.5% at top 1 / 5 / 20 on the same-formula track. Temperature matters greatly. Good guidance for a first stage, weak as a final ranker. |
| [JESTR](https://arxiv.org/pdf/2411.14464) | Main text and tables (class 2, second pass) | 11.8% top-1 on the same-formula track. Honest, but weak on isomers. |
| [SpecBridge](https://arxiv.org/pdf/2601.17204) | Read; **withdrawn 2026-03-03** | Do not plan around its 84.7%. The audit showed the same design scoring 82.4% from SMILES formatting alone and 6.7% once that was removed. |
| [DreaMS record](https://zenodo.org/records/13843034) and [documentation](https://dreams-docs.readthedocs.io/) | Record, tutorial and the full paper read (class 1, second pass) | The seed record is the MIT code archive; the weights are in Zenodo 10997887 under CC BY 4.0, host-approved twice. The embedding model was fine-tuned on about 25,000 MoNA spectra with no NIST20; the fluorine and property heads used NIST20, so only `ssl_model.ckpt` and `embedding_model.ckpt` are NIST-free. Tied plain cosine for library top-1 in one independent preprint. The tutorial does not filter by precursor mass. |
| [Spectral entropy](https://pmc.ncbi.nlm.nih.gov/articles/PMC11492813) | Full text (class 1) | Best of 43 scores (AUC 0.958) and best across instrument types. Even at a 0.9 threshold about 15% of exact-structure matches are wrong because of isomers. |
| [MetFrag relaunched](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4732001/) | Abstract, introduction and candidate-selection methods read through Europe PMC (class 2, second pass) | **Your note is verified.** The paper says selecting candidates by formula risks losing the correct one when the formula is uncertain, and that an exact-mass search can be more appropriate. |
| [MetFrag with statistical learning](https://pmc.ncbi.nlm.nih.gov/articles/PMC6612146) | Search summary on both passes | 5 to 21 of 87 top-1 on CASMI 2016, as in your note. Participants here report a small replicated gain from a simple fragmenter (+0.023 MRR on held-out panels). |
| [OTTO two-stage template](https://towardsdatascience.com/building-a-recommender-system-using-machine-learning-2eefba9a692e), [RecTour 2024](https://ceur-ws.org/Vol-3886/challenge2.pdf) | **Unread on both passes** (URL returned 404; PDF could not be converted to text) | The class-2 report keeps the gradient-boosted fusion and treats negative count as a hyperparameter, without having read these. |

### De novo generation

| Seed | Status | Finding |
| --- | --- | --- |
| [DiffMS](https://arxiv.org/html/2502.09571v1) | Full text (class 3) | 2.30% top-1, 4.25% top-10 on MassSpecGym, confirming your note. Superseded. |
| [FRIGID](https://proceedings.mlr.press/v306/bohde26a.html) | Full text with appendices | 18.3% top-1 with simulator refinement, 16.1% without, true formula given. Its ICEBERG was trained only on benchmark training splits, no NIST. Code Apache-2.0; released checkpoints are CC BY-NC 4.0 and unruled, so retrain. |
| [FOAM](https://arxiv.org/html/2602.07709v1) | Full text | 1.50% top-1, 10.28% top-10 on MassSpecGym: the search reaches the truth but cannot rank it first. About three minutes per molecule. |
| [ICEBERG](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12154671/) | First half read (class 2, second pass); it is the PubMed Central copy of the ICEBERG 2.0 preprint | MassSpecGym-trained checkpoints are host-approved and published under CC BY 4.0 (Zenodo 18502041). NIST-trained checkpoints are prohibited. Trained on Orbitrap HCD only; its authors say other instruments need retraining. The code supports six positive and four negative adducts, nine of the test's ten, and takes energy in eV. |
| [MSNovelist](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9262714/) | Full text | Historical. AGPL-3.0 and tied to SIRIUS; scores 0% on MassSpecGym when re-benchmarked. |
| [Test-time tuned language models](https://arxiv.org/html/2510.23746v1) | Full text | 2.77% top-1 on MassSpecGym. Pretrained on spectra simulated with ICEBERG and SCARF, so treat as NIST-derived. |
| [MS-BART](https://arxiv.org/pdf/2510.20615) | Full text | 1.07% top-1; 47.6% with true fingerprints, which shows the fingerprint is the bottleneck. No licence on code or weights. |
| [Dual-stream line graph diffusion](https://arxiv.org/pdf/2605.07048) | Read (class 3, second pass) | Reports 23.89% top-1 and 33.08% top-10 on MassSpecGym, but initialises from a released encoder checkpoint the audit could not reproduce. Treat as unverified. |
| [Off-the-shelf LLMs with chain-of-thought](https://arxiv.org/html/2601.06289) | Full text | 0.00% top-1 and top-10 for four LLMs with the formula given. Rules the approach out. |

### RL for structure elucidation

| Seed | Status | Finding |
| --- | --- | --- |
| [DeepSPInN](https://pubs.rsc.org/en/content/articlelanding/2024/dd/d4dd00008k), [Spectra to Structure](https://chemrxiv.org/engage/chemrxiv/article-details/61b9b0a87f367e767d53a9a9), [MolRGen](https://arxiv.org/pdf/2603.18256) | Abstracts only (class 3, second pass; full texts returned 403) | Your reading is confirmed. DeepSPInN and Spectra to Structure work on IR and NMR for molecules under ten heavy atoms from simulated spectra; MolRGen is not about spectra. The one RL result on MS/MS with a MassSpecGym number is OMG at 2.42% top-1. |
| [DSTA RL report](https://dsta.gov.sg/staticfile/ydsp/projects/files/reports/Chemical_Structure_Elucidation_CSE_from_Tandem_Mass_Spectrometry_and_Chemical_Formula.pdf) | **Could not be read** on either pass (403 by fetch and in the browser) | |

### Resources and licensing

| Seed | Status | Finding |
| --- | --- | --- |
| [COCONUT 2.0](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11701633/) and [licence page](https://coconut.naturalproducts.net/about) | Paper mostly read (class 2, second pass) | The paper states no database licence; the download page states CC0. A host ruled that COCONUT's own licence is sufficient (743234), and that class 3 excludes COCONUT (742274). |
| [FlexMS](https://www.alphaxiv.org/abs/2602.22822) | First 100,000 of 135,000 characters (class 2, second pass) | The remark that ICEBERG and SCARF weights cannot be distributed because of NIST20 was **not found** in that portion. What was found: the benchmark excludes NIST for its commercial restrictions. |
| [CASMI 2026 launch announcement](https://www.webull.com/news/15582421858583552) | Full text | Test set built on Enveda's isolation and profiling platforms; says roughly 2,500 spectra. Nothing on class proportions. |

### Notes section of your list

| Item | Status | Finding |
| --- | --- | --- |
| MIST (Goldman et al., 2023) | [Repository](https://github.com/samgoldman97/mist) README read | MIT code with its own sub-formula labelling, so SIRIUS is not required. Training data of the released weights is not stated; do not use them. |
| SIRIUS 4 and CSI:FingerID | Version 6 documentation read; the terms page returned an error twice | The web-service features, CSI:FingerID among them, need an account and licence, so they are unusable offline. The client's own licence is not stated in the documentation read. |
| The Kaggle thread you could not read | Thread [745070](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745070) read by all three agents | A participant's sketch: annotate peaks with fragment formulas, then assemble a structure, iterating between precursor and fragments. One screenshot example, no score. The images are not exposed as text. |

## Sources the agents added that matter most

Full source tables with read status are at the end of each report.

- [MassSpecGym in the Wild](https://arxiv.org/abs/2606.19624) (ICML 2026): the audit, co-authored by two hosts. Corrected leaderboards and the reasons published numbers inflate.
- [GLACIER](https://arxiv.org/abs/2606.29161) and [ICEBERG 2.0](https://www.biorxiv.org/content/10.1101/2025.05.28.656653v1), with code in [coleygroup/ms-pred](https://github.com/coleygroup/ms-pred) (MIT) and MassSpecGym ICEBERG checkpoints on [Zenodo 18502041](https://zenodo.org/records/18502041).
- [FLARE](https://www.biorxiv.org/content/10.64898/2026.01.27.702086v1): the best contrastive ranker found.
- [MS-GPT](https://arxiv.org/abs/2607.23607), [CoRe-Gen](https://arxiv.org/abs/2605.12980), [MARLIN](https://arxiv.org/abs/2607.04774), [MIST + MolForge](https://arxiv.org/html/2508.04180): the fingerprint-conditioned decoder family. MARLIN is the only one evaluated without the true formula.
- [TIMS-Bench](https://www.biorxiv.org/content/10.64898/2026.05.23.724673v1.full), with [data](https://zenodo.org/records/20816379) and [code](https://github.com/enveda/tims-bench): Enveda's own timsTOF annotation benchmark and thresholds. Its main library file includes NIST23 and must not be used.
- [LSM-MS2](https://arxiv.org/abs/2510.26715): useful only for its table comparing cosine, DreaMS and a learned model on library search.
- [Che et al., formula and structure prediction compared](https://arxiv.org/abs/2601.00941): SIRIUS formula accuracy from MS2 alone.
- [Tay et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10199072/): the 67M generated natural-product-like structures.
- [CASMI 2022 results](https://fiehnlab.ucdavis.edu/casmi/casmi-2022-results): the closest past analogue to class 2; best entries at 25 to 29% correct structures.
- [enveda/enveda-180](https://github.com/enveda/enveda-180): acquisition and curation details for the timsTOF half of training.

Added in the second pass:

- MassSpecGym v1.5's 2.5M and 50M structure pretraining sets (released with the audit, dataset card licence MIT): a ready-made corpus for a fingerprint-conditioned decoder.
- The matchms library-cleaning paper (J Cheminform 2024, [PMC11285329](https://pmc.ncbi.nlm.nih.gov/articles/PMC11285329/)) and the Spectraverse curation paper: concrete cleaning steps and counts, summarised in the class 1 report.
- Pye et al. (PNAS 2017), Enveda's Hart et al. on plant chemical space, and ModiFinder: how close a new natural product sits to known ones, and how hard the modification site is to locate. Summarised in the class 3 report.
- Kaggle notebook by dmitriigluzdov ([CASMI 26: From Spectra to Structures](https://www.kaggle.com/code/dmitriigluzdov/casmi-26-from-spectra-to-structures), 0.411): the best-documented public notebook and the only one with a real validation protocol.
