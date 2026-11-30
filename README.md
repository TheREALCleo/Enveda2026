# Enveda CASMI 2026: branch `asu-enveda-pipeline`

Kaggle competition: [Molecule ID From Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra).
For each molecule, predict up to 25 ranked structures (SMILES) from its mass spectra.
The final submission deadline is 14 Dec 2026, 23:59 UTC.

This branch holds Asu's notes and the list of public resources that Asu uses.
It holds no code and no competition data (see "Rules").

## The 3 datasets

| Dataset | Who can see it | What it holds | Use |
|---|---|---|---|
| 1. Public: the competition files | All teams | `train.parquet`: 2,539,608 spectra with the true structure. `test.parquet`: 400 placeholder molecules, taken from the training data. `sample_submission.csv`. | Train the models. Check the input and output format. |
| 2. Private: our practice pack | Only our team (a private Kaggle dataset) | Practice tests with known answers. Example: `clean0` has 233 molecules (599 timsTOF spectra) from the public Enveda-180 release. These molecules are not in `train.parquet`. | Score a change before we submit it. |
| 3. Hidden: the final test | Nobody. Kaggle puts it in when it runs the notebook again for the score. | About 400 molecules, about 1,500 timsTOF spectra, mass 157 to 1,159 Da. | Gives all scores. About 31% of the molecules give the public leaderboard. About 69% give the private leaderboard, which decides the final rank. |

The visible `test.parquet` is only a placeholder.
Do not tune anything to its molecules.

## Rules

- Do not commit competition data. Its licence (CC BY-NC 4.0) does not allow redistribution.
- Do not share competition code privately with a different Kaggle team. We add code to this branch only after a team merge. The team merge deadline is 7 Dec 2026, 23:59 UTC.
- Use only resources that all teams can get free. The list is in [RESOURCES.md](RESOURCES.md).
- Open-source code in a submission must have an OSI licence that allows commercial use.

## Files

| File | What it holds |
|---|---|
| [RESOURCES.md](RESOURCES.md) | The public notebooks, datasets and outside data that Asu uses, with licence and rule status |
| [competition.md](competition.md) | Metric, submission format, rules, dates |
| [data.md](data.md) | File columns, hidden test facts, licences |
| [discussion.md](discussion.md) | Notes from the Kaggle discussions |
