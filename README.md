# Enveda CASMI 2026

Workspace for [Enveda CASMI 2026 — Molecule ID From Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra): predict up to 25 ranked molecular structures per molecule from LC-MS/MS spectra.

This repository provides competition and data references and a data snapshot manifest. No predictive model or scored baseline is implemented. The supplied starter notebook reportedly scores 0.00 and was used only to document input and output interfaces.

## Contents

| File | Purpose |
| --- | --- |
| [AGENTS.md](AGENTS.md) | Concise project guidance for coding agents. |
| [CLAUDE.md](CLAUDE.md) | One-line `@AGENTS.md` import so Claude Code loads the same guidance. |
| [competition.md](competition.md) | Competition facts, metric, submission contract, rules summary, dates, prizes, sources, and verification status. |
| [data.md](data.md) | File schemas, library provenance, hidden-test description, licences, curation caveats, and notebook interfaces. |
| [data-manifest.json](data-manifest.json) | Observed file sizes, hashes, schemas, and descriptive counts. |
| [discussion.md](discussion.md) | Attributed participant observations; not official rules or reproduced results. |
| [.gitignore](.gitignore) | Excludes data, credentials, environments, model weights, and generated artifacts. |
| [.gitattributes](.gitattributes) | Consistent text line endings. |

Only directories with actual content are created. There are no placeholder model, test, or experiment directories.

## Verification status

The official overview, data page, rules, metric notebook, and the four cited discussion threads were read directly on Kaggle on **2026-10-08** and the reference documents were reconciled against them. The same day, the files downloaded on 2026-09-29 were re-hashed and re-inspected, and every value in the data manifest was reproduced. The files were not downloaded again, so the manifest is confirmed against the local copy only.

## Local data

The downloaded `train.parquet`, `test.parquet`, and `sample_submission.csv` belong in ignored `data/raw/`. Their initial inspection used Python 3.11, KaggleHub 1.0.2, and PyArrow 25.0.1; versions and file hashes remain in `data-manifest.json`. The one-time scripts and their dependency file were removed after setup. The manifest is an inspection snapshot, not an automated check. Visible-test integrity checks do not establish hidden-test statistics or model quality.

Any scoring environment must reproduce the [official metric](competition.md#official-metric-implementation) with RDKit **2026.03.3**. Any submission environment must execute offline within Kaggle's nine-hour limit.

## Agent instructions

`AGENTS.md` is the single shared guide. `CLAUDE.md` is a regular file containing the import line `@AGENTS.md`, which is the approach Anthropic's [Claude Code memory documentation](https://code.claude.com/docs/en/memory#agents-md) recommends over a symlink when anyone works on Windows: Git there checks a committed symlink out as a one-line text file, which would replace the instructions. Edit `AGENTS.md` for shared guidance and add Claude-only notes below the import.

The guide keeps persistent instructions focused on project-specific constraints and routes to the detailed references when relevant, in line with that documentation and with OpenAI's [Rethinking skills and prompts for GPT-6 Astra](https://developers.openai.com/blog/rethinking-skills-and-prompts-for-gpt-6-astra).

## Provenance and licensing

The [MIT license](LICENSE) covers this repository's own code and documents. Kaggle competition data is licensed CC BY-NC 4.0 and may not be redistributed under the competition rules; source-library datasets and external models retain their own terms. Downloading them does not relicense them under this repository's license. Source status and unresolved discrepancies are documented in the reference files.
