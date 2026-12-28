# Contributing

Thank you for helping computers read Javanese and Sundanese script. Wrong readings with the image
attached are as valuable as code: open a "Wrong reading" issue.

## Set up

```bash
git clone https://github.com/ziii08/aksara-ocr.git && cd aksara-ocr
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"            # add ",train" for TensorFlow, ",eval" for the NusaAksara fetcher
python tools/fetch_models.py       # models for Lens, the CLI and the end-to-end tests
pytest && ruff check .
```

## Workflow

1. For anything bigger than a small fix, open an issue first so we can agree on the approach.
2. Branch from `main`: `<type>/<short-description>`, e.g. `fix/sunda-space-at-cut`, `feat/jawa-space-class`.
3. Keep a pull request to one concern. Separate refactors from behaviour changes.
4. Fill in the pull request template, including before/after numbers for anything that changes
   what the OCR reads (docs/EVALUATION.md).
5. CI must pass: lint, tests, label lint, commit messages, pull request title.
6. A maintainer reviews; pull requests are **squash-merged**, so the title becomes the commit on `main`.
   Large multi-commit work whose commits each stand on their own may be rebase-merged instead.

## Commit messages

We use [Conventional Commits 1.0.0](https://www.conventionalcommits.org/en/v1.0.0/):

```
<type>(<scope>): <description in the imperative, lower case, no period, ≤ 72 chars with the prefix>

<body: what and why, wrapped at 72; numbers if behaviour changed>

<footers: Closes #12, BREAKING CHANGE: ..., Co-authored-by: ...>
Signed-off-by: Your Name <you@example.org>
```

| Type | For |
|---|---|
| `feat` | a new capability (MINOR version) |
| `fix` | a bug fix (PATCH) |
| `perf` | faster or smaller without changing results |
| `refactor` | code change without behaviour change |
| `data` | training data, corpora, fonts, generator settings |
| `model` | a new or retrained model set |
| `docs`, `test`, `build`, `ci`, `chore`, `style`, `revert` | as usual |

Scopes: `core`, `orthography`, `pipeline`, `lens`, `training`, `data`, `fonts`, `eval`, `tools`, `docs`,
`ci`, `deps`, `release`, `jawa`, `sunda` (several: `fix(pipeline,lens): ...`).
A change that breaks the CLI, the Python API, the model file format or the label layout gets a `!`
(`feat(training)!: add a space class for Jawa`) and a `BREAKING CHANGE:` footer.

Make commits atomic: each one builds, passes the tests and does one thing. Check your branch with
`python tools/check_commits.py origin/main..HEAD`.

## Sign your work (DCO)

Every commit must carry a `Signed-off-by:` line (`git commit -s`). By adding it you certify the
[Developer Certificate of Origin 1.1](https://developercertificate.org/): that you wrote the
change or otherwise have the right to submit it under the project's license. Contributions are
licensed under Apache-2.0 (section 5 of the license); there is no CLA. Dependabot pull requests
are the only exception to the sign-off check.

## Code style

- Python ≥ 3.10, `ruff check .` (line length 140), type hints on public functions.
- Comments say *why*, with the measurement that justified a choice when there is one.
- Lens UI text is Indonesian with English beside it, in the `TEXTS` table of `lens/index.html`; code, comments and docs
  are English.
- Tests for new rules and functions in `tests/`; end-to-end tests skip themselves without models.

## Data and models

Read [docs/DATA.md](docs/DATA.md) before adding data. In short: redistributable sources only, with
attribution; **NusaAksara is evaluation-only** and must not reach training in any form; no private
photos; text must pass `tools/lint_labels.py`. A new model set needs a model card update and the
numbers from docs/EVALUATION.md.

## Releases

Maintainers tag `vX.Y.Z` on `main`, move the `Unreleased` section of CHANGELOG.md under the new
version, and attach model files to the GitHub release with their SHA-256 in `aksara_ocr/download.py`.
