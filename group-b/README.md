# CASMI 2026 Molecule Ranker: Group B team repo

DATA 266 group project, entry in the Kaggle competition
[Enveda CASMI 2026 - Molecule ID From Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra).
For each unknown molecule, return up to 25 ranked candidate structures from its MS/MS spectra.
Metric: MRR@25 on the tautomer-canonical InChIKey14.

**This is the shared team repo. Only finished work goes here.** Experiments stay in your own
private repo or branch until they meet the bar in [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Start here
0. **New member?** Your kickoff note: `docs/kickoff/<name>.md`.
1. [`docs/TEAM_PLAN.md`](docs/TEAM_PLAN.md): the four tracks, common setup, timeline, how to submit.
2. Your own `members/<name>/README.md`: your track and checklist.
3. [`CONTRIBUTING.md`](CONTRIBUTING.md): branches, pull requests, and what counts as finished.
4. [`docs/CHARTER.md`](docs/CHARTER.md) and [`docs/RULES_CHECK.md`](docs/RULES_CHECK.md): the rules we follow.

## Team (Kaggle team of 4)
| Member | Track | Experiment IDs |
|---|---|---|
| Nikhil | 1. Spectrum encoder + library search + re-ranker; blend, submissions, report | NK-xx |
| Shibin | 2. In-silico fragmentation scoring; team error analysis | SB-xx |
| Manjot | 3. Contrastive spectrum-molecule model | MK-xx |
| Saket | 4. Pretrained spectrum embeddings (DreaMS) | SK-xx |

Track owners are proposed in `docs/TEAM_PLAN.md` section 2 and confirmed by Nikhil.

## Scoreboard (Kaggle public)
| Best | Experiment | Date |
|---|---|---|
| 0.286 | NK-08: NK-06 + weak PubChem doc prior (D 0.1, no pool addition; best) | 2026-11-30 |
| 0.275 | NK-06: NK-05 + structure prior (post hoc; below Nikhil's 0.300 bar) | 2026-11-29 |
| 0.262 | NK-07: NK-06 + PubChem doc prior + PubChem pool (offline gain did not carry over) | 2026-11-29 |
| 0.265 | NK-05: NK-04b x3 + library analog score | 2026-11-27 |
| 0.250 | NK-04b x3 ensemble, train + COCONUT pool (reference) | 2026-11-25 |

Full history: [`docs/submissions.md`](docs/submissions.md). Leader about 0.55.

## Layout (full map and naming rules: [`docs/STRUCTURE.md`](docs/STRUCTURE.md))
```
shared/          code everyone uses: split, metric, tautomer key, candidates, proxy, predictions
tools/           evaluate.py (team scorer), new_experiment.py, kaggle/ submission checkers
tests/           unit tests for shared/ and the Kaggle tools (data tests skip without data/)
members/<name>/  README, requirements.txt, src/, configs/, reports/, notebooks/, kaggle/ (same for all)
final/           the team blend and the final Kaggle notebook (built 12-10 to 12-12)
docs/            plan, charter, rules check, experiment log, submission log, design
data/            competition data, git-ignored, never committed
```

## Start an experiment
```
python3 tools/new_experiment.py shibin SB-01 "rule-based fragmentation score"
```

## Rules that apply to this repo
- **Private repo, Group B only.** Never share code or predictions with any other Kaggle team, Group A included (Kaggle rules 3.5d, 3.6a).
- **No competition data, outputs, weights or credentials in git.** CI blocks the common cases, but you are responsible.
- **Write only in your own `members/<name>/` folder.** Changes to `shared/`, `tools/`, `docs/` (except your own log rows) and `final/` go through Nikhil.
- **Every merge to `main` is a pull request.** No direct pushes.
- **Tell Nikhil before any Kaggle submission.** The team has 5 per day, shared.

## Run the tests
```
python3 -I tests/test_mrr.py
python3 -I tests/test_validate_submission.py
uv run --with polars --with pyarrow --with numpy python -I tests/test_valab.py   # data parts need data/raw/
```
