# Nikhil: Track 1 (spectrum encoder + library search + re-ranker)

Also: final blend, submissions, report. Full plan: `docs/TEAM_PLAN.md` section 5, Track 1.

## Finished and in this repo
| ID | What | Public score | Code |
|---|---|---|---|
| PM-00b | Mass-error sanity scorer (floor) | 0.108 | `kaggle/_sanity_main.py`, `kaggle/sanity/` |
| NK-01 | Spectrum -> Morgan-2048 fingerprint MLP | 0.126 (course baseline) | `kaggle/_nk01_main.py`, `kaggle/nk01/` |
| NK-04b | Peak-set transformer, 3 seeds, train + COCONUT pool | **0.250** | `kaggle/_nk03_main.py`, `kaggle/nk03/` |

## Code here, not yet scored
| ID | What | Status |
|---|---|---|
| NK-05 | NK-04b + spectral-library analog score | QA passed locally; waiting for the Kaggle submission. `kaggle/_nk05_main.py`, `kaggle/nk05/` |

## Next
1. Submit NK-05.
2. Origin-blind stage-2 re-ranker, pre-registered, tested on a fresh split.
3. Fallback: neural pair classifier.
4. Final blend in `final/` (TEAM_PLAN section 7).

## Kaggle notebook template (for every member)
`kaggle/` is the reference: `_core.py` (shared notebook core: reads `test.parquet` from `/kaggle/input`, ten adducts,
10 ppm window, writes `submission.csv`), `_fill.py` (fills short lists with distinct structures), one `_<id>_main.py`
per model, and `build.py` to glue them into one file per notebook. Copy the pattern into your own `members/<name>/kaggle/`.
Do not copy the model parts (peak transformer, library search, re-ranker): those are Track 1's architecture.
Weights, wheels and the pool are private Kaggle datasets and are not in git. Training code and experiments stay
in Nikhil's private repo until each piece is finished.

## Folder layout
Same as every member (`docs/STRUCTURE.md`): `src/`, `configs/<ID>.json`, `reports/<ID>.md`, `notebooks/`, `kaggle/`.
`kaggle/` keeps its existing sub-folders (`sanity/`, `nk01/`, `nk03/`, `nk05/`) because the Kaggle slugs and `build.py` depend on them.
Finished Track 1 pieces (training code, reports) arrive here from the private repo, one PR at a time.
