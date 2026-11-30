# Nikhil: Track 1 (spectrum encoder + library search + re-ranker)

Also: final blend, submissions, report. Full plan: `docs/TEAM_PLAN.md` section 5, Track 1.

## Finished and in this repo
| ID | What | Public score | Code |
|---|---|---|---|
| PM-00b | Mass-error sanity scorer (floor) | 0.108 | `kaggle/_sanity_main.py`, `kaggle/sanity/` |
| NK-01 | Spectrum -> Morgan-2048 fingerprint MLP | 0.126 (course baseline) | `kaggle/_nk01_main.py`, `kaggle/nk01/` |
| NK-04b | Peak-set transformer, 3 seeds, train + COCONUT pool | 0.250 | `kaggle/_nk03_main.py`, `kaggle/nk03/` |
| NK-05 | NK-04b + spectral-library analog score | 0.265 | `kaggle/_nk05_main.py`, `kaggle/nk05/` |
| NK-06 | NK-05 + structure prior (post hoc) | 0.275 (hedge final selection) | `kaggle/nk06/`, source `kaggle/_nk06_main.py` |
| NK-07 | NK-06 + PubChem doc prior + PubChem pool T=3 | 0.262 (offline +0.114 did not carry over) | notebook code arrives from the private repo with its PR |
| NK-08 | NK-06 + weak PubChem doc prior (D 0.1, no pool addition) | **0.286** (best; final, with NK-06 as hedge) | `kaggle/nk08/`, source `kaggle/_nk08_main.py` |

## Analysed failures (write-up coming from the private repo)
- STAGE2-03 and STAGE2-04: stage-2 re-ranker variants, both failed their one-time test (`gpu-dev` branch).

## Next
1. Origin-blind stage-2 re-ranker, pre-registered, tested on a fresh split (approved 2026-11-27, running on GPU_DEV).
2. Fallback: neural pair classifier.
3. Final blend in `final/` (TEAM_PLAN section 7).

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
