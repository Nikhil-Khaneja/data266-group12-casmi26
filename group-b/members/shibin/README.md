# Shibin: Track 2 (in-silico fragmentation scoring)

**New here? Start with the kickoff note: [`docs/kickoff/shibin.md`](../../docs/kickoff/shibin.md).**

Own models, built end to end and solo. CPU only. External data: COCONUT Nov 2026 (CC BY 4.0), my own build with the same filters as the team pool (475,521 structures, identical count; `src/sb00_setup.py`).

## My experiments
| ID | Idea | Status | Val A V-sim | NP 0% / 75% | Kaggle | Report |
|---|---|---|---|---|---|---|
| SB-01 | Rule-based fragmentation score (explained-peak share, ±2 H, ten adducts) | done | 0.5513 (train pool) | 0.6131 / 0.1975 (train pool) | **0.163** | `reports/SB-01.md` |
| SB-02 | Learned bond-break weights (logistic, 28 bond features) + fragmentation score | done | 0.5931 (+COCONUT) | 0.3812 (+COCONUT) / 0.1844 (train) | **0.202** | `reports/SB-02.md` |
| SB-03 | Learned ranker over fragment features + mass error | planned | | | | |
| Error analysis | Failures by adduct, mass, window size, class-like set | planned | | | | |

All numbers: tautomer MRR@25 (RDKit 2026.03.3), `shared/split.py` split, `shared/proxy.py` proxy rules, fixed sample of 1,000 Val A molecules.

## How to run (Kaggle; competition data never leaves Kaggle)
1. `src/sb00_setup.py`, notebook "sboo setup" (Internet ON): RDKit wheel + `sb_coconut_pool.parquet`.
2. `src/sb01.py`, notebook "sb01 eval": `%%writefile sb01.py` + `!python sb01.py eval` → `sb01_params.json`, `sb01_eval.json`.
3. `kaggle/SB-01/notebook_sb01.py`, notebook "sb01 inference" (Internet OFF) → `submission.csv`.
4. `src/sb02.py`, notebook "sb02 eval v2": `!python sb02.py eval` (trains the bond model on 30k train-split molecules, ~20 min CPU) → `sb02_model.json`, `sb02_eval.json`.
5. `kaggle/SB-02/notebook_sb02.py`, notebook "sb02 inference" (Internet OFF): `!python sb02.py submit` → `submission.csv`.

Outputs, weights (`sb02_model.json`) and predictions stay on Kaggle / in `outputs/` (git-ignored).
