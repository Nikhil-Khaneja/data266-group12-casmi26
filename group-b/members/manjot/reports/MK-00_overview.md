# Manjot Kaur — DATA 266 Group 12: Enveda CASMI 2026 (Molecule ID from MS/MS)

Kaggle competition: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra
Metric: MRR@25 on InChIKey-14. Code competition (notebook only, 9 h, internet off). Final deadline Dec 14, 2026.

## Repository layout
| Path | What it is |
|---|---|
| `../src/casmi_baseline.py` | Our baseline: mass-filtered library search with spectral-entropy similarity (CPU, competition data only). |
| `../notebooks/casmi26_g12_baseline_libsearch.ipynb` | The same baseline as a Kaggle notebook (File → Import Notebook, Internet off). |
| `../experiments/g12_overrides_expA.py` | Exp A for the public 0.509 pipeline: enable ExtLib2 + cross-adduct library matching. |
| `../experiments/g12_overrides_expB.py` | Exp B for the public 0.509 pipeline: neural weight on ranks 2-25 raised 0.75 → 1.0. |
| `MK-00_experiment_log.md` (this folder) | Every submission, what changed, and the result. |

## Baseline method (src/casmi_baseline.py)
1. Neutral mass of each test molecule from precursor m/z and adduct (median over its spectra).
2. Candidates = all training structures whose formula mass is within 10 ppm.
3. Score = mean over the molecule's spectra of the best entropy similarity (Li et al., 2021) to any
   library spectrum of that candidate, same ionization mode. Tie-break by number of reference spectra.
4. `VALIDATE = True` holds out 250 enveda-np-examples molecules (their own spectra removed from the library).

## How to run the 0.509-pipeline experiments
1. Copy & Edit `pablodiegoo/enveda-casmi26-starter-notebook` on Kaggle (keeps its ~20 datasets).
2. Add a new code cell **directly below** the `# ── Configuration` cell and paste one `experiments/*.py` file.
   It must be below Configuration, otherwise Configuration overwrites the values.
3. GPU T4 x2, Internet Off → Save Version → Save & Run All.
4. Submit Prediction → choose the version → output file `submission.csv`.
