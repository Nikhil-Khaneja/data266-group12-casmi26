# Yashashree Shinde — DATA 266 Group Project

## Group 12 | Enveda CASMI 2026

Kaggle user: `yashashreesshinde`

### Approach

Both notebooks use the same pipeline. For each test molecule:

1. **Mass window.** The neutral mass comes from the precursor m/z and adduct (median over the
   molecule's spectra). The ppm tolerance is measured on the timsTOF training rows (5 ppm).
2. **Candidates.** Every training structure whose RDKit exact mass falls in the window, plus the
   structures from an external candidate bank.
3. **Scores per candidate:**
   - *Library score:* peak-matching cosine against that structure's training spectra.
   - *Fingerprint score:* `SpecNet`, a neural net trained in the notebook, predicts a 2048-bit
     Morgan fingerprint from each spectrum (an EmbeddingBag over binned fragment and
     neutral-loss peaks, then an MLP). Candidates are scored by similarity to that prediction.
     This is what ranks structures that have no training spectra.
   - *Priors:* how many libraries a structure appears in, and whether it is in the external bank.
4. **Combine and write.** Scores are combined (see below). The top 25 are written after
   tautomer-aware de-duplication on InChIKey14, the key the metric uses.

**Validation (leak-free):**
- **A (class 1-like):** the 250 `enveda-np-examples` molecules. That library is hidden from
  both training and search.
- **B (class 2-like):** natural-product-library structures whose spectra are removed from
  training and search entirely.

### Notebooks

| Notebook | External bank | SpecNet epochs | Val B size | Scoring |
|---|---|---:|---:|---|
| [`v1_linear_atlas`](notebooks/yashashree_casmi26_v1_linear_atlas.ipynb) | CASMI structure atlas v2 (734,535 molecules) | 12 | 500 | Linear weights, grid search on val A+B |
| [`v2_lgbm_coconut`](notebooks/yashashree_casmi26_v2_lgbm_coconut.ipynb) | COCONUT (491,579 molecules) | 25 | 1,500 | LightGBM LambdaRank on 17 per-molecule relative features |

Both run on a Kaggle T4 with internet off. Runtimes are about 19 min (v1) and 29 min (v2). The
run logs are in [`logs/`](logs/).

### Experimental Results

| Notebook | Val A MRR@25 | Val B MRR@25 | Val mean | Kaggle Score |
|---|---:|---:|---:|---:|
| v1: linear weights + atlas bank | 0.9205 | 0.4685 | 0.6945 | **0.199** |
| v2: LightGBM ranker + COCONUT bank | 0.8672 | 0.7131 | 0.7901* | 0.170 |

*Out-of-fold estimate (5-fold over the validation molecules). v2's best linear weights reached
0.7222.

Single-signal baselines (v1 validation): library only A = 0.923, B = 0.134; fingerprint only
A = 0.692, B = 0.540. The library search handles molecules that have spectra in training, and
the fingerprint model is what finds molecules that don't.

### Findings
- Combining the library and fingerprint scores beats either one alone on validation.
- The learned ranker improved validation B from 0.47 to 0.71, but the Kaggle score fell from
  0.199 to 0.170. v2 changed the external bank, the training epochs, the validation-B size and
  the scorer all at once, so this gap can't be attributed to any one change.

### Limitations
- One run per notebook (seed 0), with no ablation that isolates the bank from the scorer.
- The validation scores are well above the public leaderboard scores, so these validation sets
  don't predict the test set well.
- The trained `SpecNet` weights (77 MB) aren't in the repo. Re-running a notebook retrains the
  model.

### Credits
- External candidate banks are public Kaggle datasets: CASMI structure atlas v2 and COCONUT
  candidates. The RDKit wheel is from the `metric/rdkit-2026-3-3-wheel` dataset.
