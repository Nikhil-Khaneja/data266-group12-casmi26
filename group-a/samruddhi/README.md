# Samruddhi Suresh Chitnis — DATA 266 Group Project

## Group 12 | Enveda CASMI 2026 | Member 6: contrastive learning

Kaggle user: `samruddhi0211` · notebook `notebook3acce04489`

### Assigned responsibilities
- Contrastive spectrum ↔ molecule embedding model (two-tower), two negative-sampling variants
- Inference optimisation: pre-computed candidate embeddings, INT8 quantisation, run-time library build

### Architecture
Two towers trained with a symmetric InfoNCE (CLIP-style) loss so that a spectrum lands next to its own molecule:

- **Spectrum tower** – top-64 peaks binned at 1 Da (0–1500) + neutral losses (0–500 Da), sqrt intensities, plus
  adduct, precursor m/z, collision energy and a timsTOF flag → MLP (2048 → 1024 → 512).
- **Molecule tower** – 2048-bit Morgan fingerprint (r = 2) → MLP (2048 → 1024 → 512).
- **Ranking** – a test molecule's spectra are encoded and averaged; candidates within 10 ppm of its neutral mass are
  ranked by cosine similarity.

| Model | Negatives |
|---|---|
| A | random in-batch negatives |
| C | in-batch + 8 hard negatives per molecule: random structures within 10 ppm (isomers) from the extended pool |

Additions on top of the models:
- **Gated library search** – matched-peak cosine (0.01 Da) against reference spectra of each candidate, counted only
  above a threshold: `score = cos_emb + 4 · max(0, cos_lib − τ)`.
- **COCONUT candidate pool** – 431,744 natural-product structures (CC0) added to the 269,460 training structures.

### Kaggle submissions (from `samruddhi0211`)

| Notebook version | Folder | Approach | Public LB |
|---|---|---|---:|
| v2 | [`submissions/01_model_a`](submissions/01_model_a) | Model A, training structures as candidates | 0.118 |
| v3 | [`submissions/02_library_fusion`](submissions/02_library_fusion) | + gated library search (τ = 0.5) | 0.138 |
| v4 | [`submissions/03_coconut_pool`](submissions/03_coconut_pool) | + COCONUT candidate pool | **0.204** |
| v5 | [`submissions/04_ensemble_a_c`](submissions/04_ensemble_a_c) | ensemble Model A + Model C, τ = 0.4 | pending |

### Validation (250 held-out `enveda-np-examples` molecules, timsTOF)

| Change | Class 1 (has public spectra) | Class 2 (no public spectra) |
|---|---:|---:|
| Model A | 0.607 | 0.000 (not in candidate pool) |
| + gated library search | 0.840 | 0.000 |
| + COCONUT pool | 0.766 | 0.309 |
| Model C (hard negatives) | 0.758 | 0.338 |
| Ensemble A + C, τ = 0.4 | 0.858 | 0.328 |

Full details, including the failed approach, in [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md).

### Key findings
- **Failed approach:** ungated library fusion raised class 1 to 0.91 but dropped class 2 to 0.30, because
  candidates with reference spectra outrank a true molecule that has none. The threshold gate fixed this.
- **Candidate coverage matters most:** the LB gain from library fusion (0.118 → 0.138) was far below validation,
  showing most test molecules are not training structures. Adding COCONUT gave the largest jump (→ 0.204).
- From the LB scores, roughly 58% of test molecules look like novel structures in no database, which caps every
  retrieval method (LB #1 is 0.562).

### Inference optimisation
- Molecule embeddings pre-computed offline; at test time only the spectrum tower runs, then one matrix product per
  molecule: 3.5 s for 1,213 spectra (CPU).
- COCONUT / Model C embeddings stored INT8 with a per-row scale: half the size of fp16, mean cosine error 2.6e-5.
- The reference library is built at run time from `train.parquet`, reading only spectra of candidate structures
  (~200k spectra, ~26 s), so no extra upload is needed.

### Reproduce
`src/` holds the scripts in run order: `prep.py` → `train.py --model a [--full]` → `export.py`;
`build_pool.py` (COCONUT) → `train_hn.py [--full]` → `export_coconut.py`; evaluation in `fusion_eval.py`,
`pool_eval.py`. Paths assume the original local layout (`member6_contrastive/`, `member6_boost/`, `Data/`).
Weights and embeddings are in the Kaggle datasets `casmi-contrastive-m6`, `casmi-m6-coconut`, `casmi-m6-modelc`
(too large for GitHub).

### Limitations
- Candidates come only from training structures and COCONUT; novel (class 3) molecules cannot be found.
- 1 Da binning discards the high mass accuracy of the fragments; a peak-level transformer is the next step.
