# Member 6 – Contrastive model: experiment log

Validation: 250 `enveda-np-examples` molecules (timsTOF spectra, closest to test) + 2,000 random
molecules from NP libraries, held out by InChIKey14. Candidates = training structures within 10 ppm
of the neutral mass. Note: the true structure is in the pool 98% of the time here, but not for
test novelty classes 2–3, so the leaderboard score will be lower than validation.

| Date | Model | Change | Val MRR (NP) | Val MRR (all) | Random | Public LB |
|---|---|---|---|---|---|---|
| 2026-11-27 | A | MLP on 1 Da binned peaks + neutral losses; Morgan r2 2048 MLP; InfoNCE, random in-batch negatives; best epoch ~20–30 | 0.612 | 0.750 | 0.355 | 0.118 (notebook3acce04489 v2) |

Notes
- Model A overfits after ~30 epochs (NP MRR 0.61 → 0.585 at epoch 60). Final model trained on all data for 25 epochs.
- Inference: molecule embeddings pre-computed (fp16), so test inference is one spectrum-encoder pass plus one matmul per molecule: 3.9 s for 1,213 spectra on GPU. No RDKit needed on Kaggle.


---

# Member 6 – boost run (own model only)

Base: Model A (contrastive MLP), public LB 0.118.

Validation: the 250 `enveda-np-examples` molecules (timsTOF, test-like), held out from Model A training.
- Class-1 simulation: the molecule's spectra from other libraries stay in the reference library.
- Class-2 simulation: the true molecule's library spectra are removed.

| Date | Change | Class-1 MRR | Class-2 MRR | Public LB |
|---|---|---|---|---|
| 2026-11-27 | Model A only | 0.607 | 0.607 | 0.118 |
| 2026-11-27 | + library cosine, ungated (w=1) | 0.912 | 0.299 | – (rejected: hurts class 2) |
| 2026-11-27 | + library cosine gated: emb + 4·max(0, lib − 0.5) | 0.840 | 0.555* | 0.138 |
| 2026-11-27 | + COCONUT pool (431,744 new structures, int8 embeddings) | 0.766 | 0.309 (realistic) | 0.204 |
| 2026-11-27 | Model C: hard negatives (8 same-mass pool structures per molecule) | 0.758 | 0.338 | – |
| 2026-11-27 | Ensemble A+C, library gate tau 0.5 -> 0.4 | 0.858 | 0.328 | pending |

Failed/ineffective: ungated library fusion. When the true molecule has no reference spectra, any other
candidate with reference spectra gets boosted and outranks it (class-2 MRR 0.61 → 0.30). The gate
(only matches above cosine 0.5 count) keeps most of the class-1 gain and loses little on class 2.

Inference: library built at run time from train.parquet for tight-window candidates only
(~200k spectra, 26 s); total 88 s on GPU for 400 molecules.

\* 0.555 assumed the true structure is in the pool; in reality a structure with no public spectra is
not among the training structures, so class-2 MRR with the training-only pool is 0.000.

LB 0.118 -> 0.138 with library fusion was far below the validation gain, which shows most hidden test
molecules are NOT among the training structures. Fix: COCONUT (CC0) natural-product structures as
extra candidates. 245/250 validation molecules are reachable through COCONUT. Class-1 MRR drops
0.84 -> 0.77 (median candidates per molecule 13 -> 59) but class-2 rises 0 -> 0.31.
INT8 quantisation of the 431k COCONUT embeddings: 221 MB instead of 442 MB, mean cosine error 2.6e-5.

Test-mix estimate from LB (assumes validation MRRs transfer): train-only pool 0.138 ≈ 0.84·f1 → f1 ≈ 0.16;
with COCONUT 0.204 ≈ 0.766·f1 + 0.309·f2 → f2 ≈ 0.26; so ≈58% of test molecules are novel structures
(class 3) that no database candidate list contains. This caps every retrieval approach (LB #1 = 0.562).
Expected for A+C ensemble: 0.16·0.858 + 0.26·0.328 ≈ 0.22.
