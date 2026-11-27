# System Design v5 - CASMI 2026 Molecule Ranker (Group B)

Status: **v5, 2026-11-25.** v4 (2026-11-22, updated 2026-11-23) described a plan; v5 describes what we run now. Every result number comes from `docs/experiment_log.md`; section 3b numbers are measured on this Mac on 2026-11-25 or marked as not measured. Replaces v3.1 (`docs/design/system_design_v3.1_archive.md`). Written by Dev at PM's request for PM and Nikhil.

## Change log (v4 -> v5, 2026-11-25)
- **Model:** the MLP (NK-02, NK-03d) is replaced by a **peak-set transformer** (NK-04, then NK-04b with width 384). Submission 5 uses the 3-seed NK-04b ensemble (section 6).
- **Pool:** COCONUT (475,521 structures, Nov 2026 release) is in the pool, merged with train by the plain rule (section 3b). PubChem was **not** downloaded or used.
- **Mass term:** w = 0.3, source bonus b = 0 (POOL-05). v4 used w 0.2 and NK-02.
- **The rule "NP proxy at 75% removal = expected public score" is retired** for the new pool (section 3.3).
- **Notebook:** the notebook is built and run on Kaggle (submission 5, mode `full`); stored COCONUT keys are always used; a mode marker file says what the run did (section 7).
- **Open since v4:** submission 5 has no score yet, so the real class mix and the real effect of COCONUT are still unknown.

## Change log (v3.1 -> v4)
- **Code competition.** Submissions are notebooks that Kaggle re-runs on a hidden test set. The visible `test.parquet` is a documented placeholder taken from train, so the overlap is **not a leak**. Option B, the 73.5% ceiling and the "answer is in train" assumption are dropped. The exclusion list stays in the repo, **off by default**.
- **Hidden test has three classes** (1 = structure has public reference spectra, 2 = in PubChem/COCONUT only, 3 = novel). A train-only pool reaches class 1 only.
- **UPDATE 2026-11-23: the professor confirmed that free public databases (PubChem, COCONUT) may be used** (charter rules 6 and 12 updated). **Candidate pool = train structures PLUS public structures**, packaged offline in a private Kaggle dataset because notebooks have no internet. New section 3b describes stage 1 at that scale. Class 2 becomes reachable; only class 3 stays out of reach.
- **New standard validation: the NP proxy** (`shared/proxy.py`). V-sim and Val A/B become secondary. The proxy predicted both Kaggle scores; V-sim did not.
- **Tautomer-aware match key** added to `shared/metric.py` (flag, old behaviour is the default).
- **Results added:** NK-01, NK-01h, NK-02a, NK-02b, NK-02e (section 6).
- **Submission gate (charter rule 13):** Nikhil submits nothing unless the expected public score is above **0.199**. Best public score so far: **0.126**.
- **Notebook pipeline and Kaggle limits** (section 7), **next steps per member** (section 8) and the **GPU_DEV machine** (section 8b).

## 0. Facts

Sources: Kaggle Data and Overview pages (read by PM 2026-11-22), `docs/RULES_CHECK.md`, `docs/CHARTER.md`, our own measurements (`docs/data_check.md`, `docs/experiment_log.md`). A fact marked (measured) comes from our runs.

| # | Fact |
|---|---|
| F1 | **Code competition.** A submission is a notebook version, re-run by Kaggle on the hidden test; its `submission.csv` is scored. CPU or GPU notebook, up to 9 h, **internet off**. Uploading a CSV is rejected |
| F2 | **Visible `test.parquet` is a placeholder** drawn from `train.parquet` (1,213 spectra, 400 molecules; all identical to train rows). The hidden test replaces it, "approximately the same size". Overlap is documented, so using train rows for those molecules is not cheating, and the visible file tells us nothing about the hidden answers |
| F3 | Hidden test: about 1,500 spectra, about 400 molecules, 1-16 spectra per molecule (median 3), all Bruker timsTOF. Natural-product-like: monoisotopic mass 157-1159, median 348 |
| F4 | **Ten adducts:** [M+H]+, [M+NH4]+, [M-H2O+H]+, [M-2H2O+H]+, [M+Na]+, [M+K]+, [M-H]-, [M-H2O-H]-, [M+CH2O2-H]-, [M+Cl]-. The placeholder shows only seven. Shifts are verified against train residuals (within 0.1 ppm; [M+H]+ 0.8 ppm). Train's `precursor_error_ppm` is unreliable for formate (median 1990 ppm); do not use it |
| F5 | **Three classes, mix hidden:** 1 = structure has public reference spectra; 2 = in PubChem/COCONUT but no public spectra; 3 = novel. **A pool built only from train structures can contain the answer for class 1 only** |
| F6 | **Metric: MRR@25.** Correct = RDKit **tautomer-canonical** InChIKey14 (RDKit pinned 2026.03.3) equals the answer's. Fewer than 25 guesses is allowed. Rejected: a missing column, an empty file, nulls, a repeated `molecule_id`, more than 25 guesses for a molecule. Duplicates inside a row and line endings are not mentioned |
| F7 | Submission file: `molecule_id,smiles`, one row per molecule, up to 25 SMILES joined by `;` in rank order (assumed; the order being the rank is not confirmed). Rows must be exactly the unique `molecule_id`s of the `test.parquet` the notebook sees. Never read ids from `sample_submission.csv` |
| F8 | Train: 2,539,608 spectra, 275,810 molecules (measured). Libraries: enveda-180 (1.15M spectra, 183k molecules, synthetic drug-like, timsTOF), pluskal_ms2, riken, gnps, massbank, mona, spectraverse, msdial, drug_plus, masaryk, and **enveda-np-examples (1,184 spectra, 250 common natural products, same timsTOF and pipeline as the test)**. Use `collision_energy_ev` |
| F9 | Dates (23:59 UTC): entry and team-merger deadline 2026-12-07; final submission 2026-12-14. 5 submissions per day per team, 2 final selections |
| F10 | **Free public external data is allowed** (professor, 2026-11-23; charter rule 6; Kaggle rule 2.6 and the Code Requirements page allow public external data). Conditions: free and public only; list every source, version and download date in the report and `docs/RULES_CHECK.md`; check each license; competition data (CC BY-NC) is never uploaded, but our own public structure lists may go into a private Kaggle dataset. **Downloaded and used so far: COCONUT only (2026-11-23).** PubChem is allowed but not downloaded |
| F11 | Only PM submits. Nikhil's gate for any submission: charter rule 13 (section 5) |

What we do **not** know: the class mix of the hidden test, and whether the hidden molecules' structures are in train. Everything below is built to be useful either way.

## 1. What is shared and what is not

Each member builds their own model end to end, in `members/<name>/`. Shared code in `shared/`:

| Piece | Where | Purpose |
|---|---|---|
| Split rule | `shared/split.py` | Same validation molecules for everyone, so Nikhil can blend |
| Metric | `shared/metric.py` | One MRR@25, with the optional tautomer `key_map` (section 4) |
| Candidates | `shared/candidates.py` | Neutral mass from precursor and adduct (all ten), 10 ppm window over the pool. Today the pool is train structures; section 3b describes the larger pool and index |
| Pool and validation helpers | `shared/validate.py`, `shared/proxy.py` | V-sim, subsets, and the NP proxy (section 3) |
| Tautomer keys | `shared/tautomer.py` | Kaggle's match key; cache in `data/derived/pool_tkeys.npz` (git-ignored) |
| Exclusion | `shared/make_exclusion.py` | Optional list of the 1,213 placeholder rows. **Off by default now** |
| Prediction table and Kaggle writer | `shared/predictions.py` | Common table; writes `\n` line endings |

Members do not edit `shared/`; changes go through PM so scores stay comparable. Dev changed `candidates.py`, `validate.py` and `metric.py` on PM's request (section 4).

## 2. The split (unchanged)

Split by molecule, never by spectrum: `h = sha256("casmi26-split-v1:" + key)[:8]`, val if `h % 100 < 5`, `fold5 = (h // 100) % 5`. Val A and Val B use salt `casmi26-valab-v1:` (about 50/50). Use val only for evaluation and selection. Tune on Val A; look at Val B once, for finals.

**Hold-out rule that matters for the proxy:** the 250 enveda-np-examples molecules are removed from training entirely (every library) for any model whose score you report on the NP proxy. Without that, the proxy is contaminated (the original NK-01 trained on 237 of them).

## 3. Validation (v4)

### 3.1 Why V-sim was replaced
V-sim removed 26.5% of validation answers from the pool, copying a ceiling of 73.5% that came from the placeholder. NK-01 scored 0.415 on V-sim and **0.126 on Kaggle**; the mass-error sanity scorer scored 0.177 and **0.108**. The hidden test is mostly natural products, many outside any train pool (classes 2 and 3), and its molecules are unlike the average drug-like validation molecule.

### 3.2 The NP proxy (standard)
- **Queries:** the enveda-np-examples spectra of the 250 np molecules (238 have a usable query). Same instrument and pipeline as the test.
- **Training:** those molecules are out of the training data, in every library.
- **Pool (the proxy so far, train-only):** all structures of the filtered train, minus a hash-chosen share of the query molecules' own structures (`shared/proxy.py`: `make_pool_share(pool, query_keys, share_permille)`, shares 0 / 500 / 750, nested, deterministic) to mimic classes 2 and 3 being out of reach. **With COCONUT in the pool this changes (section 3b.6): class 2 becomes reachable. GPU_DEV's evaluations with COCONUT (POOL-02, POOL-05) use the class 2 stand-in and the NP set with COCONUT; the removal-share proxy with the real pool has not been rerun.**
- **Second set:** validation molecules whose spectra are all Enveda-180 (8,769), same removal.
- **Report 0%, 50% and 75% removal**, plus the tautomer-key number. n = 238 means about +-0.02 noise on the NP set.

### 3.3 How well it tracked Kaggle

| MRR@25 | NP proxy 0% | 50% | **75%** | Enveda-180 proxy 75% | V-sim | **Kaggle public** |
|---|---|---|---|---|---|---|
| mass-error (sanity) | 0.383 | 0.206 | **0.103** | 0.037 | 0.177 | **0.108** |
| NK-01h (NK-01 with np held out) | 0.539 | 0.281 | **0.135** | 0.144 | 0.411 | **0.126** (NK-01) |

The NP proxy at 75% removal matches both Kaggle scores within noise; V-sim is off by a factor of three. The Enveda-180 proxy matches the model but not the baseline (mass alone is weak when every window holds many drug-like isomers). **v4 rule of thumb (RETIRED): read the NP proxy at 75% removal as the expected public score.** It rested on two points (the sanity scorer and NK-01), both with the **train-only pool**, where removal mimics classes 2 and 3 being out of reach. With COCONUT in the pool class 2 answers are reachable, and every NP molecule is in COCONUT, so NP numbers with COCONUT are upper bounds for class 2 (the log says so for NP class 2 in POOL-03). **No expected public score can be read from our proxies for submission 5.** The numbers with COCONUT (section 6) are comparisons between models, not forecasts. Submission 5's public score will be the first measurement with the new pool.

### 3.4 Secondary
V-sim and Val A/B (`validate.py`, section 2) stay as larger, less noisy checks for tuning (13,412 molecules), never as the headline. Reference values: V-sim random 0.116, mass-error 0.177.

## 3b. Candidate pool and stage 1 (as built and measured)

**Status: built and run.** The v4 plan (PubChem, memory-mapped mass index, tens of millions of structures) was **not** carried out. What exists: train + COCONUT, 720,913 structures. Items from the v4 estimates are replaced by measured values below or marked **not measured / not built**.

### 3b.1 Pool (measured)
| Part | Source | Rows | Notes |
|---|---|---|---|
| Train | rebuilt in the notebook from the competition `train.parquet` (exclusion off) | 275,810 | never uploaded (CC BY-NC) |
| COCONUT | `coconut_csv_lite-11-2026`, downloaded 2026-11-23, license CC BY 4.0 (download page says CC0; we follow CC BY 4.0), private dataset `khanejanikhil/casmi26-external-pool` | 475,521 | desalted, neutralized, 80-2000 Da, deduplicated on InChIKey14; columns `inchikey14, tkey, smiles, mass, formula, charged, source`; 5,681 flagged charged (kept, not filtered); sorted by mass; file 19 MB |
| After merge | plain rule (below) | **720,913** = 275,810 + 445,103 COCONUT kept (30,418 dropped) | |
| PubChem | not downloaded, not used | **not built** | the faculty and Kaggle rules allow it (RULES_CHECK); the pool question for classes 2/3 beyond COCONUT is open |

**Merge rule (plain):** a COCONUT row is dropped if its tautomer key or its plain InChIKey14 equals the plain InChIKey14 of a train structure (train wins); the rest are deduplicated by tautomer key (first in file order); then everything is sorted by (mass, key). Train tautomer keys are not computed in the notebook (saves about 18 min). GPU_DEV's reference code (`prepare_nk03.py`, `plain` variant) does the same; the plain rule gave the same top-25 as the full tautomer rule on the visible placeholder test only (9,619 positions), not on the hidden test.

### 3b.2 Tautomer keys and RDKit versions (measured)
COCONUT keys in the dataset were made with RDKit 2026.03.3 (the scorer's version); the notebook's installed RDKit is 2026.9.2 (Kaggle wheel). **The two versions do not give identical keys on COCONUT**: 4 of 20,000 sampled on Kaggle (submission 5), 2 of 2,000 on this Mac (on 20,000 train-pool structures 0 differ). v1 of the notebook required a 100% match, recomputed all 475,521 keys and ran 14,924 s. **Rule now (Nikhil, 2026-11-25): the stored keys, being the scorer's version, are always used when present; a 2,000-structure sample is checked only for the log.** Features and candidate fingerprints use the installed RDKit.

### 3b.3 Stage 1: the mass window (measured)
Neutral mass from precursor m/z and each of ten adducts (median over a molecule's spectra); 10 ppm window by `np.searchsorted` on the mass-sorted pool (no scan); no cap was needed. Visible placeholder test, 400 molecules: **candidates per molecule median 107, p90 333.5, max 596**; 33 molecules have fewer than 25 candidates (the notebook fills these to 25 distinct SMILES below all real candidates; GPU_DEV's reference does not fill). Union windows for adducts that disagree and a candidate cap: not needed so far, **not implemented**. The hidden test is natural-product-like with different mass density; its window sizes are **not measured**.

### 3b.4 Stage 2: scoring (measured)
Per model: cosine between the molecule's mean predicted fingerprint probabilities and the candidate's Morgan r2 2048-bit fingerprint (RDKit, for the 47,512 window candidates only, 0 unparsable); mean over the 3 models; **score = mean cosine - w x |ppm| / 10, w = 0.3, source bonus b = 0**; ties by candidate key (POOL-05).
- **Why b = 0:** a small negative b raises the objective on the class 2 stand-in by 0.008 (p 0.35) but lowers natural-product-like class 1 molecules (NP 0%: 0.5696 -> 0.5379 at b -0.01) and the held-out kept set, because every stand-in answer is in COCONUT. Not used.
- **w:** the optimum is flat; 0.2 to 0.4 are within 0.0015 of the best on the objective. NP prefers about 0.1 to 0.15 (below seed noise).

### 3b.5 Budget (measured on this Mac, 2026-11-25; Kaggle times are not measured)
Real NK-04b weights, real pool, rdkit 2026.9.2, torch 2.15.0, 4 workers, stored keys, visible placeholder test. Seconds since start: features and 3 models 10; train pool 11; key check (2,000 structures) 25; merge 26; windows 26; fingerprints 28; **total 28 s, peak RSS 2.1 GB**. The output matched the Kaggle submission 5 file on all 400 top-25 lists. Dataset sizes: pool parquet 19 MB, weights about 100 MB (3 x 33.4 MB). Kaggle run time with stored keys: **not measured** (the only Kaggle run recomputed all keys, 14,924 s). The v4 budget (mass index under 1 GB, 2-5 GB upload) applied to a PubChem pool that was not built.

### 3b.6 Validation with the real pool
- GPU_DEV evaluates with COCONUT using (a) a **class 2 stand-in**: 976 held-out train molecules that are in COCONUT but have no enveda-180 spectra, with models trained without them; (b) class 1 = Val A molecules kept; (c) the NP set. All three are upper-bound-ish or biased in known ways (the stand-in has non-timsTOF windows; every NP and stand-in answer is in COCONUT; the NP class 2 number is an upper bound).
- Leak guard kept: held-out molecules must not be flagged "in train" when fitting a source prior (b = 0 anyway).
- The removal-share proxy (`shared/proxy.py`) has **not** been rerun with COCONUT as the pool.
- Caveat on class 3: nothing in the pool can reach it. Recall@100 (below) shows how much a better ranker could still gain on classes 1 and 2 only.

## 4. Match key and metric

Kaggle compares tautomer-canonical InChIKey14 (RDKit `TautomerEnumerator.Canonicalize`). Our plain key from SMILES equals the train `inchikey14` for all 275,704 pool structures, but the tautomer key differs for 4,370 (1.6%).
- `shared/metric.py`: `mrr_at_25(..., key_map=None)` and `recall_at_k(..., key_map=None)`. Pass `key_map` from `shared/tautomer.py` (`tautomer_key_map(keys, smiles, cache)`) to score Kaggle's way. **Default is the old plain-key behaviour.** `nk02.py` prints both on every run.
- Effect (NK-02b): all val 0.4354 plain, 0.4394 tautomer; NP proxy 75%: 0.1399 vs 0.1590. Natural products have more tautomers, so Kaggle's rule is kinder on the test than our old plain rule.
- Caveat: Kaggle pins RDKit 2026.03.3; the local pin is 2026.9.2. Check they agree before trusting the last digit.
- Deduplicating tautomers inside a candidate list adds nothing.

## 5. Submission gate (charter rule 13)

Rule: **Nikhil submits nothing unless the expected public score is above 0.199.** Best public score before submission 5: **0.126** (NK-01).
- **Submission 5 is pending** (`docs/submissions.md`): NK-04b 3-seed ensemble, train + COCONUT pool, w 0.3, b 0, notebook `casmi26-nk03-infer` v1, ref 58878102, mode `full`, run time 14,924 s (all COCONUT keys were recomputed; 4 of 20,000 sampled differed). **The 0.199 gate was waived once by Nikhil** to learn the hidden class mix, because no proxy gives an expected score for the new pool (section 3.3). The result is not known yet.
- After the score arrives, the gate can only be judged against that number plus new measurements; the NP proxy at 75% removal no longer predicts it.
- The gate is a team rule about submitting, not about experiments: local work and the experiment log continue.

## 6. Models and results (details in `docs/experiment_log.md`)

### 6.1 The pipeline, in one paragraph
Spectrum -> model -> 2,048 Morgan-r2 bit probabilities, averaged over a molecule's spectra (at most 20 per molecule for training and the query) -> cosine to each candidate's fingerprint in the 10 ppm mass window -> minus w x |ppm| / 10 -> top 25. The models differ only in the first step. "Tautomer" numbers use Kaggle's match key (RDKit 2026.03.3 keys); "plain" is the old InChIKey14.

### 6.2 MLP line (NK-01 to NK-03g) on the train-only pool
NK-01: 1,000 sqrt-intensity bins + precursor, adduct, mode, CE -> MLP 3x1024, dropout 0.2, BCE.
| ID | Change | V-sim (plain) | NP proxy 75% | Verdict |
|---|---|---|---|---|
| NK-01 | baseline, 7 adducts | 0.415 | contaminated | Kaggle **0.126** |
| NK-01h | np molecules held out | 0.411 | 0.1345 | proxy baseline |
| NK-02a | all ten adducts | 0.414 | 0.1344 | neutral locally; kept because the test has ten adducts |
| NK-02b | + mass term (w 0.2 fitted on Val A) | 0.435 | 0.1399 | helped (+0.02 V-sim) |
| NK-02e | tautomer match key | 0.439 | 0.1590 | scoring rule, not a model change |
| NK-03a/b/c | no training cap; 1024x3 / 2048x3 / 2048x4 | 0.374 / 0.439 / 0.419 | 0.150 / 0.148 / 0.147 | the missing cap hurt (inner BCE worse than NK-02); width 2048 recovers it |
| **NK-03d** | capped (20 spectra/molecule), **2048x3**, 3 seeds | **0.4831 +- 0.0020** | 0.1536 +- 0.0045 | width is the gain; Kaggle-submitted model line |
| NK-03e / f | capped, 3072x3 / 4096x3, one seed | 0.4954 / 0.5100 | 0.158 / 0.162 | wider still better on V-sim, NP within 1-2 sd |
| NK-03g | capped 2048x4 | 0.4755 | 0.1433 | depth does not help |

### 6.3 Peak-set transformer (NK-04 and NK-04b), train-only pool
Architecture (`members/nikhil/nk04.py`, `nk04_infer.py`): up to 128 strongest peaks, each encoded by Fourier features (64 frequencies, wavelength 0.01 to 1000 Da, log-spaced) of its m/z and of its neutral loss (precursor - peak) plus sqrt-relative intensity; one global token (precursor m/z Fourier, ten adducts, mode, CE, CE missing); 4 pre-norm transformer layers, 8 heads, feed-forward 4 x width; output from the global token through LayerNorm and Linear to 2,048 logits; no position encoding, padding mask. NK-04: width 256, 3,920,128 parameters. **NK-04b: width 384, 8,336,768 parameters.** AdamW 3e-4, cosine, batch 512, 15 epochs, bf16 training, float32 inference.
| ID | Change | V-sim (plain) | NP 0 / 50 / 75% (plain) | Notes |
|---|---|---|---|---|
| NK-04 | 3 seeds | 0.5647 +- 0.0032 | 0.6828 / 0.3673 / 0.1880 | +0.082 V-sim over NK-03d, +0.034 at NP 75%; inner BCE 0.0572 vs 0.0631 |
| **NK-04b** | width 384, 3 seeds | **0.5891 +- 0.0047** | **0.7129 / 0.3897 / 0.1919** | width confirmed on 3 seeds (+0.024 V-sim); NP 75% +0.004, not clear |

**Capacity scan (seed 42, one change from NK-04; ranked by inner BCE):** NK-04b width 384 (0.05576; V-sim 0.5844); NK-04d 25 epochs (0.05626; 0.5803); NK-04c 8 layers (0.05654; 0.5738); NK-04e 256 peaks (0.05699; 0.5678, no gain); NK-04 (0.05714; 0.5679). Width and longer training add; **NK-04f (width 384 + 25 epochs)** gave V-sim 0.5928, +0.0037 over the NK-04b mean (under 1 sd), strongly overfit after epoch 12, so 25 epochs are not needed and not used.

### 6.4 With COCONUT in the pool (GPU_DEV, tautomer MRR@25, w 0.4 until POOL-05, b 0)
| Model | Class 2 stand-in | Val A kept (class 1) | NP 0% / 75% |
|---|---|---|---|
| NK-02 (3 seeds) | 0.4132 +- 0.0053 | - | 0.4081 / 0.4046 |
| NK-03d single / ensemble (POOL-03) | 0.4461 +- 0.0030 / 0.4492 | - | 0.4602 / 0.4541 -> ensemble 0.4731 / 0.4659 |
| NK-04 single / ensemble | 0.4626 +- 0.0084 / 0.4739 | 0.7422 +- 0.0041 / 0.7568 | 0.5234 / 0.5180 -> 0.5291 / 0.5219 |
| **NK-04b single / ensemble (POOL-05)** | **0.4966 +- 0.0011 / 0.5045** | **0.7793 / 0.7916** | **0.5644 / 0.5557 +- 0.0036 -> 0.5696 / 0.5623** |

The class 2 stand-in with the train-only pool is 0.05 (NK-04b 0.0518): **COCONUT is what makes class 2 reachable.** The NP class 2 numbers are upper bounds (every NP molecule is in COCONUT); the stand-in uses non-timsTOF windows. These are comparisons between models, not predictions of the Kaggle score (section 3.3).
**Mass weight and bonus (POOL-02, POOL-04, POOL-05):** b = 0 always (a negative b helps the stand-in and hurts NP-like class 1). w: 0.4 for NK-03d/NK-04, **0.3 for NK-04b (submission 5)**; the optimum is flat.

### 6.5 Oracle: how much a re-ranker could add (STAGE2-00, POOL-05)
A perfect re-ranker of the top 25 equals recall@25. For NK-04b ensemble + COCONUT: class 2 stand-in recall@25 / @100 = 0.8340 / 0.9068 against MRR 0.5045 (headroom +0.33); NP 0%: 0.9286 / 0.9958 against 0.5696 (+0.36); Val A kept: 0.9566 / 0.9815 against 0.7916 (+0.17). Upper bounds, not forecasts: a real re-ranker gets a fraction, and the decoys left in the top 25 are the hardest ones. For class 3 (not in the pool) nothing applies.

### 6.6 Audit caveats for NK-04 (closed by PM 2026-11-23; the gain is large, so it was checked)
- Control: NK-04 trained with peaks permuted inside each batch and evaluated on real peaks: V-sim 0.1883 (real NK-04 0.5679, mass-error baseline 0.1764): the gain comes from the peaks, not metadata. The metadata-only prior is about 0.19 against a real 0.57; it is slightly above the baseline on Enveda-180-only (+0.033), not on NP, probably a structure-type prior by precursor mass (not checked).
- No plain-key overlap of train+inner with val or with np-examples; tautomer twins: 163 of 13,430 val, 13 of 237 np. Identical val spectra in train: 340 of 80,469, np 0 of 1,124.
- Near-duplicates (5,000 val spectra, cosine > 0.90): 454 (9.08%), of which 430 are different molecules and 24 tautomer twins; > 0.99: 46 (0.92%), of which 21 tautomer twins. Exact-duplicate-like with a tautomer twin is 0.42%. Val only, NP not sampled, no NK-02 comparison.
- No finding explains the +0.058 V-sim gain of NK-04 over NK-03d other than the model. bf16 vs fp32: CPU float32 vs GPU bf16 on 2,000 val spectra, max abs logit difference 0.174 to 0.182, Spearman 0.99996; all submission scores use float32.
- Reminder: all V-sim and Val A numbers have been used for choosing (Val A tuned w and capacity picks), so they are slightly optimistic.

## 7. Notebook pipeline and Kaggle constraints

Details and commands: `docs/kaggle_notebook_submission.md`. Summary:
- **Constraints:** internet off; CPU or GPU, up to 9 h (our notebooks run in minutes); the output file must be named `submission.csv`; Python 3.13; competition data under `/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/`; private datasets only for weights and small configs.
- **RDKit** is not in the image: install offline from the private wheel dataset (`casmi26-wheels`, cp313 manylinux). numpy and pyarrow are available; polars is not.
- **Rows** = exactly the unique `molecule_id`s of the `test.parquet` the notebook sees (the hidden file), each once, never empty, at most 25 `;`-joined distinct SMILES, `\n` line endings, header `molecule_id,smiles`. Run `tools/kaggle/validate_strict.py` on every output.
- **All ten adducts** are supported by the shift table in `members/nikhil/kaggle/_core.py` (fallback by ionization mode for a molecule with no supported adduct).
- **The pool has two parts.** The train part is rebuilt inside the notebook from `train.parquet` (nothing derived from competition data is uploaded). The public part is COCONUT from the private dataset `casmi26-external-pool` (`coconut_pool.parquet`, 475,521 rows, stored tautomer keys). Merge: plain rule (section 3b.1). The exclusion step is off (`CASMI_EXCLUDE=1` turns it on).
- **Model block:** weights and `nk03_config.json` come from the private dataset `casmi26-nk03-weights` (3 NK-04b state dicts incl. the Fourier frequencies, width 384 read from the file). `model_kind` "nk04" runs GPU_DEV's `nk04_infer.py`, inlined into the notebook by `build.py` (torch + numpy only, float32 on CPU); "mlp" runs the NK-03d MLP. The notebook has no repo imports.
- **Mode marker `nk03_mode.txt`:** written next to `submission.csv`. It is `error` from the start and becomes `full` (COCONUT used) or `train_only_pool` (pool missing or unusable, logged loudly) only at the end. A missing model file stops the run (FATAL, no `submission.csv`, no fallback model). Only `full` is the NK-03 result; PM checks it before submitting. `tools/kaggle/check_run.py` downloads a run's output (Kaggle CLI, read-only), checks the marker, prints the status aggregates, runs `validate_strict.py --full` and prints per-stage times.
- **Keys:** stored COCONUT keys are always used (section 3b.2); the key check samples 2,000.
- **Logging:** every stage prints elapsed time and peak memory; `nk03_status.json` holds aggregates (versions, pool counts, window sizes, key check, timings).
- **Time:** 28 s on this Mac with stored keys (section 3b.5). The one Kaggle run took 14,924 s because it recomputed all keys.
- **Format question:** PM-00's "incorrect format" cause is still not isolated (CRLF, duplicate padding, or ids). PM-00b, NK-01 and submission 5's file passed since; writers use `\n` and 25 distinct SMILES.
- Stale text: step 2 of `docs/kaggle_notebook_submission.md` may still say to apply the exclusion in the notebook (charter rule 11); superseded by this section.

## 8. What each other member builds next, and how it becomes a notebook

**SUPERSEDED 2026-11-26 by `docs/TEAM_PLAN.md`** (four independent tracks: Nikhil library search + re-ranker, Shibin fragmentation scoring, Manjot contrastive spectrum-molecule model, Saket DreaMS embeddings). The per-member bullets below are the v4 text, kept for history; the notebook steps at the end still apply.

Common rules for all: free public data only, each source listed in `docs/RULES_CHECK.md` (charter rule 6), competition data never uploaded; train without the 250 np molecules and without val (section 2); report NP proxy at 0/50/75%, V-sim on Val A, and the tautomer number, all from `shared/`; log every change as its own row (what helped, what was neutral, what failed); fixed seeds, pinned requirements; PM submits, and only if the gate in section 5 is met.

- **All members: candidates now come from the pool of section 3b (train + COCONUT); keep the stage-2 code independent of pool size.**
- **Saket (fingerprint prediction).** NK-01 is the same family, so Saket's value is in *different* choices, tested one at a time on the NP proxy: (1) loss variants the plan already names (for example focal or class-weighted BCE for rare bits); (2) a different target, such as count fingerprints or a larger radius, scored with the same candidate ranking; (3) a molecular-formula or substructure head. Start from `members/nikhil/nk02.py` (it already trains, caches features and prints the proxy table); change one thing per row.
- **Shibin (ranking losses, error analysis).** Build a **candidate ranker**: for each query, features of (spectrum, candidate) pairs over the 10 ppm window (predicted-fingerprint similarity from a fingerprint model, mass error, formula-based terms), trained with a pairwise or listwise loss on training molecules. The pool is the same, so the ranker's gain shows up directly on the NP proxy. Also owns error analysis: which proxy molecules fail, by adduct, mass, number of candidates.
- **Manjot (peak sequence models).** A transformer over the peak list (m/z, intensity, with precursor and adduct as tokens), trained to predict the fingerprint (same target and ranking as NK-02, so the comparison is about the encoder). Use the sample-weighting and drop-peaks-above-precursor findings from NK-02c/d when they exist.
- **Nikhil.** NK-02c (timsTOF weighting or filtering) and NK-02d (drop peaks above precursor+2) next, then blending and the report. Both need the new pool to matter; PM's data plan comes first.

**Turning a model into a notebook** (copy `members/nikhil/kaggle/` as a template; full steps in `docs/kaggle_notebook_submission.md`):
1. Save weights (`state_dict`) and a small JSON config; nothing derived from competition data.
2. Make inference one self-contained `.py` using only numpy, pyarrow (plus torch and the RDKit wheel if needed). Inline what you need from `_core.py` (pool, mass window, ten-adduct shifts, fill, CSV writer).
3. Read `/kaggle/input/...` by searching for `train.parquet` and `test.parquet`; write only `/kaggle/working/submission.csv`.
4. Check locally against your own predictions with `check_local.py` and `validate_strict.py`.
5. Hand PM the notebook folder and the experiment ID. PM pushes and submits, if the gate allows.

## 8b. GPU_DEV (RTX 4090 machine)
Per `docs/gpu_setup.md` in Nikhil's private repo (PM's setup note, not copied here): a second working session, GPU_DEV, runs on a separate machine with an RTX 4090 for the heavier training runs (for example NK-02c/d at full size, or the other members' larger models).
- **Branch:** GPU_DEV commits and pushes only to `gpu-dev`. PM reviews and merges. `main` is PM's.
- **Rules are the same:** no Kaggle submissions (PM only), no data, tokens or weights in git, aggregates only in printed output, free public external data only (charter rule 6). It keeps its own git-ignored `data/raw/` copy (Kaggle rule 2.4).
- **Reading list before work:** `docs/CHARTER.md`, `docs/RULES_CHECK.md` (the 2026-11-22 correction), `docs/kaggle_notebook_submission.md` and this document.
- **Comparability:** results from the GPU machine count only if they use the shared split, the np hold-out and the proxy report of section 3. Device and seed go in `meta.json`; CUDA and MPS runs may differ slightly (near-ties can reorder).
- What GPU_DEV is assigned is PM's call; this document does not assign it.

## 9. Open questions
1. **Submission 5's public score** (NK-04b ensemble + COCONUT, w 0.3, b 0): the first measurement of the hidden class mix and of what COCONUT gives. Until it arrives no expected score is claimed (sections 3.3, 5).
2. PubChem: allowed, not downloaded. Whether it is worth building depends on submission 5 (classes 2 beyond COCONUT, and the cost of more decoys per window).
3. Whether the Kaggle notebook with stored keys runs in minutes (expected; not measured on Kaggle).
4. Whether the order of SMILES in a cell is the rank, and whether the scorer deduplicates tautomers (Kaggle docs do not say).
5. A re-ranker on top of stage 1: the oracle (6.5) shows large headroom; nothing is built. Class 3 is not reachable by any pool we have.
6. Rule 13 wording in `docs/CHARTER.md` (PM); `tests/validate_submission.py` (QA) still checks an older format; W&B yes or no; the course cutoff date.
