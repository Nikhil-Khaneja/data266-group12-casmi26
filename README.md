# GEN-AI-Group12: Enveda CASMI 2026, molecule identification from mass spectra

![Best public score](https://img.shields.io/badge/best%20public%20MRR%4025-0.509-2370cd)
![Best built from scratch](https://img.shields.io/badge/best%20from%20scratch-0.286-257de0)
![Baseline](https://img.shields.io/badge/baseline-0.126-9c9c9c)
![Members](https://img.shields.io/badge/members-8-666666)
![Course](https://img.shields.io/badge/DATA%20266-group%20project-666666)

DATA 266 group project, entry in the Kaggle code competition
[Enveda CASMI 2026 – Molecule ID From Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra).
For each unknown molecule, return up to 25 ranked candidate structures from its MS/MS spectra.
**Metric:** MRR@25 on the tautomer-canonical InChIKey first block (InChIKey14).

GEN-AI-Group12 competed as two Kaggle teams, **Group A** (`GROUP_PROGRAMMING_12_a`) and **Group B** (`GROUP_PROGRAMMING_12_b`).
This repo brings both together, with every member's original commit history.

**Contents:** [Results](#results) · [Problem and data](#problem-and-data) · [Individual work, ranked](#individual-work-ranked-by-best-public-score) · [Validation](#how-we-validated) · [What worked](#what-worked-by-approach) · [Lessons](#key-lessons) · [Layout](#repository-layout) · [Reproduce](#reproduce) · [Credits](#data-rules-and-credits)

---

## Results

| | Model | Public MRR@25 | Owner |
|---|---|---|---|
| 🥇 **Best overall** | Multi-stage re-ranking stack + virtual natural-product pool + lossless finishing (notebooks 07 / 08) | **0.509** | Charvee (A); same score from Sree's integration (E, F) and Manjot's public-notebook run |
| 🛠️ **Best built from scratch** | NK-08: peak-set transformer → fingerprint, ranked over train + COCONUT, with library and structure priors | **0.286** | Nikhil (B) |
| 📏 Baseline, Group A | Spectral library search (modified cosine + entropy similarity) | 0.126 | Charvee (01) |
| 📏 Baseline, Group B | NK-01: binned spectrum → MLP → Morgan fingerprint, cosine ranking | 0.126 | Nikhil |
| Floor | Candidates in the mass window, ordered by mass error only | 0.108 | Group B sanity check |

**Baseline → best:** 0.126 → **0.509** overall (the jump comes from the public stack and its large external libraries), and 0.126 → **0.286** for the model we built from scratch.
Public scores use about 31% of the hidden test, so gaps under about **0.03 are within noise**. The public leader is about 0.56.

![Members ranked by best public score: public-stack runs in orange, own models in blue](docs/figures/scores_by_member.png)

---

## Problem and data

| | |
|---|---|
| **Input** | MS/MS spectra (m/z and intensity lists), precursor m/z, adduct, ion mode, collision energy |
| **Output** | Up to 25 SMILES per molecule, ranked |
| **Train** | 2,539,608 spectra of 275,810 molecules (InChIKey14), several public libraries plus the synthetic `enveda-180` library |
| **Hidden test** | About 400 molecules, about 1,500 spectra (1–16 per molecule), all Bruker timsTOF, 10 adducts |
| **Hidden-test classes** | 1: structure has public reference spectra · 2: in PubChem/COCONUT but no public spectra · 3: novel |
| **Limits** | Notebook only, 9 h, no internet; 5 submissions a day per team |

The class mix is the core difficulty: library search solves class 1, but most hidden molecules are class 2 or 3, so **coverage of the candidate pool limits every method**.

<details>
<summary><b>Data cleansing and transformation</b> (click to expand)</summary>

- **Keys:** every structure is reduced to a tautomer-canonical InChIKey14 (RDKit), the same key the metric uses, so duplicates and tautomers collapse to one candidate.
- **Candidate pools:** training structures (275,810) + COCONUT natural products, deduplicated → 720,913 structures (Group B); Group A's stack adds LOTUS, NPAtlas, PubChem and 47.7M virtual natural products.
- **Mass window:** neutral mass from precursor m/z and adduct (10 adducts), candidates within 10 ppm.
- **Spectra:** binned vectors (NK-01), top-128 peak sets for the transformer (NK-04b onwards), entropy-weighted and L2-normalised peaks for library search.
- **Checks:** a data check on the competition files (`group-b/docs/data_check.md`) found that the placeholder test spectra also appear in `train.parquet`; that is a property of the placeholder only, and no model uses it.
- **Leakage guards:** no external dataset may carry a flag that reveals train membership (Kaggle rule 2.4b); one PubChem file was rebuilt for that reason.
</details>

---

## Individual work, ranked by best public score

Ranked by the best public score each member reached; ties are broken by their own model's score. Each section covers the approach, the results and what did not work. Every member's folder has the full write-up.

| Rank | Member | Group | Best public | Own model (built from scratch) | Folder |
|---|---|---|---|---|---|
| 1 | [Charvee Saraiya](#1-charvee-saraiya-group-a-0509) | A | **0.509** | 0.126 library search | [`group-a/charvee`](group-a/charvee/) |
| 2 | [Sree Datta Bachampally](#2-sree-datta-bachampally-group-a-0509) | A | **0.509** | 0.146 LightGBM ranker | [`group-a/sree`](group-a/sree/) |
| 3 | [Manjot Kaur](#3-manjot-kaur-group-b-0509) | B | **0.509** | 0.137 entropy library search | [`group-b/members/manjot`](group-b/members/manjot/) |
| 4 | [Nikhil Khaneja](#4-nikhil-khaneja-group-b-0286) | B | **0.286** | 0.286 fingerprint transformer + priors | [`group-b/members/nikhil`](group-b/members/nikhil/) |
| 5 | [Samruddhi Chitnis](#5-samruddhi-chitnis-group-a-0204) | A | 0.204 | 0.204 contrastive two-tower | [`group-a/samruddhi`](group-a/samruddhi/) |
| 6 | [Shibin Biji Thomas](#6-shibin-biji-thomas-group-b-0202) | B | 0.202 | 0.202 learned fragmentation | [`group-b/members/shibin`](group-b/members/shibin/) |
| 7 | [Yashashree Shinde](#7-yashashree-shinde-group-a-0199) | A | 0.199 | 0.199 fingerprint + library fusion | [`group-a/yashashree`](group-a/yashashree/) |
| 8 | [Saket](#8-saket-group-b-0151) | B | 0.151 | 0.151 entropy library retrieval | [`group-b/members/saket`](group-b/members/saket/) |

---

### 1. Charvee Saraiya (Group A): 0.509

**Role:** Group A's best pipeline. Built her own library search first, then reproduced the public multi-stage stack and extended it with stages no public notebook had combined.

![Architecture of the 0.509 model: baseline public stack (dotted), Charvee's add-ons, final model](docs/figures/arch_best_0509.png)

**Legend:** dotted box = baseline part · solid box = add-ons · thick box = final full model.

| # | Notebook | Public | What changed |
|---|---|---|---|
| 01 | Library search baseline | 0.126 | Modified cosine + spectral entropy, reciprocal-rank fusion over a molecule's spectra |
| 02 | + analogs, formula isomers | 0.088 | Neutral-mass windows, Morgan analog propagation, formula-isomer candidates |
| 03 | Public stack reproduction | 0.500 | Reproduced the public multi-stage re-ranking stack |
| 04 | + APRIOR v2, lossless finishing, E180X | 0.501 | Appended synthetic-library demotion from a second public notebook |
| 05, 06 | Ablations | 0.501 | Network anchors 5 → 10; E180X tier B off: no change |
| **07** | **Virtual-NP stack + lossless finishing** | **0.509** | Added finishing (with snapshot refill) to the 0.509 virtual natural-product notebook |
| 08 | + NPF prior | 0.509 | Biosynthetic-family prior |
| 09 | Offline PubChem re-scorer | not submitted | Apparent +0.037 came from a benchmark leak; without it not significant |

<details>
<summary><b>Stage-by-stage technical detail of the 0.509 pipeline</b></summary>

| Stage | What it does |
|---|---|
| 1. Candidate pool | Competition library + COCONUT / LOTUS / NPAtlas + PubChem popularity prior; 07–08 add 47.7M virtual natural products |
| 2. Neural scoring | Spectrum → fingerprint model (fold-safe FPNet) + learned candidate scorer |
| 3. Fragment check | MetFrag-lite: share of MS/MS intensity explained by ≤2-bond-cleavage fragments |
| 4. Mass rules | timsTOF mass prior, mass rank-1 rule, learned isomer re-ranker |
| 5. Molecular network | Similar test spectra ⇒ similar structures, anchored on known training structures |
| 6. External libraries | Rank-1 promotion from measured MS/MS libraries (MassBank, GNPS) |
| 7–8. Tail | Generated candidates on ranks 3–25; learned fragment re-ranker on ranks 3–25 |
| 9–10. Priors | Adduct-pattern prior (APRIOR v2); one structure per test molecule (UNIQ) |
| Add-on: lossless finishing | Drops guesses that can never score (unparseable, duplicate key, salts, mass-impossible), refills from earlier snapshots |
| Add-on: E180X | Demotes synthetic-library structures; the hidden test comes from biological extracts |
| Add-on: NPF prior | Prior over biosynthetic families |

Every stage after the first is fail-closed: on an error or timeout it passes its input through unchanged.
</details>

**What did not work:** pure library search (0.088–0.126): most test structures are not in the training library. The add-ons in 07–08 did not move the public score beyond the 0.509 base.

---

### 2. Sree Datta Bachampally (Group A): 0.509

**Role:** feature engineering and learning to rank; integrated her ranker into the team's 0.509 stack.

- **Features:** 37 engineered candidate features in two sets (FS1, FS2).
- **Models:** LightGBM LambdaRank vs binary classification.
- **Validation research:** selective reference masking (D) and source-holdout / random-mask validation (D2) to measure leakage.
- **Integration:** fixed-weight (E) and adaptive (F) blending of her ranker into Charvee's 0.509 notebook.

| Exp | Approach | Validation MRR@25 | Public |
|---|---|---|---|
| A | LambdaRank, FS1 | 0.816 | 0.139 |
| B | LambdaRank, FS1 + FS2 | 0.831 | **0.146** |
| C | Binary, FS1 + FS2 | 0.831 | **0.146** |
| D | Selective reference masking | 0.938* | – |
| D2 | Source-holdout / random-mask validation | 0.814 / 0.637 | – |
| E | Fixed-weight team integration | 0.822 | **0.509** |
| F | Adaptive team integration | 0.812 | **0.509** |

\*D had a validation-design flaw, so its score is not a reliable estimate.

**What did not work:** E and F matched 0.509 but did not improve on it. D2 showed that earlier validation numbers were optimistic once leakage was controlled (0.83 → 0.64 under random masking).

---

### 3. Manjot Kaur (Group B): 0.509

**Role:** library-search baseline for Group B, then experiments on a public notebook.

- **MK-00, own baseline:** neutral mass from precursor m/z and adduct → all training structures within 10 ppm → score = mean over the molecule's spectra of the best spectral-entropy similarity to that candidate's library spectra.
- **Public notebook:** `pablodiegoo/enveda-casmi26-starter-notebook` run unchanged as a reference (0.509), with two prepared override experiments: cross-adduct external library matching (Exp A) and a higher neural weight on ranks 2–25 (Exp B).

| Model | Local validation | Public |
|---|---|---|
| MK-00 library search (entropy similarity) | 0.922 (hit@25 1.000) | 0.137 |
| Public starter notebook (unchanged) | – | 0.509 |

**What did not work:** library search scores 0.92 locally (class 1 only) but 0.137 on the leaderboard: the hidden test is mostly class 2 and 3. Exp A's first run placed the override above the configuration cell, so it had no effect.

---

### 4. Nikhil Khaneja (Group B): 0.286

**Role:** Group B's best model built from scratch; team plan, validation framework and submissions for Group B.

![Architecture of NK-08: NK-01 baseline (dotted), add-ons with the score after each, final model](docs/figures/arch_nk08_0286.png)

![Score after each add-on](docs/figures/nk_progression.png)

| Step | Change | Public | Offline evidence |
|---|---|---|---|
| NK-01 (baseline) | Binned spectrum → MLP → Morgan-2048, cosine over training structures | 0.126 | – |
| NK-04b | Peak-set transformer (128 peaks, width 384, 4 layers), 3-seed ensemble, mass-error term, COCONUT pool | 0.250 | Pool size was the main gain |
| NK-05 | + library analog score (weight 3.2) | 0.265 | Class 1-like 0.591 → 0.789, class 2-like unchanged |
| NK-06 | + structure prior: −0.2 synthetic-library-only, +0.2 COCONUT | 0.275 | Gains on class 2-like data |
| NK-07 ❌ | + strong PubChem prior + 480,610 PubChem structures | 0.262 | +0.114 offline on a biased proxy |
| **NK-08** | NK-06 + weak PubChem documentation prior, 0.1·log10(1 + PubMed papers) | **0.286** | Val A gain, 95% CI above 0 on both settings |

CPU only, 23 minutes. Every step was pre-registered and checked by an independent QA re-implementation.

**What did not work:** a two-stage LightGBM re-ranker (learned the candidate's source instead of chemistry) and NK-07 (offline +0.114, public −0.013). Write-ups: [`track1_summary.md`](group-b/docs/track1_summary.md), [`nk07_postmortem.md`](group-b/docs/nk07_postmortem.md), [`stage2_postmortem.md`](group-b/docs/stage2_postmortem.md).

---

### 5. Samruddhi Chitnis (Group A): 0.204

**Role:** contrastive spectrum ↔ molecule embedding, and fast inference.

- **Two towers, symmetric InfoNCE (CLIP-style) loss:**
  - spectrum tower: top-64 peaks binned at 1 Da + neutral losses, sqrt intensities, adduct, precursor m/z, collision energy, timsTOF flag → MLP 2048 → 1024 → 512;
  - molecule tower: Morgan-2048 (r = 2) → MLP 2048 → 1024 → 512.
- **Ranking:** average the molecule's spectrum embeddings; rank candidates within 10 ppm by cosine.
- **Model C:** adds 8 hard negatives per molecule (isomers within 10 ppm).
- **Gated library search:** `score = cos_emb + 4 · max(0, cos_lib − τ)`, so library matches only count above a threshold.
- **Inference:** precomputed INT8 candidate embeddings; 3.5 s for 1,213 spectra on CPU.

| Version | Change | Val class 1 | Val class 2 | Public |
|---|---|---|---|---|
| v2 | Model A, training structures as candidates | 0.607 | 0.000 | 0.118 |
| v3 | + gated library search (τ = 0.5) | 0.840 | 0.000 | 0.138 |
| v4 | + COCONUT pool (431,744 structures) | 0.766 | 0.309 | **0.204** |
| – | Model C, hard negatives | 0.758 | 0.338 | – |

**What did not work:** ungated library fusion raised class 1 to 0.91 but dropped class 2 to 0.30, because candidates with reference spectra outranked true answers that have none; the gate fixed it.

---

### 6. Shibin Biji Thomas (Group B): 0.202

**Role:** in-silico fragmentation scoring, which needs no reference spectra and so targets hidden classes 2 and 3.

- **SB-01, rule-based:** break every non-ring single bond (one or two breaks) and ring bond pairs; match fragment ions (adduct-specific carriers ± H) to peaks within 0.005 Da; score = intensity-weighted explained share, z-scored in the window, minus a mass-error term.
- **SB-02, learned:** L2 logistic regression (numpy, Newton) on 28 bond features predicts which bonds break, trained on 30,000 training molecules; held-out AUC 0.755 (positive mode), 0.746 (negative). Fragment weight = p(bond).

| Model | Val A V-sim (+COCONUT) | NP proxy 0% (+COCONUT) | Public |
|---|---|---|---|
| Mass error only | 0.146 | 0.248 | 0.108 |
| SB-01 rules | 0.531 | 0.360 | 0.163 |
| **SB-02 learned bond weights** | **0.593** | **0.381** | **0.202** |

**What did not work:** SB-01 was validated on the train-only pool but submitted with COCONUT, which adds natural-product isomers with near-identical fragments; validating on the submission's pool made SB-02's estimate match Kaggle.

---

### 7. Yashashree Shinde (Group A): 0.199

**Role:** fusion of a learned fingerprint model with library search.

- **Mass window:** 5 ppm, measured on timsTOF training rows; candidates = training structures + an external candidate bank.
- **Library score:** peak-matching cosine against the candidate's training spectra.
- **Fingerprint score:** `SpecNet` (EmbeddingBag over binned fragment and neutral-loss peaks → MLP) predicts Morgan-2048; candidates scored by similarity.
- **Combination:** v1 linear weights (grid search); v2 LightGBM LambdaRank on 17 relative features.

| Notebook | Bank | Val A | Val B | Public |
|---|---|---|---|---|
| **v1: linear weights** | CASMI structure atlas v2 (734,535) | 0.921 | 0.469 | **0.199** |
| v2: LightGBM ranker | COCONUT (491,579) | 0.867 | 0.713 | 0.170 |

Single signals (v1): library only A 0.923 / B 0.134; fingerprint only A 0.692 / B 0.540. The fingerprint model is what finds molecules without training spectra.

**What did not work:** v2 improved validation B (0.47 → 0.71) but scored lower on Kaggle; it changed the bank, epochs, validation size and scorer at once, so the cause can't be isolated.

---

### 8. Saket (Group B): 0.151

**Role:** large-scale spectral library retrieval.

- **B0, streaming spectral library:** scans all 2,539,608 training spectra in batches (numba), precursor window 30 ppm / 0.01 Da, fragment tolerance 0.02 Da, top 128 peaks, up to 100 spectral candidates per spectrum with mass-only and global fallbacks; 960,777 spectral comparisons, about 13 minutes on Kaggle.
- **B1, entropy matching:** peak centroiding and spectral-entropy similarity instead of B0's scoring, with a source-held-out validation panel.

| Version | Change | Public |
|---|---|---|
| B0 | Streaming spectral library retrieval | 0.140 |
| **B1** | + entropy similarity, peak centroiding | **0.151** |

**What did not work:** the first `casmi26-baseline` notebook failed twice on Kaggle's hidden-test rerun; retrieval alone is capped because most hidden molecules have no library spectra.

---

## How we validated

| Practice | Where |
|---|---|
| **Val A / Val B split** of training molecules: tune on Val A freely; open Val B once per submitted model | Group B, `group-b/shared/split.py` |
| **Natural-product proxy:** 250 held-out natural products, with 0% and 75% of the answers removed from the pool to mimic class 2 | Group B, `group-b/shared/proxy.py` |
| **Pre-registration:** the success rule is written before the run; post hoc choices are labelled | Group B, `group-b/docs/experiment_log.md` |
| **Leakage-resistant validation:** source hold-out and random masking | Group A, Sree (D, D2) |
| **Benchmark leak audit:** caught a +0.037 gain that came from the benchmark itself | Group A, Charvee (09) |
| **Kaggle checks:** strict submission validator and run check before any submission | `group-b/tools/kaggle/` |

---

## What worked, by approach

| Approach | Members | Best public | Takeaway |
|---|---|---|---|
| Public multi-stage stack | Charvee, Sree, Manjot | 0.509 | Large external libraries and virtual natural-product pools dominate |
| Spectrum → fingerprint + retrieval | Nikhil, Yashashree | 0.286 | Pool coverage first (0.126 → 0.250), then priors (+0.036) |
| Contrastive embedding | Samruddhi | 0.204 | COCONUT pool gave the biggest jump |
| In-silico fragmentation | Shibin | 0.202 | Learned bond weights beat fixed rules |
| Learning to rank | Sree, Yashashree | 0.170 | Validation gains were optimistic once leakage was controlled |
| Pure library search | Charvee, Manjot, Saket | 0.151 | 0.92 offline, low on the hidden test: most answers are not in the library |

---

## Key lessons

1. **Candidate coverage beats ranking.** Every member's biggest jump came from a larger pool, not a better scorer.
2. **Validation on library molecules overstates the hidden-test score.** Class 1-style validation reached 0.92; the leaderboard stayed near 0.15 for library methods.
3. **A proxy can share your feature's bias.** NK-07 gained +0.114 on a natural-product proxy of famous molecules and lost 0.013 on Kaggle; Val A had predicted almost no gain.
4. **Write the rule before the run.** Pre-registration stopped tuning on the test signal and made each submission readable.
5. **Change one thing per submission.** With ±0.03 noise, only single changes can be interpreted.

---

## Repository layout

```
README.md                    this page
docs/figures/                diagrams and charts used here (Mermaid sources included)
group-a/                     Group A (from CharveeSaraiya/Data266_groupProject, history kept)
  README.md                  Group A overview and submission history
  charvee/  samruddhi/  sree/  yashashree/
group-b/                     Group B (from Nikhil-Khaneja/casmi26-groupb-team, history kept)
  README.md                  Group B overview and scoreboard
  members/nikhil|shibin|saket|manjot/   README, src/, configs/, reports/, kaggle/
  shared/                    split, metric, tautomer key, candidate pool, proxy, predictions
  tools/                     evaluate.py, new_experiment.py, Kaggle submission checkers
  tests/                     unit tests (data tests skip without data/)
  docs/                      plan, rules check, experiment log, submission log, post-mortems
```

**Branches:** one per member (`charvee`, `samruddhi`, `sree`, `yashashree`, `nikhil`, `shibin`, `saket`, `manjot`). Push to your own branch, then open a pull request into `main` (merge commit, not squash). To see one person's commits: **Insights → Contributors**, or `git log --author="<name>"`.

---

## Reproduce

**Kaggle notebooks** (each member's `kaggle/` or numbered folder):
```bash
# set "id" in kernel-metadata.json to your own Kaggle user first
kaggle kernels push -p <folder>
kaggle competitions submit -c enveda-CASMI26-molecule-id-mass-spectra -k <user>/<slug> -v <version> -f submission.csv
```
Weights and wheels live in private Kaggle datasets, listed in each `kernel-metadata.json`.

**Group B tests:**
```bash
cd group-b
python3 -I tests/test_mrr.py
python3 -I tests/test_validate_submission.py
```

---

## Data, rules and credits

- **Competition data** is not in this repo; it is mounted on Kaggle. No per-molecule predictions, weights or credentials are committed.
- **External data:** COCONUT (CC BY 4.0); PubChem (National Center for Biotechnology Information, U.S. National Library of Medicine); public Kaggle datasets listed in each `kernel-metadata.json`. **No NIST data in our own datasets**; the public stack's community datasets are listed in its notebooks' metadata.
- **Public notebooks:** the 0.509 pipeline builds on public Kaggle work by omerfarukmerey, kozykappa, goodpjw2008, mathleteutd, ishankarnick, romanrozen, heliosli and busyaprime, with models and datasets from sanpier, dmitriigluzdov, taeyangg4, samartalwar, popwenman, bgunshui and ishankarnick. Manjot's 0.509 run uses `pablodiegoo/enveda-casmi26-starter-notebook`.
