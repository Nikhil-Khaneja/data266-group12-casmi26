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

**Contents:** [Results](#results) · [Problem and data](#problem-and-data) · [Best model: 0.509](#best-overall-0509-multi-stage-re-ranking-pipeline) · [Best from scratch: 0.286](#best-built-from-scratch-0286-nk-08) · [Team and individual work](#team-and-individual-work) · [Validation](#how-we-validated) · [What worked](#what-worked-by-approach) · [Lessons](#key-lessons) · [Layout](#repository-layout) · [Reproduce](#reproduce) · [Credits](#data-rules-and-credits)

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

![Best model built by each member](docs/figures/scores_by_member.png)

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

## Best overall (0.509): multi-stage re-ranking pipeline

**Legend:** dotted box = baseline part · solid box = add-ons · thick box = final full model.

![Architecture of the 0.509 model](docs/figures/arch_best_0509.png)

<details>
<summary><b>Stage-by-stage technical detail</b></summary>

| Stage | What it does |
|---|---|
| 1. Candidate pool | Competition library + COCONUT / LOTUS / NPAtlas + PubChem popularity prior; notebooks 07–08 add 47.7M virtual natural products |
| 2. Neural scoring | Spectrum → fingerprint model (fold-safe FPNet) + a learned candidate scorer trained on competition data |
| 3. Fragment check | MetFrag-lite: share of MS/MS intensity explained by ≤2-bond-cleavage fragments |
| 4. Mass rules | timsTOF mass prior, mass rank-1 rule, learned isomer re-ranker |
| 5. Molecular network | Similar test spectra ⇒ similar structures, anchored on known training structures |
| 6. External libraries | Rank-1 promotion from measured MS/MS libraries (MassBank, GNPS) |
| 7–8. Tail | Generated candidates inserted on ranks 3–25; learned fragment re-ranker on ranks 3–25 |
| 9–10. Priors | Adduct-pattern prior (APRIOR v2); one structure per test molecule (UNIQ) |
| **Add-on:** lossless finishing | Drops guesses that can never score (unparseable, duplicate key, salts, mass-impossible) and refills from earlier snapshots |
| **Add-on:** E180X | Demotes synthetic-library structures; the hidden test comes from biological extracts (0.500 → 0.501 in notebook 04) |
| **Add-on:** NPF prior | Prior over biosynthetic families (notebook 08) |

Every stage after the first is fail-closed: on an error or timeout it passes its input through unchanged.
**Honest reading:** the add-ons were combinations no public notebook had tried, but on top of the 0.509 base they did not move the public score. Details: [`group-a/charvee/README.md`](group-a/charvee/README.md).
</details>

---

## Best built from scratch (0.286): NK-08

![Architecture of NK-08](docs/figures/arch_nk08_0286.png)

![Score after each add-on](docs/figures/nk_progression.png)

<details>
<summary><b>Each step, with its offline evidence</b></summary>

| Step | Change | Public | Offline evidence |
|---|---|---|---|
| NK-01 (baseline) | Binned spectrum → MLP → Morgan-2048, cosine over training structures | 0.126 | – |
| NK-04b | Peak-set transformer (128 peaks, width 384, 4 layers), 3-seed ensemble, mass-error term, COCONUT pool | 0.250 | Pool size was the main gain |
| NK-05 | + library analog: similarity to train molecules whose spectra match best (weight 3.2) | 0.265 | Class 1-like 0.591 → 0.789, class 2-like unchanged |
| NK-06 | + structure prior: −0.2 synthetic-library-only, +0.2 COCONUT natural products | 0.275 | Gains on class 2-like data |
| NK-07 ❌ | + strong PubChem prior + 480,610 PubChem structures | 0.262 | +0.114 offline, but on a biased proxy (see lessons) |
| **NK-08** | NK-06 + weak PubChem documentation prior, 0.1·log10(1 + PubMed papers), no extra structures | **0.286** | Val A gain, 95% CI above 0 on both settings |

Runs on CPU in 23 minutes. Every step was pre-registered (rule written before the run) and checked by an independent QA re-implementation.
Write-ups: [`group-b/docs/track1_summary.md`](group-b/docs/track1_summary.md), [`group-b/docs/nk07_postmortem.md`](group-b/docs/nk07_postmortem.md).
</details>

---

## Team and individual work

| Member | Group | Approach | Best own model | On the public stack | Folder |
|---|---|---|---|---|---|
| Nikhil Khaneja | B | Peak-set transformer → fingerprint, library and structure priors | **0.286** (NK-08) | – | [`group-b/members/nikhil`](group-b/members/nikhil/) |
| Samruddhi Chitnis | A | Contrastive spectrum–molecule model, gated library fusion, COCONUT pool | 0.204 | – | [`group-a/samruddhi`](group-a/samruddhi/) |
| Shibin Biji Thomas | B | Rule-based then learned in-silico fragmentation | 0.202 (SB-02) | – | [`group-b/members/shibin`](group-b/members/shibin/) |
| Yashashree Shinde | A | Fingerprint prediction + library search, then LightGBM ranker | 0.199 (v1) | – | [`group-a/yashashree`](group-a/yashashree/) |
| Saket | B | MSP spectral library retrieval | 0.151 | – | [`group-b/members/saket`](group-b/members/saket/) |
| Sree Datta Bachampally | A | Learning to rank (LambdaRank, binary LightGBM); leakage-resistant validation | 0.146 (B, C) | 0.509 (E, F) | [`group-a/sree`](group-a/sree/) |
| Manjot Kaur | B | Mass-filtered library search, spectral-entropy similarity | 0.137 (MK-00) | 0.509 | [`group-b/members/manjot`](group-b/members/manjot/) |
| Charvee Saraiya | A | Library search, then extensions to the public stack | 0.126 | **0.509** (07, 08) | [`group-a/charvee`](group-a/charvee/) |

<details>
<summary><b>Nikhil (B): fingerprint transformer + priors</b></summary>

Spectrum → predicted fingerprint → rank candidates in the mass window, then three rescoring steps (library analog, structure prior, PubChem documentation prior), each pre-registered and QA-checked. 0.126 → 0.286.
Did not work: a two-stage LightGBM re-ranker (learned the candidate's source instead of chemistry), and NK-07 (0.262).
</details>

<details>
<summary><b>Samruddhi (A): contrastive spectrum–molecule model</b></summary>

Model A (spectrum and molecule encoders in a shared space) → + gated library search (τ = 0.5) → + COCONUT pool. Public 0.118 → 0.138 → **0.204**. Model C adds hard negatives.
Lesson: the COCONUT pool gave the biggest jump, because most hidden molecules are not training structures.
</details>

<details>
<summary><b>Shibin (B): in-silico fragmentation</b></summary>

SB-01: depth-2 single-bond breaks, fragment masses matched to peaks (tolerance 0.005), 0.163. SB-02: bond-break weights learned with L2 logistic regression on 28 bond features, **0.202**.
</details>

<details>
<summary><b>Yashashree (A): fingerprint + library search</b></summary>

v1: linear weights over fingerprint and library-search signals with an atlas bank, **0.199**. v2: LightGBM ranker + COCONUT bank, 0.170: better on validation, worse on the leaderboard.
</details>

<details>
<summary><b>Saket (B): MSP library retrieval</b></summary>

Spectral retrieval over training spectra within the mass window, with mass-only and global fallbacks. 0.140 → **0.151**.
</details>

<details>
<summary><b>Sree (A): learning to rank</b></summary>

LambdaRank and binary LightGBM rankers over candidate features (A 0.139, B 0.146, C 0.146). D/D2 built leakage-resistant validation (source hold-out, random masking), which showed earlier validation gains were optimistic. E/F integrate the ranker into the team stack (0.509).
</details>

<details>
<summary><b>Manjot (B): library search baseline</b></summary>

MK-00: neutral mass from precursor and adduct, candidates within 10 ppm, best spectral-entropy similarity per candidate. 0.922 on local validation but **0.137** public: the gap shows the hidden test is mostly not in the library. Also ran a public notebook (0.509) with prepared override experiments.
</details>

<details>
<summary><b>Charvee (A): library search → public stack extensions</b></summary>

Own library search (0.126, 0.088), then reproduced the public multi-stage stack (0.500) and added E180X demotion (0.501), lossless finishing and the NPF prior (**0.509**). An offline PubChem re-scorer (09) looked like +0.037 until a benchmark leak was found; without it the gain was not significant, so it was not submitted.
</details>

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
