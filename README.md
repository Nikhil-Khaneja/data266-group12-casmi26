# GEN-AI-Group12: Enveda CASMI 2026, molecule identification from mass spectra (DATA 266)

Kaggle competition: [Enveda CASMI 2026 – Molecule ID From Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra).
Task: given a molecule's MS/MS spectra, rank up to 25 candidate structures. Metric: MRR@25 on the InChIKey first block (tautomer-canonical).
Code competition: notebook only, 9 h limit, no internet.

GEN-AI-Group12 worked as two Kaggle teams, **Group A** (`GROUP_PROGRAMMING_12_a`) and **Group B** (`GROUP_PROGRAMMING_12_b`). This repo brings both teams' work together, with every member's original commit history.

## Results at a glance

| | Model | Public MRR@25 | Owner |
|---|---|---|---|
| **Best overall** | Multi-stage re-ranking stack + virtual natural-product pool + lossless finishing (notebooks 07/08) | **0.509** | Charvee (Group A); same score reached by Sree (E/F) and Manjot |
| **Best model built from scratch** | NK-08: peak-set transformer → fingerprint, ranked over train + COCONUT, with library and structure priors | **0.286** | Nikhil (Group B) |
| **Baseline, Group A** | Spectral library search (modified cosine + entropy similarity) | 0.126 | Charvee (01) |
| **Baseline, Group B** | NK-01: spectrum → fingerprint MLP, cosine ranking over training structures | 0.126 | Nikhil |
| Floor | Candidates in mass window, ordered by mass error only (no model) | 0.108 | Group B sanity check |

From baseline to best: **0.126 → 0.509** overall (the jump comes from the public stack and its large external libraries), and **0.126 → 0.286** for the model built from scratch.
The 0.509 pipeline is community work from public Kaggle notebooks; credits are in [`group-a/charvee/README.md`](group-a/charvee/README.md#credits).

Legend for the diagrams below: **dotted block = baseline part**, solid block = add-ons, thick block = final full model.

### Best overall (0.509): multi-stage re-ranking pipeline

```mermaid
flowchart LR
  subgraph BASE["Baseline: public multi-stage stack (0.500 → 0.509 public notebook)"]
    direction TB
    B1["1. Candidate pool<br/>competition library + COCONUT / LOTUS / NPAtlas<br/>+ PubChem popularity prior<br/>+ 47.7M virtual natural products"]
    B2["2. Neural scoring<br/>spectrum → fingerprint model<br/>+ learned candidate scorer"]
    B3["3. Fragment check (MetFrag-lite)"]
    B4["4. Mass rules + isomer re-ranker"]
    B5["5. Molecular network over the test set"]
    B6["6. External MS/MS libraries<br/>(MassBank, GNPS) rank-1 promotion"]
    B7["7–8. Tail expansion + fragment re-ranker<br/>(ranks 3–25)"]
    B8["9–10. Adduct-pattern prior (APRIOR v2)<br/>+ one structure per molecule (UNIQ)"]
    B1 --> B2 --> B3 --> B4 --> B5 --> B6 --> B7 --> B8
  end
  subgraph ADD["Add-ons (Charvee)"]
    direction TB
    A1["Lossless finishing<br/>drop unscorable guesses (unparseable,<br/>duplicate key, salts, mass-impossible),<br/>refill from earlier snapshots"]
    A2["E180X: demote synthetic-library<br/>structures (tested in 04: 0.500 → 0.501)"]
    A3["NPF prior: biosynthetic-family prior<br/>(notebook 08)"]
  end
  subgraph FINAL["Final full model: notebooks 07 / 08"]
    F1["Top-25 per molecule<br/><b>public 0.509</b>"]
  end
  BASE --> ADD --> FINAL
  style BASE stroke-dasharray: 6 4,fill:none
  style ADD fill:none
  style FINAL stroke-width:3px,fill:none
```

Honest reading: the add-ons were combinations no public notebook had tried, but on top of the 0.509 base they did not move the public score (07 and 08 both 0.509). Every later stage is fail-closed: if it errors or runs out of time, it passes its input through unchanged.

### Best built from scratch (0.286): NK-08

```mermaid
flowchart LR
  subgraph BASE["Baseline: NK-01 (0.126)"]
    direction TB
    N1["Binned MS/MS spectrum"] --> N2["MLP → Morgan-2048 fingerprint"]
    N2 --> N3["Cosine vs candidates in a 10 ppm<br/>mass window (training structures only)"]
  end
  subgraph ADD["Add-ons (each tested offline before submitting)"]
    direction TB
    S1["Peak-set transformer (128 strongest peaks,<br/>width 384, 4 layers), 3-seed ensemble<br/>+ mass-error term<br/>+ COCONUT pool (720,913 structures)<br/><b>0.250</b>"]
    S2["+ Library analog score: similarity to train<br/>molecules whose spectra match best<br/><b>0.265</b>"]
    S3["+ Structure prior: −0.2 synthetic-library-only,<br/>+0.2 COCONUT natural products<br/><b>0.275</b>"]
    S4["+ PubChem documentation prior<br/>0.1 · log10(1 + PubMed papers)<br/><b>0.286</b>"]
    S1 --> S2 --> S3 --> S4
  end
  subgraph FINAL["Final full model: NK-08"]
    F2["Top-25 per molecule<br/><b>public 0.286</b><br/>CPU only, 23 min"]
  end
  BASE --> ADD --> FINAL
  style BASE stroke-dasharray: 6 4,fill:none
  style ADD fill:none
  style FINAL stroke-width:3px,fill:none
```

What did not work on this path: a LightGBM re-ranker (learned the candidate's source, not chemistry) and NK-07 (a stronger PubChem prior plus 480k extra PubChem structures: +0.114 offline, 0.262 public). Details: [`group-b/docs/track1_summary.md`](group-b/docs/track1_summary.md).

### Every member's best

| Member | Group | Own approach | Best own model (public) | Score on the public stack |
|---|---|---|---|---|
| [Nikhil Khaneja](group-b/members/nikhil/) | B | Peak-set transformer predicting fingerprints, ranked over train + COCONUT, then library analog, structure and PubChem documentation priors | **0.286** (NK-08) | – |
| [Samruddhi Chitnis](group-a/samruddhi/) | A | Contrastive spectrum–molecule model (A, C with hard negatives), gated library fusion, COCONUT pool | 0.204 | – |
| [Shibin Biji Thomas](group-b/members/shibin/) | B | Rule-based in-silico fragmentation, then learned bond-break weights | 0.202 (SB-02) | – |
| [Yashashree Shinde](group-a/yashashree/) | A | Fingerprint prediction + library search, linear weights, then LightGBM ranker | 0.199 (v1) | – |
| [Saket](group-b/members/saket/) | B | MSP spectral library retrieval | 0.151 | – |
| [Sree Datta Bachampally](group-a/sree/) | A | Learning-to-rank (LambdaRank and binary LightGBM) on candidate features; leakage-resistant validation | 0.146 (B, C) | 0.509 (E, F: team integration) |
| [Manjot Kaur](group-b/members/manjot/) | B | Mass-filtered library search, spectral-entropy similarity | 0.137 (MK-00) | 0.509 (public notebook, unchanged) |
| [Charvee Saraiya](group-a/charvee/) | A | Spectral library search, then analogs and formula isomers; extensions to the public stack (APRIOR v2, E180X demotion, lossless finishing, NPF prior) | 0.126 | **0.509** (07, 08) |

Public scores use about 31% of the hidden test, so differences under about 0.03 are within noise.

## What worked, by approach

| Approach | Members | Best public | Lesson |
|---|---|---|---|
| Public multi-stage stack (community libraries, neural scorer, re-ranking) | Charvee, Sree, Manjot | 0.509 | Large external spectral libraries and virtual natural-product pools dominate; our additions did not move the public score beyond 0.509. |
| Spectrum → fingerprint + candidate retrieval | Nikhil, Yashashree | 0.286 | The candidate pool matters most (train only 0.126 → with COCONUT 0.250); priors added +0.036 over two steps. |
| Contrastive spectrum–molecule embedding | Samruddhi | 0.204 | Adding the COCONUT pool gave the biggest jump (0.138 → 0.204). |
| In-silico fragmentation | Shibin | 0.202 | Learned bond-break weights beat fixed rules (0.163 → 0.202). |
| Learning to rank | Sree, Yashashree | 0.170 | Gains offline; careful, leakage-resistant validation showed much of the gain was optimistic. |
| Pure spectral library search | Charvee, Manjot, Saket | 0.151 | Scores high offline (0.92) but low on the hidden test: most hidden molecules are not in the training library. |

Common finding across both teams: validation on training-library molecules overstates the hidden-test score, because most hidden molecules are new structures. Coverage of the candidate pool is the main limit.

## Repository layout

```
group-a/                     Group A (from CharveeSaraiya/Data266_groupProject, history kept)
  README.md                  Group A's own overview and submission history
  charvee/  samruddhi/  sree/  yashashree/
group-b/                     Group B (from Nikhil-Khaneja/casmi26-groupb-team, history kept)
  README.md                  Group B's overview and scoreboard
  members/nikhil/  members/shibin/  members/saket/  members/manjot/
  shared/  tools/  tests/    common code (metric, split, tautomer keys, candidate pool, evaluation)
  docs/                      plan, rules check, experiment log, submission log, post-mortems
docs/                        combined report and presentation (to be added)
```

Each member's folder has a README with their method, scores and what did not work.

## Branches

Every member has a branch named after them (`charvee`, `samruddhi`, `sree`, `yashashree`, `nikhil`, `shibin`, `saket`, `manjot`). Work goes to your own branch first, then a pull request into `main` (merge commit, not squash).
To see one person's commits: **Insights → Contributors**, or `git log --author="<name>"`.

## Data and rules

Competition data is not in this repo (it is mounted on Kaggle). External data used: COCONUT (CC BY 4.0), PubChem (NCBI/NLM), and the public Kaggle datasets listed in each notebook's `kernel-metadata.json`. No NIST data. Per-molecule predictions, weights and raw data are not committed.
