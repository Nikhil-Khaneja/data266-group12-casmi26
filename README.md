# GEN-AI-Group12: Enveda CASMI 2026, molecule identification from mass spectra (DATA 266)

Kaggle competition: [Enveda CASMI 2026 – Molecule ID From Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra).
Task: given a molecule's MS/MS spectra, rank up to 25 candidate structures. Metric: MRR@25 on the InChIKey first block (tautomer-canonical).
Code competition: notebook only, 9 h limit, no internet.

GEN-AI-Group12 worked as two Kaggle teams, **Group A** (`GROUP_PROGRAMMING_12_a`) and **Group B** (`GROUP_PROGRAMMING_12_b`). This repo brings both teams' work together, with every member's original commit history.

## Results at a glance

**Best public score: 0.509.** It is built on public Kaggle notebooks (a multi-stage re-ranking stack), extended by Charvee and integrated by Sree in Group A; Manjot reached the same score in Group B from a public notebook. The base pipeline is community work and is credited in each member's folder.

**Best model built from scratch: 0.286** (Nikhil, NK-08: spectrum-to-fingerprint transformer with library and structure priors).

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
