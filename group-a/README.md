# DATA 266 Group Project — Enveda CASMI 2026: Molecule ID from Mass Spectra

Kaggle competition: [Enveda CASMI 2026 – Molecule ID From Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)
Kaggle team: `GROUP_PROGRAMMING_12_a`

The goal is to predict the 2D structure (SMILES) of small molecules from their tandem mass spectra (MS/MS), and submit a
ranked list of up to 25 candidates per molecule.

## Repository layout

Each team member has their own folder. A member's folder holds only the submissions made from that member's Kaggle
account, plus a README describing the architecture behind them.

| Folder | Member | Kaggle user |
|--------|--------|-------------|
| [`charvee/`](charvee/) | Charvee Saraiya | `charveesaraiya` |
| [`yashashree/`](yashashree/) | Yashashree Shinde | `yashashreesshinde` |
| [`sree/`](sree/) | Sree Datta Bachampally | `sreedattabachampally` |
| [`samruddhi/`](samruddhi/) | Samruddhi Suresh Chitnis | `samruddhi0211` |

## Team submission history

Taken from the Kaggle submissions API (`submittedBy`):

| Date (UTC) | Member | Description | Public LB |
|------------|--------|-------------|-----------|
| 2026-11-13 | charveesaraiya | trial model (library search) | 0.126 |
| 2026-11-14 | charveesaraiya | library + analog + formula isomers | 0.088 |
| 2026-11-15 | yashashreesshinde | Notebook notebook83f22bfe92, Version 3 | error |
| 2026-11-15 | yashashreesshinde | Model Run, Version 4 | error |
| 2026-11-15 | yashashreesshinde | Version 1 | 0.199 |
| 2026-11-16 | yashashreesshinde | ModelRun, Version 1 | 0.170 |
| 2026-11-22 | charveesaraiya | public stack reproduction | 0.500 |
| 2026-11-22 | charveesaraiya | stack + APRIOR v2 + E180X | 0.501 |
| 2026-11-22 | charveesaraiya | + network anchors 5→10 | 0.501 |
| 2026-11-22 | charveesaraiya | E180X tier B off | 0.501 |
| 2026-11-26 | sreedattabachampally | Sree A: LambdaRank FS1 | 0.139 |
| 2026-11-27 | sreedattabachampally | Sree B: LambdaRank FS1+FS2 | 0.146 |
| 2026-11-27 | charveesaraiya | virtual-NP stack + lossless finishing | **0.509** |
| 2026-11-27 | charveesaraiya | virtual-NP stack + finishing + NPF prior | **0.509** |
| 2026-11-27 | sreedattabachampally | Sree C: Binary FS1+FS2 | 0.146 |

## Data

The competition data (`train.parquet`, `test.parquet`, ~3 GB) is not in this repo. It is mounted at
`/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/` on Kaggle.
