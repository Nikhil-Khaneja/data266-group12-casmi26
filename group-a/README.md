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

## Team submission history

Taken from the Kaggle submissions API (`submittedBy`):

| Date (UTC) | Member | Description | Public LB |
|------------|--------|-------------|-----------|
| 2026-11-13 | charveesaraiya | trial model (library search) | 0.126 |
| 2026-11-14 | charveesaraiya | library + analog + formula isomers | 0.088 |

## Data

The competition data (`train.parquet`, `test.parquet`, ~3 GB) is not in this repo. It is mounted at
`/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/` on Kaggle.
