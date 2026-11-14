# Charvee Saraiya — CASMI 2026 submissions

Kaggle competition: [Enveda CASMI 2026 – Molecule ID From Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)
Team: `GROUP_PROGRAMMING_12_a` · Kaggle user: `charveesaraiya`

**Task.** Each test molecule comes with one or more MS/MS spectra (precursor m/z, adduct, fragment peaks). For each molecule we
submit up to 25 candidate structures (SMILES), ranked. The metric rewards putting the true structure (matched on the
InChIKey first block) as high in the list as possible.

This folder contains only the submissions made from this account. Each sub-folder is one Kaggle submission and holds the exact notebook that was submitted.

## Submission log

| # | Folder | Kaggle submit time (UTC) | Public LB | What changed |
|---|--------|--------------------------|-----------|--------------|
| 01 | `01_library_search_baseline` | 2026-11-13 07:21 | 0.126 | Own spectral-library search baseline |
| 02 | `02_library_analog_formula` | 2026-11-14 22:48 | 0.088 | Own v2: neutral-mass windows, analogs, formula isomers |

## Architecture

### Spectral library search

```
test.parquet ──► precursor / neutral-mass filter ──► candidate library spectra (train.parquet)
                                                         │
                       peak cleaning (floor, top-K, sqrt/entropy weighting, L2-norm)
                                                         │
             similarity = w·modified cosine + (1−w)·spectral entropy similarity
                                                         │
             per-spectrum ranking ──► reciprocal-rank fusion over all spectra of a molecule
                                                         │
                         dedup (InChIKey-14) ──► top-25 SMILES ──► submission.csv
```

- **Candidate retrieval.** Training spectra are streamed row-group by row-group. Only those whose precursor
  (01) or adduct-corrected neutral mass (02) falls inside a ppm window of a test molecule are kept.
- **Scoring.** We use a fused similarity: modified cosine (allows a precursor-mass shift) plus spectral entropy similarity.
  The candidates from all of a molecule's spectra are combined with reciprocal-rank fusion (RRF).
- **02 additions.** Tighter timsTOF ppm windows, entropy-weighted peaks, Morgan-fingerprint analog propagation
  (structures similar to strong hits get a share of their score), formula-isomer candidates, and InChIKey-14
  de-duplication.
- **Lesson.** Pure library search tops out low (0.088–0.126). Most test structures are not in the training library, so
  this design needs a model that can rank structures it has never seen a spectrum for.
