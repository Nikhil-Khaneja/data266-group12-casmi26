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

## Architecture

### Spectral library search

```
test.parquet ──► precursor-mass filter    ──► candidate library spectra (train.parquet)
                                                         │
                       peak cleaning (floor, top-K, sqrt weighting, L2-norm)
                                                         │
             similarity = w·modified cosine + (1−w)·spectral entropy similarity
                                                         │
             per-spectrum ranking ──► reciprocal-rank fusion over all spectra of a molecule
                                                         │
                         top-25 unique SMILES ──► submission.csv
```

- **Candidate retrieval.** Training spectra are streamed row-group by row-group. Only those whose precursor
  falls inside a ppm window of a test molecule are kept.
- **Scoring.** We use a fused similarity: modified cosine (allows a precursor-mass shift) plus spectral entropy similarity.
  The candidates from all of a molecule's spectra are combined with reciprocal-rank fusion (RRF).
