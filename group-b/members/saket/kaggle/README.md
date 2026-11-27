# kaggle/: one folder per submitted experiment

```
kaggle/<EXP-ID>/
  notebook_<exp-id>.py     one self-contained script (no repo imports; Kaggle has no internet)
  kernel-metadata.json     id <your-kaggle-user>/casmi26-<exp-id>, is_private true, enable_internet false,
                           dataset_sources = your private weights dataset (+ casmi26-external-pool if used)
```
Reference: `members/nikhil/kaggle/` (`_core.py` + `build.py` pattern). Full steps: `docs/kaggle_notebook_submission.md`.

Before asking for a slot (issue template "Kaggle submission request"):
1. `tools/kaggle/validate_strict.py submission.csv test.parquet --full` gives 0 problems.
2. `tools/kaggle/check_local.py` matches your local pipeline.
3. A fallback cannot silently produce a weaker file.
Weights and wheels go in a private Kaggle dataset, never in git.
