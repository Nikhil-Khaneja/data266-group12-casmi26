# src/: your model code

Plain Python scripts. Use the same three entry points so anyone (and the final blend) can run your model:

| Script | Does | Reads | Writes (git-ignored, `outputs/<EXP-ID>/`) |
|---|---|---|---|
| `train.py --config configs/<ID>.json` | trains the model | `data/raw/`, the split from `shared/split.py` | weights, `meta.json` |
| `predict.py --config configs/<ID>.json --set val_a\|val_b\|np0\|np75\|test` | ranks candidates | weights, pool from `shared/candidates.py` | `<set>.parquet` via `shared/predictions.write_predictions` (top 100) |
| `tools/evaluate.py` (team tool) | scores a table | `<set>.parquet` + truth table | one line for the log and the report |

Rules: fixed seeds; versions pinned in `../requirements.txt`; import shared code with
`sys.path.insert(0, "<repo>/shared")`, don't copy it; never write ids, SMILES or predictions to stdout logs you commit.
Add more modules (`features.py`, `model.py`, ...) as you need.
