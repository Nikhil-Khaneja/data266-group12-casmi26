# <Name>: Track <n> (<track name>)

Plan: `docs/TEAM_PLAN.md` section 5. Layout and workflow: `docs/STRUCTURE.md`, `CONTRIBUTING.md`.

## My experiments
| ID | Idea | Status | Val A | NP 75% | Kaggle | Report |
|---|---|---|---|---|---|---|
| XX-01 |  | planned |  |  |  | `reports/XX-01.md` |

## How to run
```
uv pip install -r members/<name>/requirements.txt
python -I members/<name>/src/train.py   --config members/<name>/configs/XX-01.json
python -I members/<name>/src/predict.py --config members/<name>/configs/XX-01.json --set val_a
python -I tools/evaluate.py --pred members/<name>/outputs/XX-01/val_a.parquet --truth ... --exp XX-01 --set "Val A"
```
