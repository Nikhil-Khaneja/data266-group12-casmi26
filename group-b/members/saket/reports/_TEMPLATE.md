# <EXP-ID>: <idea>

Owner: <name> · Started: <YYYY-MM-DD> · Status: planned | running | done | failed (analysed)
Config: `configs/<EXP-ID>.json` · Code: `src/` · Kaggle notebook: `kaggle/<EXP-ID>/` (if submitted)

## 1. Pre-registration (write BEFORE any tuning, grid or run; do not edit afterwards)
- **Hypothesis:** what you expect and why.
- **Compared against:** baseline experiment ID and its numbers.
- **Success means:** e.g. "Val A MRR@25 at least +0.01 over <ID> with 3 seeds, and NP proxy 75% not lower".
- **Val B:** at most one look, only for the version you submit, never to pick between variants (TEAM_PLAN 4.6).

## 2. Method
Inputs, features, model, loss, training (epochs, batch, optimiser, seeds), candidate pool, scoring.
Anything external (data, weights, packages): name, version, licence, RULES_CHECK row.

## 3. Results (aggregates only; numbers from `tools/evaluate.py`)
| Set | MRR@25 | recall@25 | recall@all | n | Seeds |
|---|---|---|---|---|---|
| Val A |  |  |  |  |  |
| NP proxy 0% |  |  |  |  |  |
| NP proxy 75% |  |  |  |  |  |
| Val B (looks used: _) |  |  |  |  |  |
| Kaggle public |  |  |  |  |  |

Runtime: training ___ on ___ ; notebook inference ___ (CPU).

## 4. Verdict
Did it meet section 1? Yes / no / partly. Anything decided after seeing results is labelled **post hoc**.

## 5. What we learned (required for failed approaches)
Why it worked or failed, with evidence. What the next experiment changes.
