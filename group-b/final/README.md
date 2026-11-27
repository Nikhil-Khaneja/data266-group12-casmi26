# final/: team blend and the final Kaggle notebook

Owner: Nikhil. Built 2026-12-10 to 12-12 (TEAM_PLAN sections 7 and 8).

- Inputs: each member's **inference script and weights** (private Kaggle dataset shared in the team). Never per-molecule predictions.
- Per-track scores are normalised within each molecule's window (rank or z-score), then combined as a weighted sum.
- Weights are fitted on Val A and checked **once** on Val B. Report the NP proxy at 0% and 75% as well.
- Measure the total notebook runtime early (limit 9 h, CPU, no internet).
- The team picks the 2 final submissions on Sun 12-13, from validation and the public score together (public noise about ±0.03).

Planned layout: `blend.py` (fit weights), `notebook/` (`_final_main.py`, `kernel-metadata.json`), `BLEND.md` (weights, numbers, decisions).
