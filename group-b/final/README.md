# final/: team blend and the final Kaggle notebook

Owner: Nikhil. Built 2026-12-10 to 12-12 (TEAM_PLAN sections 7 and 8).

> **Status 2026-11-29: blend on hold.** Nikhil froze model work (team code freeze 2:00 AM Pacific 11-30) and set the report and presentation for 1 December. Track 1's final models are **NK-08, public 0.286** (`members/nikhil/kaggle/nk08/`, ref 59136374) and **NK-06, 0.275** as the hedge (`members/nikhil/kaggle/nk06/`, ref 59076331), recommended as the 2 Kaggle final selections. No further Kaggle submissions unless Nikhil reopens it. The plan below applies only if he does.

- Inputs: each member's **inference script and weights** (private Kaggle dataset shared in the team). Never per-molecule predictions.
- Per-track scores are normalised within each molecule's window (rank or z-score), then combined as a weighted sum.
- Weights are fitted on Val A and checked **once** on Val B. Report the NP proxy at 0% and 75% as well.
- Measure the total notebook runtime early (limit 9 h, CPU, no internet).
- The team picks the 2 final submissions on Sun 12-13, from validation and the public score together (public noise about ±0.03).

Planned layout: `blend.py` (fit weights), `notebook/` (`_final_main.py`, `kernel-metadata.json`), `BLEND.md` (weights, numbers, decisions).
