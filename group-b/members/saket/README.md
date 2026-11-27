# Saket: Track 4 (pretrained spectrum embeddings (DreaMS))

**New here? Start with your kickoff note: [`docs/kickoff/saket.md`](../../docs/kickoff/saket.md).**

**Proposal focus (a hint only, you choose):** fingerprint prediction.
**Track (proposed 2026-11-26, Nikhil confirms): Track 4: pretrained spectrum embeddings (DreaMS).** Full plan, common setup, timeline and how to submit: **`docs/TEAM_PLAN.md`** (read it first, sections 4-6 and your track in section 5).
**Your own models:** you build your own models end to end, solo. Do not copy Nikhil's pieces (peak transformer, library search, LightGBM re-ranker). The course needs 2-3 architectures from each member, each submitted to the leaderboard, with at least one failed approach analysed. Experiment IDs: SK-01, SK-02, ...
- [ ] Step 0: DreaMS licence + size recorded in docs/RULES_CHECK.md, download approved by Nikhil
- [ ] SK-01: embedding nearest-neighbour vote (class 1; compare with NK-05)
- [ ] SK-02: frozen embedding -> Morgan-2048 fingerprint head, rank by cosine
- [ ] SK-03 (optional): formula / element-count head to filter or re-score candidates

## Solo pipeline checklist (updated 2026-11-26)
Sources: `docs/TEAM_PLAN.md`, `docs/design/system_design.md` (v5), `docs/CHARTER.md`, `docs/kaggle_notebook_submission.md`.
Free public external data is allowed (charter rule 6); NIST is banned; record every source and licence in `docs/RULES_CHECK.md` and get Nikhil's yes before downloading.
```
[ ] Read docs/TEAM_PLAN.md and docs/RULES_CHECK.md (CORRECTION section): code competition, hidden test replaces the placeholder test.parquet
[ ] Own copy of the competition data in data/raw/ (Kaggle CLI); never uploaded anywhere
[ ] Candidate pool = train + COCONUT (ask Nikhil to share the private Kaggle dataset casmi26-external-pool); ten adducts from shared/candidates.py
[ ] Split from shared/split.py: train only on train molecules, 250 enveda-np-examples molecules held out; tune on Val A, open Val B once
[ ] Scores only with shared/metric.py and the tautomer key (shared/tautomer.py, RDKit 2026.03.3)
[ ] Report Val A + NP proxy 0% / 75% (shared/proxy.py) for every model; Val B once for the submitted one
[ ] Prediction tables via shared/predictions.py (top 100), kept in members/saket/outputs/ (git-ignored)
[ ] Row in docs/experiment_log.md before any submission (failures included)
[ ] Kaggle notebook (docs/kaggle_notebook_submission.md): CPU, no internet, <= 9 h, ids from test.parquet, <= 25 distinct SMILES per row
[ ] Tell PM before submitting (5 per day for the whole team); experiment ID as the message
[ ] Seeds fixed, requirements pinned; no data, outputs, weights or credentials in git
```

## Folder layout (same for everyone, see `docs/STRUCTURE.md`)
```
members/saket/
  README.md          this file: track, experiment table, how to run
  requirements.txt   pinned versions
  src/               train.py, predict.py and your modules
  configs/SK-01.json  one config per experiment
  reports/SK-01.md    one report per experiment (pre-registration, numbers, verdict)
  notebooks/         exploration only, outputs cleared
  kaggle/SK-01/       notebook script + kernel-metadata.json, for submitted experiments
  outputs/           git-ignored: predictions, caches, weights
```
Start an experiment: `python3 tools/new_experiment.py saket SK-01 "<idea>"`.

## My experiments
| ID | Idea | Status | Val A | NP 75% | Kaggle | Report |
|---|---|---|---|---|---|---|
| SK-01 |  | planned |  |  |  | `reports/SK-01.md` |
