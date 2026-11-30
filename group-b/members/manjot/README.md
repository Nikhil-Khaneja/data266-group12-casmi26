# Manjot: Track 3 (contrastive spectrum-molecule model)

**New here? Start with your kickoff note: [`docs/kickoff/manjot.md`](../../docs/kickoff/manjot.md).**

## Work so far (moved here from the top-level `manjot/` folder on 2026-11-30)
- **Overview and how to run:** [`reports/MK-00_overview.md`](reports/MK-00_overview.md)
- **Experiment log:** [`reports/MK-00_experiment_log.md`](reports/MK-00_experiment_log.md)
- **Own baseline (MK-00, Kaggle 0.137):** mass-filtered library search with spectral-entropy similarity, [`src/casmi_baseline.py`](src/casmi_baseline.py), notebook [`notebooks/casmi26_g12_baseline_libsearch.ipynb`](notebooks/casmi26_g12_baseline_libsearch.ipynb)
- **Public-notebook experiments (Kaggle 0.509):** override cells for the public notebook `pablodiegoo/enveda-casmi26-starter-notebook` (not our model; credit it whenever the score is shown): [`experiments/`](experiments/)

**Proposal focus (a hint only, you choose):** peak sequence models.
**Track (proposed 2026-11-26, Nikhil confirms): Track 3: contrastive spectrum-molecule model.** Full plan, common setup, timeline and how to submit: **`docs/TEAM_PLAN.md`** (read it first, sections 4-6 and your track in section 5).
**Your own models:** you build your own models end to end, solo. Do not copy Nikhil's pieces (peak transformer, library search, LightGBM re-ranker). The course needs 2-3 architectures from each member, each submitted to the leaderboard, with at least one failed approach analysed. Experiment IDs: MK-01, MK-02, ...
- [ ] MK-00: your library search (if the 0.137 submission of 2026-11-26 is yours, log it: method, settings, score)
- [ ] MK-01: peak-sequence spectrum encoder + fingerprint-MLP molecule encoder, InfoNCE loss
- [ ] MK-02: molecule encoder replaced by a GNN over the RDKit graph
- [ ] MK-03 (optional): hard negatives from the same 10 ppm pool window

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
[ ] Prediction tables via shared/predictions.py (top 100), kept in members/manjot/outputs/ (git-ignored)
[ ] Row in docs/experiment_log.md before any submission (failures included)
[ ] Kaggle notebook (docs/kaggle_notebook_submission.md): CPU, no internet, <= 9 h, ids from test.parquet, <= 25 distinct SMILES per row
[ ] Tell PM before submitting (5 per day for the whole team); experiment ID as the message
[ ] Seeds fixed, requirements pinned; no data, outputs, weights or credentials in git
```

## Folder layout (same for everyone, see `docs/STRUCTURE.md`)
```
members/manjot/
  README.md          this file: track, experiment table, how to run
  requirements.txt   pinned versions
  src/               train.py, predict.py and your modules
  configs/MK-01.json  one config per experiment
  reports/MK-01.md    one report per experiment (pre-registration, numbers, verdict)
  notebooks/         exploration only, outputs cleared
  kaggle/MK-01/       notebook script + kernel-metadata.json, for submitted experiments
  outputs/           git-ignored: predictions, caches, weights
```
Start an experiment: `python3 tools/new_experiment.py manjot MK-01 "<idea>"`.

## My experiments
| ID | Idea | Status | Val A | NP 75% | Kaggle | Report |
|---|---|---|---|---|---|---|
| MK-01 |  | planned |  |  |  | `reports/MK-01.md` |
