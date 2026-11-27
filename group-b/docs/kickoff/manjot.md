# Kickoff: Manjot (Track 3, Contrastive spectrum-molecule model)

Welcome to the Group B team repo. This note is everything you need for the first week. Group-level questions
(plan, repo, submission slots) go to the team manager; approvals (data, packages, submissions) come from Nikhil.

## 1. Get set up (today)
1. Accept the GitHub invite for `Manjot0005` (email or github.com/notifications).
2. Clone and switch to **your branch**:
   ```
   git clone https://github.com/Nikhil-Khaneja/casmi26-groupb-team.git
   cd casmi26-groupb-team
   git switch manjot
   ```
3. Read, in this order: `README.md`, `docs/STRUCTURE.md`, `CONTRIBUTING.md`, `docs/TEAM_PLAN.md` (sections 4-7), your `members/manjot/README.md`.
4. Download **your own** copy of the competition data (never upload it anywhere, Kaggle rule 2.4):
   ```
   kaggle competitions download -c enveda-CASMI26-molecule-id-mass-spectra -p data/raw && unzip -o data/raw/*.zip -d data/raw
   uv run --with polars --with pyarrow python -I shared/make_exclusion.py data/raw/train.parquet data/raw/test.parquet data/derived/exclusion_rows.parquet
   ```
5. Send Nikhil your **Kaggle username** so he can share the private dataset `casmi26-external-pool` (train + COCONUT candidate pool, 720,913 structures).
6. Check the shared code runs: `python3 -I tests/test_mrr.py` and `uv run --with polars --with pyarrow --with numpy python -I tests/test_valab.py`.

## 2. Your track: Contrastive spectrum-molecule model (IDs MK-xx)
Learn one space where a spectrum and its true structure sit close together. The molecule side encodes structure only, so it can score candidates that never had spectra: exactly hidden classes 2 and 3.

1. **MK-00, first thing:** the team has an unlogged submission from 2026-11-26 05:03 UTC (public score **0.137**, Kaggle ref 58927680, blank description). If it is yours, add an MK-00 row to `docs/experiment_log.md` (method, settings, score) and fill `docs/submissions.md` row 6. It can count as one of your architectures. If it is not yours, say so in your PR.
2. **MK-01, fingerprint encoder.** Your own peak-sequence encoder over (m/z, intensity) tokens with precursor and adduct tokens; molecule side = MLP on Morgan fingerprints; InfoNCE with in-batch negatives.
3. **MK-02, graph encoder.** Replace the molecule MLP with a GNN over the RDKit graph (4-5 message-passing layers).
4. **MK-03 (optional), hard negatives** drawn from the same 10 ppm window of the pool, the decoys the metric actually punishes.

Watch out for:
- COCONUT candidates have no spectra; that is fine, the molecule encoder needs only the structure.
- Inference embeds about 47,500 candidate structures on CPU inside the notebook. Measure it early.
- Report the NP proxy at 75% removal prominently: that is where this track should shine.

**Your own architecture:** build it end to end yourself. Do not copy Nikhil's pieces (peak transformer, library search, LightGBM re-ranker).
The course needs 2-3 architectures from you, each submitted to the leaderboard, and at least one failed approach analysed.

## 3. Your first experiment, step by step
```
python3 tools/new_experiment.py manjot MK-01 "peak encoder + fingerprint MLP, InfoNCE"
```
1. Fill in **section 1 (pre-registration)** of `members/manjot/reports/MK-01.md` before running anything.
2. Code in `members/manjot/src/` (`train.py`, `predict.py`); outputs go to `members/manjot/outputs/MK-01/` (git-ignored).
3. Split with `shared/split.py`: train only on train molecules, keep the 250 `enveda-np-examples` molecules out of training, tune on **Val A**, open **Val B once**.
4. Candidates: 10 ppm window, all ten adducts (`shared/candidates.py`), the team pool.
5. Write predictions with `shared/predictions.write_predictions` (top 100), score with `tools/evaluate.py` (tautomer key) on Val A and the NP proxy at 0% and 75% (`shared/proxy.py`).
6. Paste the numbers into the report and add one row to `docs/experiment_log.md`. Update the table in your README.

## 4. Getting it into main
1. Commit to **your branch only**, under `members/manjot/` (plus your log rows). Message: `MK-01: <what>, Val A <number>`.
2. `git push origin manjot`, then open a pull request **manjot → main** and fill in the template.
3. Nikhil reviews and merges with a merge commit. Afterwards: `git fetch && git merge origin/main` on your branch.
Experiments in progress stay local or in your own private repo; only finished work is pushed here (`CONTRIBUTING.md` section 3).

## 5. Kaggle submissions
- 5 per day **for the whole team**. Open a *Kaggle submission request* issue and wait for Nikhil's OK before submitting.
- Until Nikhil decides who presses the button (TEAM_PLAN section 9), do not submit on your own.
- Notebook: CPU, internet off, at most 9 h; ids from `test.parquet`; at most 25 distinct SMILES per row. Run `tools/kaggle/validate_strict.py --full` and `check_local.py` first.

## 6. Never
- Commit data, predictions, `submission.csv`, weights, wheels, `kaggle.json` or tokens. (CI blocks the common cases.)
- Use NIST, or any new data source or package before it is in `docs/RULES_CHECK.md` and Nikhil said yes (use the issue template).
- Share code or predictions with any other Kaggle team, Group A included.

## 7. Dates
| Date (2026) | You deliver |
|---|---|
| **Sun 11-29** | Invite accepted, data + split + pool working, MK-01 pre-registered, first Val A number logged |
| Wed 12-02 | Model 1 notebook passes local checks; first submission |
| Sun 12-06 | Model 2 submitted. **12-07 23:59 UTC: entry and team-merger deadline** |
| Wed 12-09 | Model 3 or the analysed failed approach logged; inference script + weights handed over for the blend |
| Sun 12-13 | Team picks the 2 final submissions (Mon 12-14 23:59 UTC: competition ends) |
