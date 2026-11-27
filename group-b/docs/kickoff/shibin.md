# Kickoff: Shibin (Track 2, In-silico fragmentation scoring)

Welcome to the Group B team repo. This note is everything you need for the first week. Group-level questions
(plan, repo, submission slots) go to the team manager; approvals (data, packages, submissions) come from Nikhil.

## 1. Get set up (today)
1. Accept the GitHub invite for `Shibin506` (email or github.com/notifications).
2. Clone and switch to **your branch**:
   ```
   git clone https://github.com/Nikhil-Khaneja/casmi26-groupb-team.git
   cd casmi26-groupb-team
   git switch shibin
   ```
3. Read, in this order: `README.md`, `docs/STRUCTURE.md`, `CONTRIBUTING.md`, `docs/TEAM_PLAN.md` (sections 4-7), your `members/shibin/README.md`.
4. Download **your own** copy of the competition data (never upload it anywhere, Kaggle rule 2.4):
   ```
   kaggle competitions download -c enveda-CASMI26-molecule-id-mass-spectra -p data/raw && unzip -o data/raw/*.zip -d data/raw
   uv run --with polars --with pyarrow python -I shared/make_exclusion.py data/raw/train.parquet data/raw/test.parquet data/derived/exclusion_rows.parquet
   ```
5. Send Nikhil your **Kaggle username** so he can share the private dataset `casmi26-external-pool` (train + COCONUT candidate pool, 720,913 structures).
6. Check the shared code runs: `python3 -I tests/test_mrr.py` and `uv run --with polars --with pyarrow --with numpy python -I tests/test_valab.py`.

## 2. Your track: In-silico fragmentation scoring (IDs SB-xx)
A correct structure should explain the observed peaks. This needs no reference spectra, so it reaches hidden classes 2 and 3, where the team loses most points. Nikhil's simple fragment feature already gave about +0.05, so the signal is real; build your own version.

1. **SB-01, rule-based.** Break each single non-ring bond (and pairs of ring bonds) of every candidate in the 10 ppm window; fragment mass ± 1-2 H with the adduct charge; match peaks within 0.01 Da or 10 ppm. Score = intensity-weighted share of explained peaks minus a penalty per unexplained peak; mass error breaks ties.
2. **SB-02, learned bond weights.** A break probability from simple bond features (type, ring, atoms, aromatic), fitted on training molecules.
3. **SB-03 (optional), learned ranker** over fragment features + mass error (pairwise or listwise; check the library licence).

Watch out for:
- **Team error analysis is also yours.** Which molecules fail, broken down by adduct, mass, number of candidates and class-like set. The report's failure section is built from it. Aggregates only.
- **Runtime:** median window 107, max 596 candidates, 400 molecules, CPU only. Cache fragments per structure from day one.
- Handle negative mode and `[M+Cl]-` adducts.

**Your own architecture:** build it end to end yourself. Do not copy Nikhil's pieces (peak transformer, library search, LightGBM re-ranker).
The course needs 2-3 architectures from you, each submitted to the leaderboard, and at least one failed approach analysed.

## 3. Your first experiment, step by step
```
python3 tools/new_experiment.py shibin SB-01 "rule-based fragmentation score"
```
1. Fill in **section 1 (pre-registration)** of `members/shibin/reports/SB-01.md` before running anything.
2. Code in `members/shibin/src/` (`train.py`, `predict.py`); outputs go to `members/shibin/outputs/SB-01/` (git-ignored).
3. Split with `shared/split.py`: train only on train molecules, keep the 250 `enveda-np-examples` molecules out of training, tune on **Val A**, open **Val B once**.
4. Candidates: 10 ppm window, all ten adducts (`shared/candidates.py`), the team pool.
5. Write predictions with `shared/predictions.write_predictions` (top 100), score with `tools/evaluate.py` (tautomer key) on Val A and the NP proxy at 0% and 75% (`shared/proxy.py`).
6. Paste the numbers into the report and add one row to `docs/experiment_log.md`. Update the table in your README.

## 4. Getting it into main
1. Commit to **your branch only**, under `members/shibin/` (plus your log rows). Message: `SB-01: <what>, Val A <number>`.
2. `git push origin shibin`, then open a pull request **shibin → main** and fill in the template.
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
| **Sun 11-29** | Invite accepted, data + split + pool working, SB-01 pre-registered, first Val A number logged |
| Wed 12-02 | Model 1 notebook passes local checks; first submission |
| Sun 12-06 | Model 2 submitted. **12-07 23:59 UTC: entry and team-merger deadline** |
| Wed 12-09 | Model 3 or the analysed failed approach logged; inference script + weights handed over for the blend |
| Sun 12-13 | Team picks the 2 final submissions (Mon 12-14 23:59 UTC: competition ends) |
