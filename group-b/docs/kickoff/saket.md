# Kickoff: Saket (Track 4, Pretrained spectrum embeddings (DreaMS))

Welcome to the Group B team repo. This note is everything you need for the first week. Group-level questions
(plan, repo, submission slots) go to the team manager; approvals (data, packages, submissions) come from Nikhil.

## 1. Get set up (today)
1. Accept the GitHub invite for `sakethprudhvi` (email or github.com/notifications).
2. Clone and switch to **your branch**:
   ```
   git clone https://github.com/Nikhil-Khaneja/casmi26-groupb-team.git
   cd casmi26-groupb-team
   git switch saket
   ```
3. Read, in this order: `README.md`, `docs/STRUCTURE.md`, `CONTRIBUTING.md`, `docs/TEAM_PLAN.md` (sections 4-7), your `members/saket/README.md`.
4. Download **your own** copy of the competition data (never upload it anywhere, Kaggle rule 2.4):
   ```
   kaggle competitions download -c enveda-CASMI26-molecule-id-mass-spectra -p data/raw && unzip -o data/raw/*.zip -d data/raw
   uv run --with polars --with pyarrow python -I shared/make_exclusion.py data/raw/train.parquet data/raw/test.parquet data/derived/exclusion_rows.parquet
   ```
5. Send Nikhil your **Kaggle username** so he can share the private dataset `casmi26-external-pool` (train + COCONUT candidate pool, 720,913 structures).
6. Check the shared code runs: `python3 -I tests/test_mrr.py` and `uv run --with polars --with pyarrow --with numpy python -I tests/test_valab.py`.

## 2. Your track: Pretrained spectrum embeddings (DreaMS) (IDs SK-xx)
A public model pretrained on millions of spectra (DreaMS, listed as allowed by the host) gives strong features without long training. Nearest neighbours cover class 1; fingerprint and formula heads reach classes 2 and 3.

1. **Step 0, before downloading anything:** open an issue with the *External data or package request* template for the DreaMS code and weights: licence, version, size. The weights must reach Kaggle as a private dataset. **Wait for Nikhil's yes.**
2. **SK-01, embedding nearest neighbours.** Embed the query and train spectra; vote for structures by embedding similarity. Compare with NK-05 (Nikhil's library search).
3. **SK-02, fingerprint head.** Freeze DreaMS; small MLP from embedding to Morgan-2048; rank window candidates by cosine.
4. **SK-03 (optional), formula head.** Predict the formula or element counts to filter or re-score candidates. If it works it helps every track, so it can be shared.

Watch out for:
- Match your preprocessing to what DreaMS expects (peak limits, m/z range, intensity scaling).
- Measure CPU inference time on about 1,500 spectra early; the notebook has no GPU.

**Your own architecture:** build it end to end yourself. Do not copy Nikhil's pieces (peak transformer, library search, LightGBM re-ranker).
The course needs 2-3 architectures from you, each submitted to the leaderboard, and at least one failed approach analysed.

## 3. Your first experiment, step by step
```
python3 tools/new_experiment.py saket SK-01 "DreaMS embedding nearest-neighbour vote"
```
1. Fill in **section 1 (pre-registration)** of `members/saket/reports/SK-01.md` before running anything.
2. Code in `members/saket/src/` (`train.py`, `predict.py`); outputs go to `members/saket/outputs/SK-01/` (git-ignored).
3. Split with `shared/split.py`: train only on train molecules, keep the 250 `enveda-np-examples` molecules out of training, tune on **Val A**, open **Val B once**.
4. Candidates: 10 ppm window, all ten adducts (`shared/candidates.py`), the team pool.
5. Write predictions with `shared/predictions.write_predictions` (top 100), score with `tools/evaluate.py` (tautomer key) on Val A and the NP proxy at 0% and 75% (`shared/proxy.py`).
6. Paste the numbers into the report and add one row to `docs/experiment_log.md`. Update the table in your README.

## 4. Getting it into main
1. Commit to **your branch only**, under `members/saket/` (plus your log rows). Message: `SK-01: <what>, Val A <number>`.
2. `git push origin saket`, then open a pull request **saket → main** and fill in the template.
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
| **Sun 11-29** | Invite accepted, data + split + pool working, SK-01 pre-registered, first Val A number logged |
| Wed 12-02 | Model 1 notebook passes local checks; first submission |
| Sun 12-06 | Model 2 submitted. **12-07 23:59 UTC: entry and team-merger deadline** |
| Wed 12-09 | Model 3 or the analysed failed approach logged; inference script + weights handed over for the blend |
| Sun 12-13 | Team picks the 2 final submissions (Mon 12-14 23:59 UTC: competition ends) |
