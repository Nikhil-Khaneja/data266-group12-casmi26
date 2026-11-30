# Team Charter - Group B

## Kaggle rules that bind us (checked against the posted rules)
- Team max size 5. 5 submissions per day for the whole team. 2 final submissions selected.
- One Kaggle account per person. Never submit from another person's account.
- No private sharing of code or data outside the team (includes other Kaggle teams).
  Public sharing is only allowed on Kaggle (forum or notebooks).
- Data is CC BY-NC: keep out of git, do not redistribute.
- Open-source code used must have an OSI-approved license allowing commercial use.

## Course requirements (DATA 266)
- Every member builds 2-3 model architectures and submits them to the leaderboard.
- Experiment log with baseline, changes, failures, results.
- Regular submissions across the project (not clustered at the end).
- Final report with contribution table, final presentation (every member speaks),
  peer review form from every member.

## Working rules
1. Each member writes only in their own `members/<name>/` folder, on their own branch, and reaches `main` only through a reviewed pull request (`CONTRIBUTING.md`).
2. Every experiment gets an ID (e.g. NK-01, SB-01, SM-01, MK-01) and a row in
   `docs/experiment_log.md` before it is submitted.
3. Only PM submits to Kaggle, after approval. The message is the experiment ID.
4. Simple, readable code. Fixed random seeds. Pinned requirements.
5. Nothing secret or licensed-restricted goes into git.
6. **Free public external data is ALLOWED (decision 2026-11-23).** The professor confirmed in writing: free public databases such as PubChem and COCONUT may be used, as long as the competition rules allow public external data (Kaggle rule 2.6 and the Code Requirements page do). Conditions: free and public only; list every source, version and download date in the report and in `docs/RULES_CHECK.md`; check each source's license; competition data (CC BY-NC) is never uploaded anywhere, but public structure lists are our own files and may go into a private Kaggle dataset because the notebook has no internet. (Earlier text: competition dataset only.)
7. **Every change is checked first** against the course PDF and the Kaggle rules, and the
   result is recorded in `docs/RULES_CHECK.md`. PM does this check before a change is merged.
8. Solo pipelines: each member builds their own model end to end. The only shared code is
   `shared/split.py` and `shared/metric.py`, and the split is shared only so Nikhil's
   blending uses the same validation molecules. A member who does not want to be
   blended may use their own split.

9. **Weights & Biases is allowed for metric numbers only**, in a private team project.
   No competition data, spectra or predictions are uploaded to it (Kaggle rule 2.4b).
10. Training location is the member's choice (local first, then one Kaggle notebook run if needed).

11. **SUPERSEDED 2026-11-22.** The visible test.parquet is a documented placeholder taken from train (Data page); the hidden test replaces it when Kaggle re-runs our notebook. There is no leak. The exclusion list stays in the repo but is OFF by default in the notebooks. Original text: test-spectra overlap, we do not exploit it (decision by Nikhil, 2026-11-21, option B).
    All 1,213 test spectra also appear in `train.parquet` with labels. No member may look up a
    test answer from train. The exact-match spectra are removed from training data
    (`shared/` exclusion list, built locally, git-ignored). Reporting to the host and instructor
    is postponed until after the first models; Nikhil decides when.
12. **SUPERSEDED 2026-11-23** by rule 6: the pool may now add structures from PubChem and COCONUT. Earlier text: Candidate pool = train structures only, for now** (decision by Nikhil, 2026-11-22, option 2: no external data today; Nikhil will ask the faculty whether external public data such as COCONUT/PubChem may be used, then we decide). Original wording (2026-11-21): filtered train structures only.
    (The 73.5% ceiling from the placeholder test no longer applies. The hidden test has classes 2
    and 3 that are not in train, so a train-only pool has a low ceiling; we measure it with the
    proxy in `shared/proxy.py`, e.g. 75% of answers removed. No outside structures for now.)

## Status and open items
- Kaggle scores so far (public, see docs/submissions.md): PM-00b 0.108, NK-01 0.126, NK-04b 0.250 (2026-11-25), NK-05 0.265 (2026-11-27), NK-06 0.275 (2026-11-29), NK-07 0.262 (2026-11-29), NK-08 0.286 (best, 2026-11-30); members: MK baseline 0.137 (Manjot, 2026-11-26), SB-01 0.163 (Shibin, 2026-11-29), Saket casmi26-msp-v1 0.140 (2026-11-29). Leader about 0.55. The gap is mostly hidden classes 2 and 3.
- **Team plan 2026-11-26: `docs/TEAM_PLAN.md`** (four independent tracks, common setup, timeline). Open decisions for Nikhil there: track owners, who submits (rule 3 vs the course asking each member to submit), whether rule 13's gate applies to members' first models.
- DONE 2026-11-23: faculty answered yes to free public databases (PubChem, COCONUT) if the competition rules allow public external data. Rules 6 and 12 updated. Next: plan and build the larger candidate pool (docs/RULES_CHECK.md lists sources and licenses). Team merger and entry deadline 2026-12-07.
- Kaggle team merge: DONE (confirmed by Nikhil, 2026-11-20).
- Course counting: the course counts 8 per group; the instructor split it into two Kaggle teams.
- Dates: Nikhil manages the course cutoff. Competition final deadline is 2026-12-14 23:59.
- Owner for the experiment log and report coordination: not yet named.
- The 3 GB training file: downloaded centrally by PM into `data/raw/` (git-ignored) for the
  first data check. Each member downloads their own copy with the Kaggle CLI.
