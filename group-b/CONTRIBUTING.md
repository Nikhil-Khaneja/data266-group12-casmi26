# How we work in this repo

## 1. Where your work goes
| Where | What goes there |
|---|---|
| Your own private repo (or local only) | Experiments, notebooks in progress, dead ends |
| **Your branch here** (`nikhil`, `shibin`, `saket`, `manjot`) | Your **final** commits: finished models, logs, notebooks (section 3) |
| `main` | Reviewed team state. Only reached through a pull request from a member branch |

`main` is what the report, the presentation and the final blend are built from. Nobody pushes to it directly.

## 2. Branch flow: your branch first, then main
```
private repo / local work  ->  push final commits to <your name>  ->  PR <your name> -> main  ->  review  ->  merge
```
1. **One-time setup:**
   ```
   git clone https://github.com/Nikhil-Khaneja/casmi26-groupb-team.git
   cd casmi26-groupb-team
   git switch <your name>          # shibin, saket, manjot or nikhil
   ```
2. **Before you start a piece of work, sync your branch with main:**
   `git switch <your name> && git pull && git merge origin/main` (after `git fetch`).
3. **Commit** only under `members/<your name>/`, plus your own rows in `docs/experiment_log.md`.
   Commit message starts with the experiment ID: `SB-01: rule-based fragmentation score, Val A 0.31`.
4. **Push to your branch:** `git push origin <your name>`. Never push to someone else's branch, never to `main`.
5. **Open a pull request** from `<your name>` into `main` when a piece is finished. Fill in the template; every box matters.
6. **Review:** Nikhil reviews. PM checks the change against `docs/RULES_CHECK.md` (charter rule 7).
7. **Merge with a merge commit** (not squash), so your branch and `main` stay in line. Keep the branch; it is long-lived.
8. After the merge, sync again (step 2) before your next piece.

Changes to `shared/`, `tools/`, `final/` or the team docs: open an issue first, then make the change on your branch and open a PR. Only Nikhil merges these, because they affect everyone's numbers.

## 3. What counts as finished
A model is ready for `main` when all of these are true:
- [ ] `configs/<ID>.json` and `reports/<ID>.md` exist (made by `tools/new_experiment.py`), with the pre-registration written before any tuning (TEAM_PLAN 4.6), and the Val B look count stated.
- [ ] A row in `docs/experiment_log.md`: what it is, settings, seeds.
- [ ] Val A tautomer MRR@25, and the NP proxy at 0% and 75% removal (`shared/proxy.py`), all with `shared/metric.py`.
- [ ] The code runs from a clean checkout with `members/<name>/requirements.txt` (pinned versions, fixed seeds).
- [ ] One of these:
  - its Kaggle notebook passed `tools/kaggle/validate_strict.py --full` and `check_local.py`, and it has a public score in `docs/submissions.md`; or
  - it is a **failed approach**, written up in the log with what was learned. That also counts for the course.
- [ ] Any new external data or package is in `docs/RULES_CHECK.md` with its licence, and Nikhil said yes.

Analysis work (for example Shibin's team error analysis) is finished when its numbers are aggregates only and the method is in the log.

## 4. Never commit
- Competition data (`data/`, `*.parquet`, spectra, SMILES lists from train or test). The data is CC BY-NC.
- Per-molecule predictions or `submission.csv` files.
- Weights (`*.pt`, `*.pth`, `*.ckpt`), wheels (`*.whl`), large arrays (`*.npy`, `*.npz`, `*.pkl`).
- Tokens, `kaggle.json`, `.kaggle*`, `.env`, keys. If you commit one by mistake, tell Nikhil **at once** and rotate it. Deleting the commit is not enough.

Weights and wheels reach Kaggle through **private Kaggle datasets** (TEAM_PLAN section 6). Tell Nikhil before you create one.

CI (`.github/workflows/ci.yml`) runs the tests and blocks data files, files over 2 MB, and common secret patterns. It cannot catch everything.

## 5. Kaggle submissions
1. Log the experiment row first.
2. Ask in the team chat and wait for Nikhil's OK (5 per day for the whole team).
3. Submit with the experiment ID as the message.
4. Open a PR that adds the row to `docs/submissions.md`, with the Kaggle ref number.

Who presses the button (PM only, or each member from their own account) is still an open decision: TEAM_PLAN section 9.

## 6. Sharing for the final blend
Pass around **inference scripts and weights** (via a private Kaggle dataset shared within the team), never per-molecule predictions. The blend is built in `final/` (TEAM_PLAN section 7).
