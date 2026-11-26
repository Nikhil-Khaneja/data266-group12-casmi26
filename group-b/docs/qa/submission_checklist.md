# Pre-Submission Checklist (notebook-only flow)

Updated 2026-11-22 from `docs/RULES_CHECK.md` (CORRECTION), `docs/CHARTER.md`, `docs/kaggle_notebook_submission.md`.
This is a **code competition**: a CSV upload returns 400. A submission is a Kaggle notebook version that Kaggle RE-RUNS on a
hidden test (about 1,500 spectra, about 400 molecules, 10 adducts, timsTOF). The visible `test.parquet` is only a placeholder.
Limits: 5 submissions/day for the whole team, 2 final selections, internet off, notebook up to 9 h (CPU or GPU).
Only the PM pushes and submits. QA and members never submit and never touch `~/.kaggle/access_token`.

## A. Owner: before handing the notebook to the PM
- [ ] Experiment ID (NK-/SB-/SM-/MK-nn) has a row in `docs/experiment_log.md` BEFORE submission (charter rule 2).
- [ ] Local metric recorded on the shared V-sim setting (`shared/validate.py`), plus recall@25, with the git commit hash and seed.
- [ ] Notebook is ONE self-contained `.py` (no imports from this repo), reads inputs by searching `/kaggle/input`, writes only `/kaggle/working/submission.csv`.
- [ ] Only packages in the Kaggle image (numpy, pyarrow, torch). No polars. RDKit only via the offline wheel dataset; the notebook prints Python and RDKit versions.
- [ ] No competition data or derived data (pools, fingerprints, exclusion lists, features) in any uploaded dataset. Only weights + small config; datasets private. No `*.whl` / `*.pt` in git.
- [ ] `kernel-metadata.json`: slug equals the lowercased dashed title, `enable_internet` false, `is_private` true, competition source set.
- [ ] Row ids come from the unique `molecule_id` of the `test.parquet` the notebook sees (never from `sample_submission.csv`), each once.
- [ ] No hard-coded 1,213 / 400 counts or assertions on them (hidden test differs). A molecule with no usable candidate still gets a non-empty row.
- [ ] All 10 adducts handled: [M+H]+, [M+NH4]+, [M-H2O+H]+, [M-2H2O+H]+, [M+Na]+, [M+K]+, [M-H]-, [M-H2O-H]-, [M+CH2O2-H]-, [M+Cl]-.
- [ ] Exact-match exclusion is OFF unless deliberately set (`CASMI_EXCLUDE`); its premise was wrong (charter rule 11 superseded).
- [ ] Each stage logs elapsed time and peak memory; total well under 9 h.
- [ ] Output written with `\n` line endings (`lineterminator="\n"`), header exactly `molecule_id,smiles`.

## B. Local checks (no Kaggle call needed)
- [ ] Run the notebook locally against `data/raw` (`CASMI_INPUT`, `CASMI_WORKING`), as in `kaggle_notebook_submission.md` step 5.
- [ ] `python3 tests/validate_submission.py <submission.csv> [--ids ids.txt]` passes: file named `submission.csv`, header, each id once, no nulls, at most 25 SMILES per row. Warnings to read: CR characters, duplicates in a row, rows with fewer than 25 (allowed).
- [ ] `tools/kaggle/validate_strict.py` passes (needs RDKit): every SMILES parses. Use `--full` only if you want exactly 25 per row.
- [ ] Synthetic robustness run: a small fake test (different size, one molecule with only an unsupported adduct, one empty spectrum, one missing collision energy, one unseen molecule) still finishes and validates.
- [ ] `tests/test_mrr.py` still passes (metric reference unchanged).

## C. PM: push and run on Kaggle (before spending a submission)
- [ ] Push the kernel, wait for status complete, then pull the OUTPUT and run `tests/validate_submission.py` on the file Kaggle produced, not only the local one.
- [ ] Check the log: input path found, Python and RDKit versions, runtime, peak memory, number of rows, no exception.
- [ ] Confirm row count equals the number of unique molecules the notebook saw (not a fixed 400).
- [ ] Confirm the Kaggle-produced file is not identical to the previous submission (diff top-1 agreement; do not waste a slot).
- [ ] Daily counter: n of 5 used today (team-wide). Unknown whether a scoring-error submission counts: assume it does.
- [ ] Submit with the experiment ID as the message: `kaggle competitions submit <comp> -f submission.csv -k <user>/<notebook> -v <version> -m "<ID>"`. (Account that owns the notebook is an open question, see `pointers.md`.)

## D. After the submission
- [ ] Row in `docs/submissions.md`: number, date, experiment ID (never blank), notebook and version, public score or the exact error text, final-candidate flag.
- [ ] Screenshot of the Submissions tab (score + timestamp) in `docs/screenshots/` (folder does not exist yet).
- [ ] Kaggle score copied into the experiment log row with the local-vs-public gap.
- [ ] If the score is an error: record the cause as UNKNOWN until verified; do not write a cause that has not been confirmed.
- [ ] Baseline row is flagged once and never overwritten (G.6 Part B).
- [ ] Final-two selection recorded before 2026-12-14 23:59 UTC and the course cutoff.

## E. Deadlines
Entry and team-merger deadline 2026-12-07; final submission 2026-12-14 (both 23:59 UTC); course cutoff unknown (Nikhil).

## F. Hard rules
Only PM submits. Never read or print `~/.kaggle/access_token`. No competition data or credentials in git. No sharing with any other Kaggle team. QA does not commit. W&B for metric numbers only (rule 2.4b).
