# Repo structure: where everything goes

Everyone uses the same layout, so the report, the blend and reviews can find things without asking.

## The whole repo
```
casmi26-groupb-team/
├── README.md                 start here
├── CONTRIBUTING.md           branch flow, what counts as finished, what never goes in git
├── shared/                   code everyone imports (Nikhil merges changes)
│   ├── split.py              train / Val A / Val B / fold5
│   ├── metric.py             MRR@25, recall@k
│   ├── tautomer.py           Kaggle's match key (tautomer-canonical InChIKey14)
│   ├── candidates.py         ten adducts, 10 ppm mass window
│   ├── proxy.py              NP proxy (0% / 75% removal)
│   └── predictions.py        the one prediction-table format + Kaggle CSV writer
├── tools/
│   ├── evaluate.py           scores a prediction table the team way (paste its line into the log)
│   ├── new_experiment.py     creates configs/<ID>.json + reports/<ID>.md for you
│   └── kaggle/               validate_strict.py, check_local.py, check_run.py
├── tests/                    unit tests (data tests skip without data/)
├── members/
│   ├── _template/            the layout below, copy from here if you need a fresh file
│   ├── nikhil/  shibin/  saket/  manjot/
├── final/                    team blend + final notebook (Nikhil, 12-10 to 12-12)
├── docs/
│   ├── TEAM_PLAN.md          tracks, setup, timeline
│   ├── CHARTER.md            team rules
│   ├── RULES_CHECK.md        every data source / package with licence and approval
│   ├── experiment_log.md     ONE row per experiment, everyone
│   ├── submissions.md        ONE row per Kaggle submission
│   ├── PM_HANDOVER.md        open team decisions and actions
│   ├── kaggle_notebook_submission.md, design/, qa/, figures/
└── data/                     git-ignored: raw/, derived/, external/
```

## Your folder (identical for all four members)
```
members/<name>/
├── README.md            track, experiment table (kept up to date), how to run
├── requirements.txt     every package pinned: name==version
├── src/                 train.py, predict.py, your modules       (see src/README.md)
├── configs/<ID>.json    one per experiment: seeds, data, pool, model, training
├── reports/<ID>.md      one per experiment: pre-registration, method, numbers, verdict, lessons
├── notebooks/           exploration only, outputs cleared before commit
├── kaggle/<ID>/         notebook_<id>.py + kernel-metadata.json, for submitted experiments
└── outputs/             GIT-IGNORED: predictions, caches, weights, logs
```

## Naming
| Thing | Pattern | Example |
|---|---|---|
| Experiment ID | `NK-` / `SB-` / `SK-` / `MK-` + two digits, optional suffix | `SB-01`, `MK-02b` |
| Config, report, Kaggle folder | the experiment ID | `configs/SB-01.json`, `reports/SB-01.md`, `kaggle/SB-01/` |
| Kaggle notebook slug | `casmi26-<id>` | `casmi26-sb01` |
| Prediction tables | `outputs/<ID>/<set>.parquet`, set in `val_a, val_b, np0, np75, test` | `outputs/SB-01/val_a.parquet` |
| Commit message | `<ID>: <what>, <key number>` | `SB-01: explained-peak score, Val A 0.312` |
| Branch | your first name | `shibin` |

## The life of one experiment
1. `python3 tools/new_experiment.py <name> <ID> "<idea>"` creates the config and the report.
2. Fill in **section 1 of the report (pre-registration)** before running anything.
3. Code in `src/`, outputs to `outputs/<ID>/`.
4. Score each set with `tools/evaluate.py`; paste the lines into the report and add one row to `docs/experiment_log.md`.
5. If you submit: `kaggle/<ID>/`, the local checks, the submission-request issue, then a row in `docs/submissions.md`.
6. Fill in the verdict and lessons. Update the table in your README.
7. Commit to your branch, push, open a PR into `main` (`CONTRIBUTING.md`).
