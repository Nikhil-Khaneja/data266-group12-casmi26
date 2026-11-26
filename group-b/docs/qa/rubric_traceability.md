# Rubric Traceability (DATA 266 Group Project, 35 marks)

Source: `DATA_266_Group_Project_Fall_2026.pdf`. Status as of 2026-11-22. Key: TODO / IN PROGRESS / DONE / BLOCKED / AT RISK.
Owner "open" = charter open item. Facts from `docs/submissions.md`, `docs/experiment_log.md`, `docs/RULES_CHECK.md`, `docs/CHARTER.md`.

Team size: the rubric assumes 8 per team and a peer review of 7 teammates. We are 4 on Kaggle (the instructor split the group of 8 into two Kaggle teams; Nikhil manages course counting). Confirm how peer review and the contribution table are scored for a 4-person team.

## G.1 Competition understanding and setup (5)
| Evidence to keep | Owner | Status |
|---|---|---|
| Summary: task, inputs (peaks, precursor, adduct, collision energy), output (up to 25 SMILES per molecule), metric (MRR@25 on tautomer-canonical InChIKey14), rules, notebook-only code competition, internet off, 9 h, `submission.csv`, external data allowed by Kaggle but paused by our charter | Nikhil (report) | IN PROGRESS (facts now in RULES_CHECK, not yet in a report) |
| Constraints stated: compute, time, external-data rule (the rubric names this explicitly) | PM | IN PROGRESS: external-data decision pending faculty |
| Pinned environment and setup guide | open | TODO |
| Valid baseline submission accepted and documented | PM | IN PROGRESS: PM-00b 0.108 (sanity, not a model), NK-01 0.126 |

## G.2 Data processing and baseline (5)
| Evidence | Owner | Status |
|---|---|---|
| EDA findings that drive design (`docs/data_check.md`, `docs/data_check_output.md`) | open | IN PROGRESS. Some findings (test-spectra overlap, 73.5% ceiling) were superseded on 2026-11-22: rewrite so the report does not describe them as real |
| Preprocessing reproducible (`shared/`) | PM/Dev | IN PROGRESS |
| Baseline implemented and submitted with official score and evidence | PM | AT RISK: the proposal named a library-search baseline; none exists. Define which submission is "the baseline" (see pointers) |
| Screenshot evidence in `docs/screenshots/` | PM | TODO (folder missing) |

## G.3 Improvement and experimentation (5)
| Evidence | Owner | Status |
|---|---|---|
| At least 2 strategies compared under one controlled evaluation (V-sim, same split rule) | each member | IN PROGRESS: only NK-01 logged; NK-02 code exists with no log row |
| Each major change quantified (local and/or Kaggle) | each member | IN PROGRESS (NK-01 data-scaling 15/50/100%) |
| At least 1 failed or ineffective approach analysed, per member | each member | TODO (0 in the log) |
| Experiment log complete, one row before every submission | all | AT RISK: sanity runs PM-00, PM-00b and the unnamed UI run have no log rows |
| Every member builds 2-3 architectures and submits them | each member | TODO: Nikhil 1 submitted; Shibin, Saket, Manjot 0 notebooks |

## G.4 Submission tracking (5)
| Evidence | Owner | Status |
|---|---|---|
| Regular submissions across the period | PM | AT RISK: all 4 submissions on 2026-11-22 (2 were scoring errors) |
| `docs/submissions.md` complete (experiment ID on every row) | PM | IN PROGRESS: row 2 has no ID |
| Score-over-time table or chart | Nikhil | TODO |
| Kaggle screenshots (history, best score) | PM | TODO |
| Best score at the course cutoff | PM | BLOCKED: cutoff date unknown |

## G.5 Final analysis and presentation (5)
| Evidence | Owner | Status |
|---|---|---|
| Report: data processing, model design, training, evaluation | Nikhil | TODO |
| Candid challenges: pool recall, class 2/3 molecules not in train, local 0.415 vs public 0.126 | all | TODO (strong material already exists) |
| Concrete, evidence-based future work (external data, wider pool) | Shibin | TODO |
| Error analysis by adduct, mass, structure class | Shibin | TODO |
| Slides; every member speaks | Shibin | TODO |

## G.6 Ranking and comparative performance (10: A=6, B=4)
| Evidence | Owner | Status |
|---|---|---|
| Part A: best public score and class standing at cutoff (class standing needs the other class teams' scores) | PM | IN PROGRESS: 0.126 vs public leader about 0.55; top 20 within 0.509-0.552 |
| Part B: improvement over our baseline, linked to specific changes | Nikhil | AT RISK: sanity 0.108 to NK-01 0.126 is modest; needs an agreed baseline and ablation rows |
| Final 2 selected on Kaggle | PM | TODO (before 2026-12-14) |

## Deliverables
| Deliverable | Where | Owner | Status |
|---|---|---|---|
| One-page proposal | `DATA266_Project_Proposal_group12.pdf` | done | DONE |
| Code to reproduce the final approach | `members/*/`, `shared/` | all | IN PROGRESS |
| Experiment log | `docs/experiment_log.md` | all | IN PROGRESS |
| Final report with contribution table | TBD | Nikhil | TODO |
| Submission history and best-result evidence | `docs/submissions.md`, `docs/screenshots/` | PM | IN PROGRESS |
| Final presentation | TBD | Shibin | TODO |
| Peer review form from every member | course portal | each member | TODO (0 of 4 recorded) |

## Contribution table (collect continuously)
| Member | Responsibilities | Experiment IDs | Architectures | Submissions | Presents |
|---|---|---|---|---|---|
| Nikhil | Ensembling, submissions, report | NK-01 (NK-02 in progress) | 1 | 2 (PM-00b is a sanity scorer, not a model) | |
| Shibin | Ranking losses, error analysis, presentation | SB-xx | 0 | 0 | |
| Saket | Fingerprint prediction | SM-xx | 0 | 0 | |
| Manjot | Peak sequence models | MK-xx | 0 | 0 | |
