# Kaggle Submission History

Team limit: 5 submissions per UTC day (resets 00:00 UTC). Every submission needs a submission-request issue first. PM records each one with a screenshot saved in `docs/screenshots/`.

| # | Date | Experiment ID | File | Public score | Final candidate? | Evidence |
|---|---|---|---|---|---|---|
| 1 | 2026-11-22 | PM-00 (sanity v1) | notebook casmi26-nk-sanity v1 | scoring error (incorrect format) | no | Submissions tab; CRLF line endings, ids from sample |
| 2 | 2026-11-22 | UI-01 (unnamed run from the Kaggle editor, not by PM) | notebook run from the editor | none (scoring error) | no | ref 58709598 |
| 3 | 2026-11-22 | PM-00b (sanity v2, mass-error order) | casmi26-nk-sanity v2 | 0.108 | no | ref 58713619 |
| 4 | 2026-11-22 | NK-01 | casmi26-nk01-infer v1 | 0.126 | candidate | ref 58713995 |
| 5 | 2026-11-25 | NK-04b x3 ensemble, train + COCONUT pool (w 0.3, b 0) | casmi26-nk03-infer v1 | 0.250 | candidate | ref 58878102; mode full; commit run took 14,924 s (COCONUT keys recomputed: 4 of 20,000 sampled differed); 0.199 gate waived once by Nikhil |
| 6 | 2026-11-26 05:03 UTC | Manjot (Kaggle submitted_by manjotkaur05): library-search baseline, notebook asmi26-g12-baseline-libsearch; blank description; Manjot to name it MK-00 and add an experiment-log row | submission.csv | 0.137 | no | ref 58927680; not submitted by PM |
| 7 | 2026-11-27 03:50 UTC | NK-05: NK-04b x3 + library analog (B 3.2), train + COCONUT pool | casmi26-nk05-infer v1 | 0.265 | candidate (below Nikhil's 0.300 bar, not counted as best) | ref 58980249; mode full, library ok, check_run OK, 0 problems, 917 s |
| 8 | 2026-11-29 00:24 UTC | NK-06: NK-05 + structure prior (enveda-180-only -0.2, COCONUT +0.2) | casmi26-nk06-infer v1 | 0.275 | candidate (best so far; below Nikhil's 0.300 bar) | ref 59076331; mode full, library ok, prior ok, check_run OK, 0 problems, 971 s; QA PASS |
| 9 | 2026-11-28 21:45 UTC (before row 8) | Saket (marrusakethprudhvi): notebook casmi26-baseline, blank description | submission.csv | scoring error: "notebook hit an unhandled error while rerunning" | no | ref 59070855; no submission-request issue |
| 10 | 2026-11-29 06:02 UTC | Shibin (shibinbiji): SB-01: rule-based in-silico fragmentation scoring (Shibin, Track 2), train + COCONUT pool, tol 0.005, w 2.0 | submission.csv | 0.163 | no | ref 59087558; submitted by Shibin without a submission-request issue; no SB-01 report or experiment-log row yet |
| 11 | 2026-11-29 06:35 UTC | Saket (marrusakethprudhvi): same casmi26-baseline version as row 9, resubmitted | submission.csv | scoring error: same unhandled rerun error | no | ref 59089048; no submission-request issue |
| 12 | 2026-11-29 20:01 UTC | Saket (marrusakethprudhvi): notebook casmi26-msp-v1, blank description | submission.csv | 0.140 | no | ref 59120445; no submission-request issue |
| 13 | 2026-11-29 20:21 UTC | NK-07: NK-06 + PubChem doc prior (D 0.2) + PubChem pool T=3 | casmi26-nk07-infer v1 | 0.262 | no (below NK-06 0.275) | ref 59121101; QA PASS; submitted by PM on Nikhil's go-ahead; mode full, check_run OK, 2,333 s, peak 7.2 GB, pool 1,201,523, Val B looks 0; 5th of 5 on UTC 11-29 (Kaggle: 0 remaining) |
| 14 | 2026-11-30 00:38 UTC | Manjot (manjotkaur05): notebook enveda-casmi26-starter-notebook, blank description | submission.csv | pending | no | ref 59130694; no submission-request issue |
| 15 | 2026-11-30 03:17 UTC | NK-08: NK-06 + PubChem doc prior D 0.1 (no pool addition) | casmi26-nk08-infer v1 | 0.286 | candidate (best public; +0.011 vs NK-06 is within noise) | ref 59136374; submitted by PM on Nikhil's go-ahead; mode full, doc_d 0.1, 0 added, pool 720,913, check_run OK, 1,385 s; QA PASS; Val B looks 0; 2nd of 5 on UTC 11-30 |
| 16 | 2026-11-30 03:55 UTC | Saket (marrusakethprudhvi): notebook casmi26-msp (new version), blank description | submission.csv | pending | no | ref 59137877; no submission-request issue; 3rd of 5 on UTC 11-30 |

**Baseline for the course (G.6 Part B): NK-01, public score 0.126.** The mass-error sanity (PM-00b, 0.108) is the floor. Library-search baseline from the proposal is postponed (needs a decision on external data and the placeholder-test overlap).
Screenshots of the two scoring errors are in the chat history; save new ones to `docs/screenshots/`.
