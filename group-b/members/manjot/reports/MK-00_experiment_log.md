# Experiment log: Group 12, Enveda CASMI 2026

Public LB uses ~31% of the hidden test (~124 molecules), so one molecule moving to rank 1 is worth ~0.008.
Differences below ~0.005 are treated as noise.

| Date | Owner | Submission | Change | Local MRR@25 | Public LB | Notes |
|---|---|---|---|---|---|---|
| ~2026-11-21 | Nikhil | nk sanity v2 | Mass-error ordering sanity check | – | 0.108 | First valid entry |
| ~2026-11-21 | Nikhil | nk01 infer | Spectrum-to-fingerprint MLP, train-only pool | – | 0.126 | |
| ~2026-11-24 | Nikhil | nk03 infer | NK-04b x3 ensemble, train + COCONUT pool | – | 0.250 | |
| 2026-11-25 | Manjot | Baseline LibSearch v2 | Mass-filtered library search, entropy similarity | 0.922 (hit@25 1.000) | 0.137 | Local val is class-1 only; gap shows most hidden molecules are not in the training structures |
| ~2026-11-26 | Nikhil | nk05 infer | NK-04b x3 + library analog, train + COCONUT | – | 0.265 | Team best so far |
| ~2026-11-28 | Shibin | sb01 inference v2 | Rule-based in-silico fragmentation | – | 0.163 | |
| ~2026-11-29 | Saketh | CASMI26_MSP v1 | – | – | 0.140 | |
| ~2026-11-29 | Nikhil | nk07 infer | NK-06 + PubChem | – | 0.262 | |
| 2026-11-29 | Manjot | Starter (0.509 fork) v3 | Exp A cell added, but placed ABOVE Configuration, so it had no effect | – | not scored | Run cancelled; acts as plain 0.509 reference when re-run |

## Lessons so far
- **Failed approach (G.3):** library search alone scores 0.922 locally but 0.137 on the LB. The hidden set is mostly
  class 2/3 (no public spectra / not in PubChem), so the candidate pool, not the ranking, is the bottleneck.
- Override cells must come after the Configuration cell, or the notebook resets the values.
- The commit run only ranks 12 visible molecules (~36 min); the hidden scoring re-run takes several hours.

## Next
- Re-run the 0.509 fork with Exp A placed correctly; then Exp B; combine winners.
