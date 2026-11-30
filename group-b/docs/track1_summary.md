# Track 1 (Nikhil): summary for the report and presentation

Frozen 2026-11-30 (team code freeze 2:00 AM Pacific). **Final Track 1 models: NK-08, public 0.286 (casmi26-nk08-infer v1, ref 59136374), and NK-06, 0.275 (ref 59076331) as a hedge.**
Metric: MRR@25 on the tautomer-canonical InChIKey14. Public LB noise is about ±0.03 (about 400 hidden molecules).

## Approach

Spectrum → predicted molecular fingerprint → rank candidate structures in a mass window. Then three rescoring steps, each tested offline before submitting.

| Step | What it adds | Public score |
|---|---|---|
| PM-00b | Mass-error ordering only (floor) | 0.108 |
| NK-01 | MLP: binned spectrum → Morgan-2048 fingerprint, cosine ranking (course baseline) | 0.126 |
| NK-04b ×3 | Peak-set transformer (width 384, 4 layers, 128 strongest peaks), 3-seed ensemble, mass-error term, candidate pool train + COCONUT (720,913 structures) | 0.250 |
| NK-05 | + library analog search: similarity to the train library molecules whose spectra best match the query (weight 3.2) | 0.265 |
| **NK-06** | + structure prior: −0.2 for train structures seen only in the synthetic enveda-180 library, +0.2 for COCONUT natural products | **0.275** |
| NK-07 | + PubChem documentation prior (0.2·log10(1+PubMed count)) + 480,610 documented PubChem structures | 0.262 |
| **NK-08** | NK-06 + weak PubChem documentation prior (0.1·log10(1+PubMed count)), no pool addition; chosen on Val A only | **0.286** |

## What did not work (and why it matters)

- **Two-stage LightGBM re-ranker** (STAGE2-03, STAGE2-04): it gained offline, but failed the pre-registered guard. Once restricted to features blind to a candidate's origin, it gave no reliable gain. Lesson: a re-ranker can learn which candidate source the answer comes from, instead of chemistry.
- **UNIQ** (one structure per test molecule): no consistent gain; dropped.
- **NK-07 PubChem prior**: +0.114 offline, −0.013 on the LB. The offline objective was dominated by 250 famous natural products (median about 700 PubMed papers), which a documentation prior always favours. The general validation set (median 4 papers) predicted almost no gain, and was right. See `docs/nk07_postmortem.md`.

## Method practices worth presenting

- Every rescoring step was **pre-registered**: grid, objective and success rule were written before the results were seen (experiment_log.md).
- A **held-out validation set (Val B) was frozen**, used twice in total.
- Independent **QA re-implementation** and leakage audit of each notebook; a check_run validator rejects degraded runs.
- **Rules**: free public data only (COCONUT CC BY 4.0, PubChem/NLM, both attributed in RULES_CHECK.md); no NIST; no competition data in shared datasets; one external dataset was rebuilt so it could not reveal train membership (Kaggle 2.4b).

## Numbers to quote

- Fingerprint model progress: NK-01 0.126 → NK-04b 0.250 (about 2×) from the architecture change and the COCONUT pool.
- Rescoring: 0.250 → 0.275 over two steps. Each step is within noise alone, but both match the offline direction.
- The top public notebooks score 0.49–0.51. The gap is mostly community spectral libraries, natural-product classifiers and larger virtual candidate pools, which we didn't build.

## Attribution

Contains data from COCONUT (CC BY 4.0) and from PubChem (National Center for Biotechnology Information, U.S. National Library of Medicine).
