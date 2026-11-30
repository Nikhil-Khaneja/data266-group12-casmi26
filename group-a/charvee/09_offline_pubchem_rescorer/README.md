# 09 · Learned PubChem-channel re-scorer (offline experiment, negative result)

This is not a Kaggle submission. It is an offline test of an original change to the pipeline. The gain it first seemed
to show came from a leak in the benchmark, and once the leak is controlled it is within noise, so we did not submit it.

## Why this stage

The metric is MRR@25, and the public leaderboard is scored on only about 125–130 molecules. Moving one molecule's
answer into rank 1 is therefore worth about +0.004, and a single submission cannot tell a small real gain from noise.
We needed an offline proxy for the hidden test.

The proxy is the 250 `enveda-np-examples` molecules. They are the only training library measured on the same timsTOF
pipeline as the hidden test, and the public `casmi26-natural-product-panel-benchmark` dataset (dmitriigluzdov) caches
every candidate and score for them.

The weakest case in the pipeline is a test molecule whose structure is not in the candidate pool (training set ∪
COCONUT). Its answer can then only come from the **PubChem channel**: every PubChem structure within 10 ppm of the
measured neutral mass, scored as

```
S = z(fingerprint score) + 0.15 · (log SIDs + log PMIDs + 0.5·depositor bonus + 1.0·NP bonus + 0.5·log LOTUS refs
                                   + 0.5·log synonyms)
```

A gate (`S > 6 and pop ≥ 5`) then decides whether the channel's leader takes rank 1.

## What we did

- `pubchem_rerank.py` replays the PubChem channel for the 250 panel molecules in the benchmark's "answer only in
  PubChem" setting: candidates in the pool are removed, except the answer. It compares the pipeline's hand-set prior
  with a learned linear listwise-softmax scorer (numpy only), scored with **5-fold cross-validation grouped by
  molecule**. Run `FEATS=... python pubchem_rerank.py panel fold0_full`.
- `gate_sim.py` replays the channel more faithfully. It rebuilds the pass-2 shortlist and applies the exact score
  formula, the rank-1 gate and the slot merge, then grid-searches the pipeline's own weights under CV.
- Fingerprint scores come from the **fold-safe FPNet** (`fold0_full`), whose training left these molecules out. A model
  that has seen the panel makes the fingerprint term look much stronger than it will be on the hidden test.

## Results

| Fingerprint model | Features | Pipeline MRR@25 | Learned MRR@25 | Δ (95% CI) |
|---|---|---:|---:|---|
| seen the panel (leaky model) | all | 0.959 | 0.964 | +0.005 [−0.008, +0.020] |
| fold-safe | all | 0.913 | 0.954 | +0.041 [+0.021, +0.064] ⚠ leaky |
| fold-safe | pipeline's features | 0.913 | 0.949 | +0.037 [+0.016, +0.059] ⚠ leaky |
| fold-safe | **no natural-product features** | 0.913 | **0.931** | **+0.018 [−0.003, +0.041]** |

`gate_sim.py` exposed the problem. With a large natural-product bonus, it promoted the PubChem leader to rank 1 for all
246 molecules and was right every time (`result_gate_sim_leaky.txt`). Real data does not behave like that.

### The leak

The benchmark simulates "answer not in the pool" by deleting every pool structure except the answer. The pool contains
all of COCONUT, and 249 of the 250 answers are COCONUT natural products. So after the deletion, the answer is almost the
only natural-product candidate left:

| Signal | Answers with it | Other remaining candidates with it |
|---|---:|---:|
| Natural-product flag (COCONUT/LOTUS/NPAtlas) | 95.3% | 0.02% |
| LOTUS references | 83.4% | 0.01% |
| PubChemLite member | 95.2% | 0.5% |

On the hidden test, an answer that really is missing from the pool is, by construction, mostly *not* a COCONUT
natural product. So these features cannot carry over, and any weight learned on them is an artifact. The popularity
features (SIDs, PMIDs) are biased in the same direction, more mildly, because popular training compounds are also
removed. The pipeline's own NP bonus of 1.0 already benefits from this leak in the replay.

## Conclusion

- Without the leaky features, the learned scorer is +0.018 MRR@25 with a confidence interval that includes zero
  (13 molecules better, 10 worse). That is not strong enough to spend a submission on, and the remaining popularity
  features share part of the bias.
- **Lesson:** a validation set can leak through *how the scenario is simulated*, not only through the model. The
  benchmark's "not in pool" replay removes the very population (natural products) that defines the answers. Checking
  the class balance of each feature (answer vs non-answer) before trusting a learned weight caught it.
- A clean version of this test needs answers that are truly absent from COCONUT. Such molecules are not in this panel.
