# 09 · Learned PubChem-channel re-scorer (offline experiment)

This is not a Kaggle submission yet. It is an offline test of an original change to the pipeline, run before spending
any submissions on it.

## Why this stage

The metric is MRR@25, and the public leaderboard is scored on only about 125–130 molecules. Moving one molecule's
answer into rank 1 is therefore worth about +0.004, and a single submission cannot tell a small real gain from noise.
We needed an offline proxy for the hidden test.

The proxy is the 250 `enveda-np-examples` molecules. They are the only training library measured on the same timsTOF
pipeline as the hidden test, and the public `casmi26-natural-product-panel-benchmark` dataset (dmitriigluzdov) caches
every candidate and score for them.

The weakest case in the pipeline is a test molecule whose structure is not in the candidate pool. Its answer can then
only come from the **PubChem channel**: every PubChem structure within 10 ppm of the measured neutral mass, scored as

```
S = z(fingerprint score) + λ · (log SIDs + log PMIDs + 0.5·depositor bonus + 1.0·NP bonus + 0.5·log LOTUS refs)
```

with hand-set weights (λ = 0.15, scaled by window size). A gate (`S > 6 and pop ≥ 5`) then decides whether the
channel's leader takes rank 1.

## The experiment

`pubchem_rerank.py` replays the PubChem channel for the 250 panel molecules in the "answer only in PubChem" setting.
Candidates already in the pool are removed, except the answer itself. It then compares:

- `z`: fingerprint score only
- `readme`: the benchmark's reference rule, `z + 0.25·(log SIDs + log PMIDs)`
- `pipeline`: the pipeline's current hand-set prior
- `learned`: a linear listwise-softmax model (numpy only) that maximises the probability of the answer within each
  molecule's candidate list. It is scored with **5-fold cross-validation grouped by molecule**, so every molecule is
  scored by weights fitted without it.

Fingerprint scores come from the **fold-safe FPNet** (`fold0_full`), whose training left these molecules out. A model
that has seen the panel (the `ab_full` / default column) makes the fingerprint term look far stronger than it will be
on the hidden test.

## Results

MRR@25 and top-1 of the PubChem list over all 250 molecules (`result_*.txt`):

| Fingerprint model | Rule | MRR@25 | Top-1 |
|---|---|---:|---:|
| fold-safe (realistic) | fingerprint only | 0.292 | 0.172 |
| fold-safe | benchmark reference rule | 0.915 | 0.896 |
| fold-safe | **pipeline (current)** | 0.913 | 0.888 |
| fold-safe | **learned, pipeline features** | **0.949** | **0.944** |
| fold-safe | learned, all features | 0.954 | 0.948 |
| seen-the-panel (leaky) | pipeline (current) | 0.959 | 0.952 |
| seen-the-panel (leaky) | learned, all features | 0.964 | 0.960 |

- **Learned (pipeline features) minus pipeline: +0.037 MRR@25.** Paired-bootstrap 95% CI [+0.016, +0.059]; 17
  molecules improve, 5 get worse.
- With all features: +0.041, CI [+0.021, +0.064], 20 better / 2 worse.
- With the leaky fingerprint model the gain shrinks to +0.005, which is not significant. A leaky benchmark would have
  hidden this effect.

**What the model learned.** Once the fingerprint model is honest, a candidate's documentation matters much more than the
pipeline assumes. Per unit of fingerprint z-score, natural-product membership (COCONUT/LOTUS/NPAtlas) is worth about 4.7
and log LOTUS references about 2.9. The pipeline currently gives both about 0.15 and 0.075.

## Caveats

- The panel is a sample of well-documented natural products (249/250 are in COCONUT), so it may overstate the weight
  on natural-product signals. The hidden test also comes from biological extracts, which supports the direction but
  not necessarily the size.
- This measures the PubChem list on its own. The leaderboard effect depends on how many hidden-test answers are
  missing from the pool, and on the promotion gate.

## Reproduce

```bash
kaggle datasets download dmitriigluzdov/casmi26-natural-product-panel-benchmark -f pubchem_candidates.parquet -p panel
kaggle datasets download dmitriigluzdov/casmi26-natural-product-panel-benchmark -f pubchem_signals.parquet -p panel
kaggle datasets download dmitriigluzdov/casmi26-natural-product-panel-benchmark -f panel_fpnet_scores.parquet -p panel
FEATS=z,ls,lp,np_any,lotus,src1 python pubchem_rerank.py panel fold0_full
```
