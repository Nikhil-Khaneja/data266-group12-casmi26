# NK-07 post-mortem: why the offline gain did not transfer

**Result.** Offline the objective was +0.114 [0.095, 0.134] over NK-06. On the public LB NK-07 scored 0.262, against 0.275 for NK-06 (refs 59121101 and 59076331). Val B looks: 0.

## What the offline gain was made of

| Set | Part A gain (D 0.2) | Truths documented in PubMed | Median nPMID of truth |
|---|---|---|---|
| NP S2 reach | +0.248 | 99.6% | about 706 |
| NP S1 | +0.048 | 99.6% | about 743 |
| Val A S2 | +0.046 | about 60% | 4 |
| Val A S1 | +0.006 (CI includes 0) | about 58% | 4 |

The objective put 75% of its weight on the two NP sets, and NP S2 alone gave about 80% of the gain. So the decision mostly rested on how well the NP proxy stands in for the hidden test.

## Why it probably did not transfer

1. **The proxy truths are famous molecules.** The 250 enveda-np-examples are common natural products: nearly all are in PubMed, with hundreds of papers each. A documentation prior favours exactly that kind of molecule. The hidden test is about 400 molecules in classes 1–3. Class 3 is not in PubChem at all, and class 2 molecules have no public spectra, which suggests they are rarely studied. Our proxy had almost no class-3-like or weakly documented truths.
2. **The prior has no downside on the proxy.** When almost every NP truth is documented, boosting documented candidates can only help it. The two sets that could show the cost (Val A S1 and the e180-only stress test) showed it: +0.006 and −0.064.
3. **The pool addition took over the top-25.** On the test placeholder, 55% of top-25 entries were new PubChem structures, and the median window grew from 107 to 175 candidates. Offline, Part B was measured only as a decoy cost (−0.003), because none of our truths needed it. Its class-2 benefit was assumed, not measured. On the LB, documented PubChem decoys appear to have pushed true answers down.
4. **We can't separate the parts.** Part A (prior) and Part B (pool) were submitted together, so the LB can't tell which one hurt. The −0.013 is also within LB noise (±0.03). The firm conclusion is only that the predicted +0.1 did not happen.

## Lessons

- An objective dominated by a proxy that shares the feature's bias can't validate that feature. Val A, the only less-biased set, said "small gain at best", and that was the right forecast.
- Pre-registration worked as designed: it stopped tuning. But its objective weights were set for NK-06, where the NP proxy wasn't biased toward the feature being tested.
- **Rule from now on** (agreed with the Senior Manager): no submission on a gain that only shows on the NP proxy. A Track 1 change needs a gain on Val A S1/S2 (CI lower bound > 0) or a test that mimics class 2 and class 3, not the NP proxy alone.

## Open options (none started)

- Part A alone at a small D: it fails the new rule (Val A S1 +0.004 at D 0.02, CI includes 0), so it won't be submitted on current evidence.
- Build a weakly documented proxy: Val A molecules with nPMID ≤ 3, plus truths removed from PubChem to mimic class 3. That would let any future prior be judged fairly.
- Otherwise keep NK-06 as Track 1's entry for the final blend.
