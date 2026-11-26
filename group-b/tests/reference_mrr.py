"""Reference MRR@K implementation (pure Python, no dependencies).

Definition (from our proposal, to be confirmed against the Kaggle Evaluation tab):
    MRR@K = (1/N) * sum_i  [r_i <= K] / r_i
where r_i is the 1-based rank of the true structure for molecule i in that
molecule's ranked list. If the truth is absent or ranked beyond K, the term is 0.

Open questions that change the result (see docs/qa/validation_checklist.md):
  * Duplicate candidates in one list: we take the FIRST occurrence as the rank
    (a duplicate still occupies a slot, matching a plain positional rank).
  * Lists longer than K: only the first K are scored.
  * Molecules with no prediction rows count as 0 and stay in the denominator N.
Keys must already be canonical (e.g. InChIKey first block); this module does no
chemistry and does not import RDKit.
"""

K_DEFAULT = 25


def reciprocal_rank(ranked, truth, k=K_DEFAULT):
    """Return 1/rank of `truth` in `ranked` (1-based) if rank <= k, else 0.0."""
    for position, candidate in enumerate(ranked[:k], start=1):
        if candidate == truth:
            return 1.0 / position
    return 0.0


def mrr_at_k(predictions, truths, k=K_DEFAULT):
    """Mean reciprocal rank at k.

    predictions: dict molecule_id -> list of candidate keys, best first.
    truths:      dict molecule_id -> true key.
    Every molecule in `truths` counts in the denominator, even with no prediction.
    """
    if not truths:
        raise ValueError("truths is empty; MRR is undefined")
    total = 0.0
    for mol_id, truth in truths.items():
        total += reciprocal_rank(predictions.get(mol_id, []), truth, k)
    return total / len(truths)


def top_k_hit_rate(predictions, truths, k=K_DEFAULT):
    """Fraction of molecules whose truth appears in the first k candidates."""
    if not truths:
        raise ValueError("truths is empty; hit rate is undefined")
    hits = sum(1 for m, t in truths.items() if t in predictions.get(m, [])[:k])
    return hits / len(truths)
