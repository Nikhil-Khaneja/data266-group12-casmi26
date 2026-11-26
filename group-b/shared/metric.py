"""MRR@25 and recall (shared, pure Python, no dependencies).

predictions: dict molecule_id -> list of candidate keys, best first.
truths:      dict molecule_id -> true key.
Keys must already be canonical (e.g. InChIKey first block). The match rule
is still unverified against the Kaggle page (design doc A1, A2).

Conventions (same as tests/reference_mrr.py, owned by QA):
  * first occurrence of the truth gives the rank; a duplicate still takes a slot
  * only the first k entries are scored
  * a molecule with no predictions scores 0 and stays in the denominator

Match rule flag (added 2026-11-22): Kaggle compares RDKit tautomer-canonical InChIKey14 (pinned 2026.03.3).
Pass key_map (dict plain inchikey14 -> tautomer-canonical key, see shared/tautomer.py) to mrr_at_25 /
recall_at_k to score that way. Default key_map=None keeps the old plain-key behaviour.
"""
K = 25


def reciprocal_rank(ranked, truth, k=K):
    """1/rank of truth (1-based) if within the first k, else 0.0."""
    for position, candidate in enumerate(ranked[:k], start=1):
        if candidate == truth:
            return 1.0 / position
    return 0.0


def _mapped(predictions, truths, key_map):
    if not key_map:
        return predictions, truths
    g = key_map.get
    return ({m: [g(c, c) for c in r] for m, r in predictions.items()}, {m: g(t, t) for m, t in truths.items()})


def mrr_at_25(predictions, truths, k=K, key_map=None):
    """Mean reciprocal rank at k (default 25) over every molecule in truths."""
    if not truths:
        raise ValueError("truths is empty; MRR is undefined")
    predictions, truths = _mapped(predictions, truths, key_map)
    total = sum(reciprocal_rank(predictions.get(m, []), t, k) for m, t in truths.items())
    return total / len(truths)


def recall_at_k(predictions, truths, k=K, key_map=None):
    """Fraction of molecules whose truth is in the first k candidates.

    k=None looks at the whole list: that is the candidate-set ceiling
    (recall@all), the most MRR@25 can reach for that candidate set.
    """
    if not truths:
        raise ValueError("truths is empty; recall is undefined")
    predictions, truths = _mapped(predictions, truths, key_map)
    hits = 0
    for m, t in truths.items():
        ranked = predictions.get(m, [])
        hits += t in (ranked if k is None else ranked[:k])
    return hits / len(truths)
