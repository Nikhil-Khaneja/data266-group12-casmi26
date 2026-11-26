"""Known-answer tests for the MRR@25 reference implementation.

Run from the repo root with no extra packages:
    python3 -m unittest discover -s tests -v
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(__file__))
from reference_mrr import mrr_at_k, reciprocal_rank, top_k_hit_rate  # noqa: E402


class ReciprocalRankTests(unittest.TestCase):
    def test_rank_1_scores_1(self):
        self.assertEqual(reciprocal_rank(["A", "B"], "A"), 1.0)

    def test_rank_4_scores_quarter(self):  # example from the proposal
        self.assertEqual(reciprocal_rank(["w", "x", "y", "A"], "A"), 0.25)

    def test_rank_25_scores_1_over_25(self):
        ranked = ["x%d" % i for i in range(24)] + ["A"]
        self.assertAlmostEqual(reciprocal_rank(ranked, "A"), 1 / 25)

    def test_rank_26_scores_zero(self):  # cutoff boundary
        ranked = ["x%d" % i for i in range(25)] + ["A"]
        self.assertEqual(reciprocal_rank(ranked, "A"), 0.0)

    def test_absent_scores_zero(self):
        self.assertEqual(reciprocal_rank(["x", "y"], "A"), 0.0)

    def test_empty_list_scores_zero(self):
        self.assertEqual(reciprocal_rank([], "A"), 0.0)

    def test_duplicate_uses_first_occurrence(self):
        self.assertEqual(reciprocal_rank(["x", "A", "A"], "A"), 0.5)

    def test_duplicate_still_occupies_a_slot(self):
        # Convention under test: duplicates are not collapsed.
        self.assertAlmostEqual(reciprocal_rank(["x", "x", "A"], "A"), 1 / 3)


class MrrTests(unittest.TestCase):
    def test_worked_example(self):
        # m1 rank 1 -> 1, m2 rank 4 -> .25, m3 absent -> 0, m4 rank 2 -> .5
        preds = {
            "m1": ["A", "b"],
            "m2": ["p", "q", "r", "C"],
            "m3": ["z"],
            "m4": ["y", "D"],
        }
        truths = {"m1": "A", "m2": "C", "m3": "X", "m4": "D"}
        self.assertAlmostEqual(mrr_at_k(preds, truths), (1 + 0.25 + 0 + 0.5) / 4)
        self.assertAlmostEqual(top_k_hit_rate(preds, truths), 3 / 4)

    def test_missing_molecule_counts_in_denominator(self):
        truths = {"m1": "A", "m2": "B"}
        self.assertAlmostEqual(mrr_at_k({"m1": ["A"]}, truths), 0.5)

    def test_extra_predicted_molecules_are_ignored(self):
        truths = {"m1": "A"}
        preds = {"m1": ["A"], "ghost": ["A"]}
        self.assertEqual(mrr_at_k(preds, truths), 1.0)

    def test_perfect_and_zero(self):
        truths = {"m1": "A", "m2": "B"}
        self.assertEqual(mrr_at_k({"m1": ["A"], "m2": ["B"]}, truths), 1.0)
        self.assertEqual(mrr_at_k({"m1": ["x"], "m2": ["y"]}, truths), 0.0)

    def test_k_parameter(self):
        self.assertEqual(mrr_at_k({"m": ["x", "A"]}, {"m": "A"}, k=1), 0.0)
        self.assertEqual(mrr_at_k({"m": ["x", "A"]}, {"m": "A"}, k=2), 0.5)

    def test_empty_truths_raises(self):
        with self.assertRaises(ValueError):
            mrr_at_k({}, {})


if __name__ == "__main__":
    unittest.main()
