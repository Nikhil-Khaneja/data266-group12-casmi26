"""fill_indices: distinct, outside the mass window, nearest mass first (pure Python)."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "members", "nikhil", "kaggle"))
from _fill import fill_indices  # noqa: E402

MASS = [100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0]
SMILES = ["a", "b", "c", "d", "e", "f", "g"]


class FillTests(unittest.TestCase):
    def test_outside_window_nearest_first(self):
        # window = indices 3..4 (masses 103, 104); neutral 103.4 -> next nearest: 103? no, outside only
        out = fill_indices(MASS, SMILES, 3, 5, 103.4, ["d", "e"], 3)
        self.assertEqual(out, [2, 5, 1])  # 102 (0.8 away), 105 (1.6), 101 (2.4)

    def test_distinct_and_skips_used_smiles(self):
        out = fill_indices(MASS, SMILES, 3, 5, 103.4, ["c"], 3)
        self.assertNotIn(2, out)
        self.assertEqual(len(set(out)), len(out))

    def test_edges_and_exhaustion(self):
        self.assertEqual(fill_indices(MASS, SMILES, 0, 7, 103.0, [], 5), [])  # window is everything
        self.assertEqual(len(fill_indices(MASS, SMILES, 0, 0, 0.0, [], 4)), 4)  # no mass: any distinct


if __name__ == "__main__":
    unittest.main()
