"""V-sim must reproduce the test recall ceiling (294/400 = 0.735) within a few points.

Needs polars/pyarrow/numpy and the local data; skipped otherwise. Run:
    uv run --with polars --with pyarrow --with numpy python -I tests/test_vsim.py
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "shared"))
TRAIN = os.path.join(ROOT, "data", "raw", "train.parquet")
EXCL = os.path.join(ROOT, "data", "derived", "exclusion_rows.parquet")

try:
    from validate import make_pool, validation_setup, vsim_removed
    from candidates import candidates
    from metric import recall_at_k
    HAVE = os.path.exists(TRAIN) and os.path.exists(EXCL)
except ImportError:
    HAVE = False


class VsimHashTests(unittest.TestCase):
    @unittest.skipUnless(HAVE, "needs polars and data")
    def test_hash_is_deterministic_and_about_26_5_percent(self):
        keys = ["K%06d" % i for i in range(20000)]
        share = sum(vsim_removed(k) for k in keys) / len(keys)
        self.assertEqual([vsim_removed(k) for k in keys[:50]], [vsim_removed(k) for k in keys[:50]])
        self.assertAlmostEqual(share, 0.265, delta=0.01)


@unittest.skipUnless(HAVE, "needs polars and data")
class VsimRecallTests(unittest.TestCase):
    def test_recall_all_close_to_test_ceiling(self):
        pool, masses, truths, _ = validation_setup(TRAIN, EXCL)
        c = candidates(make_pool(pool, list(truths), "V-sim"), masses)
        g = c.group_by("molecule_id", maintain_order=True).agg("candidate_key")
        recall = recall_at_k(dict(zip(g["molecule_id"], g["candidate_key"])), truths, None)
        self.assertAlmostEqual(recall, 0.735, delta=0.03)  # 294/400


if __name__ == "__main__":
    unittest.main()
