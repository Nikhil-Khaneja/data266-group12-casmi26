"""Val A / Val B split, unchanged train/val membership, Enveda-180 rules, deterministic pool.

Pure-Python tests always run. Data tests need polars/pyarrow/numpy and the local data, else skipped:
    uv run --with polars --with pyarrow --with numpy python -I tests/test_valab.py
"""
import hashlib
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "shared"))
import split  # noqa: E402

TRAIN = os.path.join(ROOT, "data", "raw", "train.parquet")
EXCL = os.path.join(ROOT, "data", "derived", "exclusion_rows.parquet")
KEYS = ["K%06d" % i for i in range(20000)]
# sha256 of assign_split(k)[0] + fold5(k) over KEYS, recorded BEFORE val_part was added (2026-11-21)
GOLDEN = "8ca034317dbf045b0760e1325f700950c4ad70473ff0f0438cadd39657126f5c"

try:
    import polars  # noqa: F401
    from validate import enveda_keys, val_subsets, validation_setup
    from candidates import load_pool
    HAVE = os.path.exists(TRAIN) and os.path.exists(EXCL)
except ImportError:
    HAVE = False


class SplitTests(unittest.TestCase):
    def test_train_val_membership_and_folds_unchanged(self):
        s = "".join(split.assign_split(k)[0] + str(split.fold5(k)) for k in KEYS)
        self.assertEqual(hashlib.sha256(s.encode()).hexdigest(), GOLDEN)

    def test_val_part_only_for_val_about_50_50_and_deterministic(self):
        parts = [split.val_part(k) for k in KEYS]
        for k, p in zip(KEYS, parts):
            self.assertEqual(p is not None, split.assign_split(k) == "val")
        a, b = parts.count("A"), parts.count("B")
        self.assertEqual(a + b, sum(split.assign_split(k) == "val" for k in KEYS))
        self.assertAlmostEqual(a / (a + b), 0.5, delta=0.06)
        self.assertEqual(parts, [split.val_part(k) for k in KEYS])


@unittest.skipUnless(HAVE, "needs polars and data")
class DataTests(unittest.TestCase):
    def test_val_set_size_unchanged_and_ab_cover_it(self):
        pool, masses, truths, n_val = validation_setup(TRAIN, EXCL)
        self.assertEqual(n_val, 13751)  # recorded before val_part existed
        keys = list(truths)
        sub = val_subsets(TRAIN, EXCL, keys)
        self.assertEqual(sub["Val A"] | sub["Val B"], set(keys))
        self.assertFalse(sub["Val A"] & sub["Val B"])
        self.assertAlmostEqual(len(sub["Val A"]) / len(keys), 0.5, delta=0.03)

    def test_enveda_rules_nested(self):
        pool, masses, truths, _ = validation_setup(TRAIN, EXCL)
        e = enveda_keys(TRAIN, EXCL, list(truths))
        self.assertTrue(e["only"] <= e["majority"] <= e["any"])
        self.assertGreater(len(e["any"]), 0)

    def test_pool_is_deterministic(self):
        a, b = load_pool(TRAIN, EXCL), load_pool(TRAIN, EXCL)
        self.assertTrue(a.equals(b))


if __name__ == "__main__":
    unittest.main()
