"""No test spectrum may survive in the filtered train (charter rule 11).

Needs polars/pyarrow and the local data; skipped otherwise. Run with:
    uv run --with polars --with pyarrow python -I -m unittest tests.test_exclusion -v
(or: python -I tests/test_exclusion.py from the repo root)
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "shared"))
TRAIN = os.path.join(ROOT, "data", "raw", "train.parquet")
TEST = os.path.join(ROOT, "data", "raw", "test.parquet")
EXCL = os.path.join(ROOT, "data", "derived", "exclusion_rows.parquet")

try:
    import polars as pl
    from make_exclusion import load_train_filtered, _key_cols
except ImportError:
    pl = None

HAVE = pl is not None and all(os.path.exists(p) for p in (TRAIN, TEST, EXCL))


@unittest.skipUnless(HAVE, "needs polars and data/raw + data/derived/exclusion_rows.parquet")
class ExclusionTests(unittest.TestCase):
    def test_no_test_spectrum_in_filtered_train(self):
        cols = ["adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities",
                "collision_energy_orig"]
        te = _key_cols(pl.scan_parquet(TEST).select(cols)).collect()
        tr = _key_cols(load_train_filtered(TRAIN, EXCL, cols)).collect()
        j = tr.join(te, on=["_p", "adduct", "_n", "_h5"], how="inner", suffix="_te")
        exact = j.filter(
            (pl.col("ms2_mzs") == pl.col("ms2_mzs_te"))
            & (pl.col("ms2_normalized_intensities") == pl.col("ms2_normalized_intensities_te")))
        self.assertEqual(exact.height, 0)

    def test_counts(self):
        n_all = pl.scan_parquet(TRAIN).select(pl.len()).collect().item()
        n_kept = load_train_filtered(TRAIN, EXCL).select(pl.len()).collect().item()
        n_test = pl.scan_parquet(TEST).select(pl.len()).collect().item()
        self.assertEqual(n_all - n_kept, n_test)  # one train row per test spectrum


if __name__ == "__main__":
    unittest.main()
