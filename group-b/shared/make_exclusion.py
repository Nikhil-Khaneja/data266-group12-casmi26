"""Exclusion of train rows that exactly match a test spectrum (charter rule 11).

Why: every test spectrum also sits in train.parquet with its label. We do not use
that (team decision, option B). Every pipeline trains on train WITHOUT these rows.

Build the list (once, locally; the output is git-ignored under data/derived/):
    uv run --with polars --with pyarrow python -I shared/make_exclusion.py \
        data/raw/train.parquet data/raw/test.parquet data/derived/exclusion_rows.parquet

Use it in your own pipeline (import by path, or copy this 6-line function):
    from make_exclusion import load_train_filtered
    train = load_train_filtered("data/raw/train.parquet", "data/derived/exclusion_rows.parquet")

The list holds only 0-based row positions in train.parquet. It contains no structure,
molecule key or test id. This script prints aggregate counts only; it never writes
which structure belongs to which test molecule.
"""
import sys

import polars as pl


def _key_cols(lf):
    return lf.with_columns(
        pl.col("precursor_mz").round(4).alias("_p"),
        pl.col("ms2_mzs").list.len().alias("_n"),
        pl.col("ms2_mzs").list.head(5).list.eval(pl.element().round(4)).alias("_h5"),
    )


def load_train_filtered(train_path, exclusion_path, columns=None):
    """Lazy train frame without the excluded rows. Call .collect() when needed."""
    lf = pl.scan_parquet(train_path).with_row_index("row_nr")
    excl = pl.scan_parquet(exclusion_path)
    lf = lf.join(excl, on="row_nr", how="anti")
    return lf.select(columns) if columns else lf


def build(train_path, test_path, out_path):
    te = _key_cols(pl.scan_parquet(test_path).select(
        ["adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities",
         "collision_energy_orig"])).collect()
    tr = _key_cols(pl.scan_parquet(train_path).with_row_index("row_nr").select(
        ["row_nr", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities",
         "collision_energy_orig"])).collect()
    j = tr.join(te, on=["_p", "adduct", "_n", "_h5"], how="inner", suffix="_te")
    exact = j.filter(
        (pl.col("ms2_mzs") == pl.col("ms2_mzs_te"))
        & (pl.col("ms2_normalized_intensities") == pl.col("ms2_normalized_intensities_te"))
        & (pl.col("collision_energy_orig") == pl.col("collision_energy_orig_te")))
    rows = exact.select("row_nr").unique().sort("row_nr")
    rows.write_parquet(out_path)
    return rows.height, te.height


def report(train_path, test_path, exclusion_path):
    """Aggregate counts only."""
    excl = pl.read_parquet(exclusion_path)
    lazy = pl.scan_parquet(train_path).with_row_index("row_nr").select(["row_nr", "inchikey14"])
    tr = lazy.collect()
    total = tr.height
    removed = excl.height
    affected = tr.join(excl, on="row_nr", how="semi")["inchikey14"].unique()
    kept = tr.join(excl, on="row_nr", how="anti")
    still = kept.filter(pl.col("inchikey14").is_in(affected.implode()))
    print("train rows: %d" % total)
    print("rows removed: %d" % removed)
    print("molecules affected (had a removed row): %d" % affected.len())
    print("remaining train rows: %d" % kept.height)
    print("remaining distinct molecules in train: %d (before: %d)" % (
        kept["inchikey14"].n_unique(), tr["inchikey14"].n_unique()))
    print("\nOpen question for the host (counts only, not used for lookup):")
    print("- affected molecules that still have other spectra in train: %d of %d" % (
        still["inchikey14"].n_unique(), affected.len()))
    print("- other train spectra of those molecules that remain: %d" % still.height)
    print("- affected molecules with no spectrum left (gone from the candidate pool): %d" % (
        affected.len() - still["inchikey14"].n_unique()))


if __name__ == "__main__":
    train_p, test_p, out_p = sys.argv[1:4]
    n, n_test = build(train_p, test_p, out_p)
    print("wrote %d excluded row positions for %d test spectra" % (n, n_test))
    report(train_p, test_p, out_p)
