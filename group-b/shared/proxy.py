"""Realistic validation PROXIES for the hidden test (PM request 2026-11-22). Printing is aggregates only.

Why: V-sim (validation molecules from the whole train, 26.5% answers removed) scored NK-01 0.415, but Kaggle gave
0.126. Most hidden molecules are natural products whose structures are NOT in the train pool (classes 2/3).

 (a) NP proxy: the 250 molecules of ingest_lib == "enveda-np-examples" (same timsTOF instrument and pipeline as
     the test, 250 common natural products). They are held out of training entirely (all libraries), queried with
     their np-examples spectra only.
 (b) Enveda-180 proxy: validation molecules whose spectra are all enveda-180 (rule "only").
 Pool for both = filtered-train structures; a hash-chosen share of the query molecules' own structures is removed
 (share_permille 0 / 500 / 750) to mimic classes 2/3 being unreachable. Removal sets are nested (the 500 set is
 inside the 750 set) and deterministic.
"""
import hashlib
import os
import sys

import polars as pl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_exclusion import load_train_filtered  # noqa: E402

PROXY_SALT = "casmi26-proxy-v1:"
SHARES = (0, 500, 750)  # per mille of query molecules whose own structure is removed from the pool
NP_LIB = "enveda-np-examples"


def removed(key, share_permille):
    h = int(hashlib.sha256((PROXY_SALT + key).encode("utf-8")).hexdigest()[:8], 16)
    return h % 1000 < share_permille


def make_pool_share(pool, keys, share_permille):
    """Pool without the own structure of the query molecules selected by the share."""
    if share_permille <= 0:
        return pool
    drop = [k for k in keys if removed(k, share_permille)]
    return pool.filter(~pl.col("inchikey14").is_in(drop))


def np_keys(train_p, excl_p):
    """The enveda-np-examples molecules (inchikey14) in the filtered train."""
    t = load_train_filtered(train_p, excl_p, ["inchikey14", "ingest_lib"]).filter(pl.col("ingest_lib") == NP_LIB)
    return set(t.select("inchikey14").unique().collect()["inchikey14"])
