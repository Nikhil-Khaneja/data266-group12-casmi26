"""Validation harness + sanity scorers (NOT models). Prints aggregates only.

    uv run --with polars --with pyarrow --with numpy python -I shared/validate.py \
        data/raw/train.parquet data/raw/test.parquet data/raw/sample_submission.csv \
        data/derived/exclusion_rows.parquet outputs/sanity

What it does (design doc sections 2, 3, 4):
 1. Pool = structures of the filtered train (shared/candidates.py).
 2. Validation = molecules with split == "val" (shared/split.py on inchikey14), queried with their
    own filtered-train spectra. Three pool settings (shared/validate.py reports all three):
      V-sim (THE STANDARD): the molecule's own structure is removed from the pool with probability
            106/400 = 26.5% (deterministic hash of the molecule key, no RNG) and kept otherwise.
            Why: on the real test, 106 of 400 answers are not in a filtered-train pool and 294 are,
            so the recall ceiling is 73.5%. V-sim reproduces that ceiling locally (recall@all is
            about 0.72, i.e. 0.735 times the mass-window recall of V-in), so MRR@25 here is on the
            same scale as the test.
      V-in : the answer is always in the pool (ceiling about 98.5%, too optimistic).
      V-out: the answer is never in the pool (recall@all and MRR are 0 by construction).
    FOR MEMBERS: a model that uses a spectrum library (library search or anything that looks up
    train spectra) must EXCLUDE the query molecule's own spectra from the library, and no model
    may train on validation molecules. Otherwise the validation score is inflated. Build your
    pool with make_pool(pool, val_keys, "V-sim").
 2b. Validation SUBSETS (all reported in V-sim; see subset_report):
      Val A (default for tuning), Val B, Enveda-180-only. Val A/B = shared/split.py val_part(key),
      about 50/50, a fixed split of the validation molecules. Val B is used ONCE, when picking finals:
      final models are retrained on everything but Val B (train + Val A) and checked once on Val B.
      Do not tune on Val B. Enveda-180-only = validation molecules with Enveda-180 library spectra
      (rule in enveda_keys; the test set is all Enveda-180 / timsTOF, so this is the closest local proxy).
 3. Sanity scorers (random order, mass-error order) only prove the pipeline end to end.
 4. The same pipeline on test writes outputs/.../test_sanity.parquet and a Kaggle-format CSV,
    checked against sample_submission.csv. The file is a sanity file: DO NOT submit it.
"""
import hashlib
import os
import sys

import numpy as np
import polars as pl

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from candidates import ADDUCT_SHIFT_7, candidates, load_pool, molecule_masses  # noqa: E402
from make_exclusion import load_train_filtered  # noqa: E402
from metric import mrr_at_25, recall_at_k  # noqa: E402
from predictions import check_against_sample, to_kaggle_submission, write_predictions  # noqa: E402
from split import assign_split, val_part  # noqa: E402

SEED = 42
VSIM_SALT = "casmi26-vsim-v1:"  # separate from the split salt
VSIM_REMOVE_PER_1000 = 265  # 106/400 = 26.5%
SETTINGS = ("V-sim", "V-in", "V-out")  # V-sim is the standard


def vsim_removed(key):
    """True if V-sim removes this validation molecule's own structure from the pool."""
    h = int(hashlib.sha256((VSIM_SALT + key).encode("utf-8")).hexdigest()[:8], 16)
    return h % 1000 < VSIM_REMOVE_PER_1000


def make_pool(pool, val_keys, setting):
    """Candidate pool for a validation setting (val_keys: iterable of validation molecule keys)."""
    val_keys = list(val_keys)
    if setting == "V-in":
        return pool
    if setting == "V-out":
        drop = val_keys
    elif setting == "V-sim":
        drop = [k for k in val_keys if vsim_removed(k)]
    else:
        raise ValueError("unknown setting %r" % setting)
    return pool.filter(~pl.col("inchikey14").is_in(drop))


def enveda_keys(train_p, excl_p, keys, lib="enveda-180"):
    """Molecules (among `keys`) with spectra from the Enveda-180 library, by three rules.

    Uses the filtered train. A molecule can have spectra in several libraries (about 10% do), so:
      any      at least one spectrum is from enveda-180        (default, used by subset_report)
      majority more than half of its spectra are from enveda-180
      only     all its spectra are from enveda-180
    Returns {rule: set of keys}. Why "any" is the default: the molecule is then part of the Enveda-180 set,
    which is where all test molecules come from.
    """
    t = (load_train_filtered(train_p, excl_p, ["inchikey14", "ingest_lib"]).collect()
         .filter(pl.col("inchikey14").is_in(list(keys)))
         .group_by("inchikey14").agg(pl.len().alias("n"), (pl.col("ingest_lib") == lib).sum().alias("e")))
    return {"any": set(t.filter(pl.col("e") > 0)["inchikey14"]),
            "majority": set(t.filter(pl.col("e") * 2 > pl.col("n"))["inchikey14"]),
            "only": set(t.filter(pl.col("e") == pl.col("n"))["inchikey14"])}


def val_subsets(train_p, excl_p, val_keys, enveda_rule="any"):
    """{"Val A": keys, "Val B": keys, "Enveda-180": keys} for validation molecule keys."""
    val_keys = list(val_keys)
    e = enveda_keys(train_p, excl_p, val_keys)[enveda_rule]
    return {"Val A": {k for k in val_keys if val_part(k) == "A"},
            "Val B": {k for k in val_keys if val_part(k) == "B"},
            "Enveda-180": e}


def subset_report(cands, scored, truths, subsets, setting="V-sim"):
    """Print pool recall@all and, per scorer, MRR@25 / recall@25 on each subset (aggregates only).
    cands: candidate table of the setting; scored: {name: ranked prediction table (write_predictions)}."""
    g = cands.group_by("molecule_id", maintain_order=True).agg("candidate_key")
    full = dict(zip(g["molecule_id"], g["candidate_key"]))
    lists = {n: as_lists(p) for n, p in scored.items()}
    print("\n## %s by subset (default for tuning: Val A; Val B once, for finals)" % setting)
    for sub, keys in list(subsets.items()) + [("All val", set(truths))]:
        tr = {m: t for m, t in truths.items() if m in keys}
        if not tr:
            print("- %s: no molecules" % sub)
            continue
        print("- %s: %d molecules, pool recall@all %.4f" % (sub, len(tr), recall_at_k(full, tr, None)))
        for n, l in lists.items():
            print("    %-16s MRR@25 %.4f  recall@25 %.4f" % (n, mrr_at_25(l, tr), recall_at_k(l, tr, 25)))


def validation_setup(train_p, excl_p, legacy7=False):
    """Returns (pool, masses of validation molecules, truths dict, n val molecules). Aggregate-free helper.
    Membership is ALWAYS the old rule (a validation molecule with at least one spectrum of the 7 legacy adducts),
    so old and new numbers share molecules. legacy7=False (default) computes each one's neutral mass from
    spectra of all ten adducts; legacy7=True reproduces the NK-01-era masses exactly."""
    pool = load_pool(train_p, excl_p)
    sp = (load_train_filtered(train_p, excl_p, ["inchikey14", "adduct", "precursor_mz"]).collect()
          .with_columns(pl.col("inchikey14").map_elements(assign_split, return_dtype=pl.String).alias("split"))
          .filter(pl.col("split") == "val").rename({"inchikey14": "molecule_id"}))
    old = molecule_masses(sp, ADDUCT_SHIFT_7)
    masses = old if legacy7 else molecule_masses(sp).join(old.select("molecule_id"), on="molecule_id", how="semi")
    return pool, masses, {m: m for m in masses["molecule_id"]}, sp["molecule_id"].n_unique()


def random_scorer(cands, seed=SEED):
    """SANITY CHECK, not a model: random order."""
    return cands.with_columns(pl.Series("score", np.random.default_rng(seed).random(cands.height)))


def mass_error_scorer(cands):
    """SANITY CHECK, not a model: closest mass first."""
    return cands.with_columns((-pl.col("mass_error_ppm").abs()).alias("score"))


def as_lists(pred):
    """Ranked table -> dict molecule_id -> candidate keys, best first (for shared/metric.py)."""
    g = pred.sort(["molecule_id", "rank"]).group_by("molecule_id", maintain_order=True).agg("candidate_key")
    return dict(zip(g["molecule_id"], g["candidate_key"]))


def pool_stats(name, cands, ids):
    n = cands.group_by("molecule_id").len()
    m = dict(zip(n["molecule_id"], n["len"]))
    sizes = np.array([m.get(i, 0) for i in ids])
    print("- %s: %d molecules, pool size median %g, mean %.1f, max %d, empty pool %.2f%% (%d)" % (
        name, len(ids), np.median(sizes), sizes.mean(), sizes.max(), 100 * (sizes == 0).mean(), (sizes == 0).sum()))


def main(train_p, test_p, sample_p, excl_p, outdir):
    os.makedirs(outdir, exist_ok=True)
    pool, masses, truths, n_val_mol = validation_setup(train_p, excl_p)
    print("pool (filtered-train structures): %d" % pool.height)
    print("validation molecules (shared split rule): %d; with a supported adduct: %d" % (n_val_mol, masses.height))
    val_keys = masses["molecule_id"].to_list()
    print("\n## Validation (V-sim is the standard setting)")
    for name in SETTINGS:
        p = make_pool(pool, val_keys, name)
        c = candidates(p, masses)
        print("- %s%s" % (name, " (STANDARD)" if name == "V-sim" else ""))
        pool_stats("  candidate pool (%d structures)" % p.height, c, val_keys)
        g = c.group_by("molecule_id", maintain_order=True).agg("candidate_key")
        full = dict(zip(g["molecule_id"], g["candidate_key"]))
        print("  recall@all of the pool (shared/metric.py): %.4f" % recall_at_k(full, truths, None))
        for sname, scorer in (("random", random_scorer), ("mass-error", mass_error_scorer)):
            pred = write_predictions(scorer(c), os.path.join(outdir, "val_%s_%s.parquet" % (name, sname)))
            lists = as_lists(pred)
            print("  SANITY scorer %-10s MRR@25 %.4f, recall@25 %.4f" % (
                sname, mrr_at_25(lists, truths), recall_at_k(lists, truths, 25)))

    subs = val_subsets(train_p, excl_p, val_keys)
    en = enveda_keys(train_p, excl_p, val_keys)
    print("\nsubset sizes (validation molecules with a supported adduct): %s" % ", ".join(
        "%s %d" % (k, len(v)) for k, v in subs.items()))
    print("Enveda-180 rules: %s (default: any)" % ", ".join("%s %d" % (r, len(v)) for r, v in en.items()))
    cv = candidates(make_pool(pool, val_keys, "V-sim"), masses)
    subset_report(cv, {"random": write_predictions(random_scorer(cv), os.path.join(outdir, "val_V-sim_random.parquet")),
                       "mass-error": write_predictions(mass_error_scorer(cv), os.path.join(outdir, "val_V-sim_mass-error.parquet"))},
                  truths, subs)

    # ---- test: same pipeline, sanity scorer, Kaggle format check
    print("\n## Test (400 molecules, pool = filtered train)")
    te = pl.read_parquet(test_p, columns=["molecule_id", "adduct", "precursor_mz"])
    tm = molecule_masses(te)
    tc = candidates(pool, tm)
    pool_stats("test candidate pool", tc, te["molecule_id"].unique().to_list())
    pred = write_predictions(mass_error_scorer(tc), os.path.join(outdir, "test_sanity.parquet"))
    out_csv = os.path.join(outdir, "test_sanity_submission.csv")
    print("Kaggle converter counts:", to_kaggle_submission(pred, sample_p, out_csv))
    print("check against sample_submission.csv:", check_against_sample(out_csv, sample_p) or "structure OK")
    print("(sanity file only, never submit it)")


if __name__ == "__main__":
    main(*sys.argv[1:6])
