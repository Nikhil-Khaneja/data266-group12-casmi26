"""Common prediction table writer and the Kaggle converter.

Table (long form): molecule_id, candidate (SMILES), candidate_key (inchikey14),
score (higher = better), rank (1 = best per molecule, recomputed here).
Kaggle file: molecule_id,smiles with the top 25 SMILES joined by ';' in rank order,
one row per molecule, in the order of sample_submission.csv (design doc F4).
Still unconfirmed (A8): whether fewer than 25 is accepted and whether order is rank.
"""
import csv

import polars as pl

TOP_TABLE = 100
TOP_KAGGLE = 25


def write_predictions(df, path, top=TOP_TABLE):
    """Recompute rank from score (ties broken by candidate_key), keep the top `top`, write Parquet."""
    out = (df.select(["molecule_id", "candidate", "candidate_key", "score"])
           .sort(["molecule_id", "score", "candidate_key"], descending=[False, True, False])
           .with_columns(pl.int_range(1, pl.len() + 1).over("molecule_id").alias("rank"))
           .filter(pl.col("rank") <= top))
    out.write_parquet(path)
    return out


def to_kaggle_submission(pred, sample_path, out_path, k=TOP_KAGGLE):
    """pred: a table from write_predictions. Writes the Kaggle CSV and returns counts."""
    with open(sample_path, newline="") as f:
        sample_ids = [r["molecule_id"] for r in csv.DictReader(f)]
    top = (pred.filter(pl.col("rank") <= k).sort(["molecule_id", "rank"])
           .group_by("molecule_id", maintain_order=True)
           .agg(pl.col("candidate").alias("c")))
    cells = {m: c for m, c in zip(top["molecule_id"], top["c"])}
    extra = set(cells) - set(sample_ids)
    if extra:
        raise ValueError("%d molecule_ids are not in the sample submission" % len(extra))
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")  # same line ends as sample_submission.csv
        w.writerow(["molecule_id", "smiles"])
        for m in sample_ids:
            w.writerow([m, ";".join(cells.get(m, []))])
    sizes = [len(cells.get(m, [])) for m in sample_ids]
    return {"molecules": len(sample_ids), "empty": sum(s == 0 for s in sizes),
            "short_of_%d" % k: sum(0 < s < k for s in sizes), "full": sum(s == k for s in sizes)}


def check_against_sample(out_path, sample_path, k=TOP_KAGGLE):
    """Structure check against sample_submission.csv. Returns a list of problems (empty = ok)."""
    rd = lambda p: list(csv.reader(open(p, newline="")))  # noqa: E731
    a, s = rd(out_path), rd(sample_path)
    bad = []
    if a[0] != s[0]:
        bad.append("header %s != %s" % (a[0], s[0]))
    if [r[0] for r in a[1:]] != [r[0] for r in s[1:]]:
        bad.append("molecule_id column differs from the sample (ids or order)")
    bad += ["row %d has %d candidates (> %d)" % (i, len(r[1].split(";")), k)
            for i, r in enumerate(a[1:], 1) if len(r[1].split(";")) > k]
    return bad
