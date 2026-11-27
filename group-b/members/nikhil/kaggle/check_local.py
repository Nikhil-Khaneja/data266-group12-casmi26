"""Local check of a notebook's submission.csv against our local pipeline output (aggregates only).

    uv run --with polars --with pyarrow --with numpy python -I members/nikhil/kaggle/check_local.py \
        <notebook submission.csv> <reference predictions .parquet> data/raw/sample_submission.csv [exclusion_rows.parquet]

Compares per molecule the top-25 SMILES order with the reference table (shared/predictions format),
and runs shared/predictions.check_against_sample. Optionally also compares the in-notebook exclusion list size.
"""
import csv
import os
import sys

import polars as pl

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(ROOT, "shared"))
from predictions import check_against_sample  # noqa: E402

sub, ref_path, sample = sys.argv[1:4]
nb = {r["molecule_id"]: r["smiles"].split(";") for r in csv.DictReader(open(sub, newline=""))}
ref = pl.read_parquet(ref_path).filter(pl.col("rank") <= 25).sort(["molecule_id", "rank"])
g = ref.group_by("molecule_id", maintain_order=True).agg("candidate")
ref = {m: l for m, l in zip(g["molecule_id"].to_list(), g["candidate"].to_list())}
same_all = same_top1 = 0
overlap = []
for m, r in ref.items():
    c = nb.get(m, [])[:len(r)]  # a padded cell repeats its last SMILES after the real candidates
    same_all += c == r
    same_top1 += bool(c) and c[0] == r[0]
    overlap.append(len(set(c) & set(r)) / max(len(r), 1))
print("molecules in reference: %d, in notebook output: %d" % (len(ref), len(nb)))
print("identical top-25 order: %d (%.1f%%); identical top-1: %d (%.1f%%); mean top-25 set overlap %.4f" % (
    same_all, 100 * same_all / len(ref), same_top1, 100 * same_top1 / len(ref), sum(overlap) / len(overlap)))
print("check_against_sample:", check_against_sample(sub, sample) or "structure OK")
if len(sys.argv) > 4:
    print("local exclusion list rows: %d" % pl.read_parquet(sys.argv[4]).height)
