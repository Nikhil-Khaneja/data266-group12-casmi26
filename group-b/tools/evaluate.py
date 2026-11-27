"""Score a prediction table the team way: MRR@25 and recall@25 on the tautomer-canonical InChIKey14.

    uv run --with polars --with pyarrow --with numpy --with rdkit==2026.9.2 python -I tools/evaluate.py \
        --pred members/<name>/outputs/<EXP-ID>/val_a.parquet \
        --truth members/<name>/outputs/truth_val_a.parquet \
        --exp <EXP-ID> --set "Val A" [--cache data/derived/tkeys.npz]

--pred : table from shared/predictions.write_predictions (molecule_id, candidate, candidate_key, score, rank).
--truth: one row per molecule of the set: molecule_id, truth_key (inchikey14), truth_smiles.
         Every molecule in --truth counts; a molecule with no predictions scores 0.
Prints aggregates only (never ids or SMILES): one line to paste into docs/experiment_log.md and reports/<EXP-ID>.md.
"""
import argparse
import os
import sys

import polars as pl

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "shared"))
from metric import mrr_at_25, recall_at_k  # noqa: E402
from tautomer import tautomer_key_map  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--set", required=True, help='e.g. "Val A", "NP proxy 0%%", "NP proxy 75%%", "Val B"')
    ap.add_argument("--cache", default=None, help="tautomer-key cache (.npz, git-ignored)")
    ap.add_argument("--plain", action="store_true", help="plain inchikey14 match (for comparison only)")
    a = ap.parse_args()

    pred = pl.read_parquet(a.pred).sort(["molecule_id", "rank"])
    truth = pl.read_parquet(a.truth)
    g = pred.group_by("molecule_id", maintain_order=True).agg("candidate_key")
    preds = dict(zip(g["molecule_id"].to_list(), g["candidate_key"].to_list()))
    truths = dict(zip(truth["molecule_id"].to_list(), truth["truth_key"].to_list()))

    key_map = None
    if not a.plain:
        s = pl.concat([pred.select(pl.col("candidate_key").alias("k"), pl.col("candidate").alias("s")),
                       truth.select(pl.col("truth_key").alias("k"), pl.col("truth_smiles").alias("s"))]).unique("k")
        key_map = tautomer_key_map(s["k"].to_list(), s["s"].to_list(), a.cache)

    mrr = mrr_at_25(preds, truths, key_map=key_map)
    r25 = recall_at_k(preds, truths, k=25, key_map=key_map)
    rall = recall_at_k(preds, truths, k=None, key_map=key_map)
    covered = sum(m in preds for m in truths)
    match = "plain" if a.plain else "tautomer"
    print(f"{a.exp} | {a.set} | MRR@25 {mrr:.4f} | recall@25 {r25:.4f} | recall@all {rall:.4f} | "
          f"n={len(truths)} (with predictions {covered}) | {match} key")


if __name__ == "__main__":
    main()
