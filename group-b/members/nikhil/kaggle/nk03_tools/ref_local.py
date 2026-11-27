"""Independent LOCAL reference for the NK-03 notebook (stand-in until GPU_DEV's reference file arrives). Aggregates only.

    uv run --with-requirements members/nikhil/requirements.txt python -I members/nikhil/kaggle/nk03_tools/ref_local.py \
        data/raw/train.parquet data/derived/exclusion_rows.parquet data/raw/test.parquet <input dir from make_standin.py> <out.parquet> [--w 0.4]

Uses the repo's own functions (shared/candidates.py with polars, nk01.score_candidates, features2.featurize), NOT the notebook
code, with GPU_DEV's rules: train pool (filtered by the exclusion list, as GPU_DEV's reference) + COCONUT by the PLAIN merge
rule, mean of the per-model cosines, minus w * |ppm| / 10, ties by candidate key. Writes the common prediction table (top 100).
"""
import json
import os
import sys

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path[:0] = [os.path.join(ROOT, "members", "nikhil"), os.path.join(ROOT, "shared")]
from candidates import candidates, load_pool, molecule_masses  # noqa: E402
from features2 import ADDUCTS10, FP_BITS, N_IN, featurize, morgan_matrix  # noqa: E402
from nk01 import flat, mean_by_key, predict, score_candidates  # noqa: E402

train_p, excl_p, test_p, inp, out_p = sys.argv[1:6]
w_arg = float(sys.argv[sys.argv.index("--w") + 1]) if "--w" in sys.argv else None
cfgp = [os.path.join(r, f) for r, _, fs in os.walk(inp) for f in fs if f == "nk03_config.json"][0]
cfg = json.load(open(cfgp))
poolp = [os.path.join(r, f) for r, _, fs in os.walk(inp) for f in fs if f.endswith(".parquet") and "pool" in f]
tp = load_pool(train_p, excl_p)
if poolp:
    coco = pl.read_parquet(poolp[0])
    have = set(tp["inchikey14"].to_list())
    c = (coco.filter(~pl.col("tkey").is_in(list(have)) & ~pl.col("inchikey14").is_in(list(have)))
         .unique(subset="tkey", keep="first", maintain_order=True).select(["inchikey14", "smiles", "mass"]))
    pool = pl.concat([tp, c]).sort(["mass", "inchikey14"])
    w = 0.4 if w_arg is None else w_arg
else:
    pool, w = tp, 0.2 if w_arg is None else w_arg
print("reference pool %d structures (train %d), w %g" % (pool.height, tp.height, w))

te = pq.read_table(test_p, columns=["molecule_id", "adduct", "ionization_mode", "precursor_mz", "ms2_mzs",
                                    "ms2_normalized_intensities", "collision_energy_ev"])
mid_all = te["molecule_id"].to_numpy(zero_copy_only=False)
add_all = te["adduct"].to_numpy(zero_copy_only=False)
cnt, sel = {}, []
for i, (m, a) in enumerate(zip(mid_all, add_all)):
    if a in ADDUCTS10 and cnt.get(m, 0) < 20:
        cnt[m] = cnt.get(m, 0) + 1
        sel.append(i)
t = te.take(sel)
X = featurize(flat(t["ms2_mzs"]), flat(t["ms2_normalized_intensities"]), t["precursor_mz"].to_numpy(zero_copy_only=False),
              t["adduct"].to_numpy(zero_copy_only=False), t["ionization_mode"].to_numpy(zero_copy_only=False),
              t["collision_energy_ev"].to_pylist(), dict(peaks_total=0, peaks_dropped=0, ce_missing=0))
keys = mid_all[sel]
cands = candidates(pool, molecule_masses(pl.DataFrame({"molecule_id": mid_all, "adduct": add_all,
                                                       "precursor_mz": te["precursor_mz"].to_numpy(zero_copy_only=False)})))
fp_bits = morgan_matrix(pool["smiles"].to_list(), None, pool["inchikey14"].to_list())
fp_idx = {k: i for i, k in enumerate(pool["inchikey14"].to_list())}
W, D = cfg["width"], cfg["depth"]
cos = np.zeros(cands.height)
for m in cfg["models"]:
    layers, d = [], N_IN
    for _ in range(D):
        layers += [nn.Linear(d, W), nn.ReLU(), nn.Dropout(0.2)]
        d = W
    net = nn.Sequential(*layers, nn.Linear(d, FP_BITS))
    net.load_state_dict(torch.load(os.path.join(os.path.dirname(cfgp), m), map_location="cpu", weights_only=True))
    uk, M = mean_by_key(predict(net, X, "cpu"), keys)
    cos += score_candidates(cands, dict(zip(uk, M)), fp_idx, fp_bits, "cosine")["score"].to_numpy().astype(np.float64)
cos /= len(cfg["models"])
sc = cands.with_columns(pl.Series("score", cos - w * np.abs(cands["mass_error_ppm"].to_numpy()) / 10.0))
sc = sc.sort(["molecule_id", "score", "candidate_key"], descending=[False, True, False])
sc = sc.with_columns((pl.int_range(1, pl.len() + 1).over("molecule_id")).alias("rank")).filter(pl.col("rank") <= 100)
sc.select(["molecule_id", "candidate", "candidate_key", "score", "rank"]).write_parquet(out_p)
print("wrote %s: %d molecules, %d rows" % (out_p, sc["molecule_id"].n_unique(), sc.height))
