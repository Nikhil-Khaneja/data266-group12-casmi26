"""Effect of filling short lists (distinct nearest-mass structures outside the window) on V-sim validation.

    uv run --with polars --with pyarrow --with numpy python -I members/nikhil/kaggle/eval_fill.py \
        data/raw/train.parquet data/derived/exclusion_rows.parquet
Real candidates use the mass-error order (sanity scorer, not a model); compared with and without the fill.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(ROOT, "shared"))
sys.path.insert(0, HERE)
from _fill import fill_indices  # noqa: E402
from validate import make_pool, validation_setup  # noqa: E402

pool, masses, truths, _ = validation_setup(sys.argv[1], sys.argv[2])
val_ids = masses["molecule_id"].to_list()
p = make_pool(pool, val_ids, "V-sim")  # sorted by (mass, key)
pm, pk, ps = p["mass"].to_numpy(), p["inchikey14"].to_numpy(), p["smiles"].to_numpy()
mm = masses["neutral_mass"].to_numpy()
rr = {"no fill": [0.0, 0, 0], "fill": [0.0, 0, 0]}  # sum of RR, hits@25, hits@all-listed
n_short = n_filled_entries = 0
for m, nm in zip(val_ids, mm):
    tol = nm * 10e-6
    lo, hi = int(np.searchsorted(pm, nm - tol, "left")), int(np.searchsorted(pm, nm + tol, "right"))
    err = np.abs((nm - pm[lo:hi]) / pm[lo:hi] * 1e6)
    order = lo + np.lexsort((pk[lo:hi], err))
    real = list(order[:25])
    lists = {"no fill": real}
    if len(real) < 25:
        n_short += 1
        extra = fill_indices(pm, ps, lo, hi, nm, [ps[i] for i in real], 25 - len(real))
        n_filled_entries += len(extra)
        lists["fill"] = real + extra
    else:
        lists["fill"] = real
    t = truths[m]
    for name, idx in lists.items():
        keys = [pk[i] for i in idx]
        if t in keys:
            rr[name][0] += 1.0 / (keys.index(t) + 1)
            rr[name][1] += 1
n = len(val_ids)
print("V-sim, %d val molecules; %d (%.1f%%) have fewer than 25 real candidates; %d filler entries added" % (
    n, n_short, 100 * n_short / n, n_filled_entries))
for name, (s, h, _) in rr.items():
    print("%-8s MRR@25 %.4f  recall@25 %.4f" % (name, s / n, h / n))
