"""Inference for the contrastive model. Works on Kaggle (offline) and locally.

Kaggle: add the competition data + this dataset to the notebook, then
    !python /kaggle/input/<this-dataset>/predict.py --model a
Writes submission.csv (top 25 per molecule) and contrastive_scores_<model>.parquet (top 100 + cosine
scores, for the team stacker).
"""
import argparse
import glob
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import ADDUCT_ID, ce_mean, neutral_mass, topk_peaks  # noqa: E402
from models import build  # noqa: E402

TIERS_PPM = [10, 20, 50]


def find_test():
    hits = glob.glob("/kaggle/input/**/test.parquet", recursive=True)
    return hits[0] if hits else str(HERE.parents[1] / "Data" / "test.parquet")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="a")
    ap.add_argument("--test", default=None)
    ap.add_argument("--out", default="submission.csv")
    args = ap.parse_args()
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    test = pl.read_parquet(args.test or find_test())
    mode = test["ionization_mode"].to_list()
    adduct = np.array([ADDUCT_ID.get(a, ADDUCT_ID["[M+H]+"] if m == "positive" else ADDUCT_ID["[M-H]-"])
                       for a, m in zip(test["adduct"].to_list(), mode)])
    prec = test["precursor_mz"].to_numpy().astype(np.float64)
    lm, li = test["ms2_mzs"].to_arrow(), test["ms2_normalized_intensities"].to_arrow()
    lm = lm.combine_chunks() if hasattr(lm, "combine_chunks") else lm
    li = li.combine_chunks() if hasattr(li, "combine_chunks") else li
    off = lm.offsets.to_numpy()
    fm = lm.values.to_numpy(zero_copy_only=False)[off[0]:off[-1]]
    oi = li.offsets.to_numpy()
    fi = li.values.to_numpy(zero_copy_only=False)[oi[0]:oi[-1]]
    pmz, pit, _ = topk_peaks(off - off[0], fm, fi, prec)

    # spectrum tower only; molecule embeddings are pre-computed
    spec = build(args.model).spec.to(dev).eval()
    spec.load_state_dict(torch.load(HERE / f"spec_{args.model}.pt", map_location=dev))
    T = lambda a, dt=None: torch.from_numpy(np.ascontiguousarray(a if dt is None else a.astype(dt))).to(dev)  # noqa: E731
    with torch.no_grad():
        e = F.normalize(spec(T(pmz), T(pit, np.float32), T(adduct), T(prec, np.float32),
                             T(ce_mean(test["collision_energy_ev"].to_list())),
                             torch.ones(len(test), dtype=torch.bool, device=dev)), dim=-1)

    st = pl.read_parquet(HERE / "structures.parquet")
    smiles = np.array(st["smiles"].to_list(), dtype=object)
    mass = st["mass"].to_numpy()
    order = np.argsort(mass)
    sm = mass[order]
    mol_emb = torch.from_numpy(np.load(HERE / f"mol_emb_{args.model}.npy")).to(dev)
    if dev == "cpu":
        mol_emb = mol_emb.float()

    M_all = neutral_mass(prec, adduct)
    rows, score_rows = [], []
    groups = test.with_row_index("i").group_by("molecule_id", maintain_order=True).agg("i")
    for mid, idx in groups.iter_rows():
        idx = np.asarray(idx)
        q = F.normalize(e[idx].mean(0), dim=0)
        M = float(np.median(M_all[idx]))
        chosen, seen = [], set()
        for ppm in TIERS_PPM:  # rank inside the tightest window first, widen only to fill 25
            lo, hi = np.searchsorted(sm, M * (1 - ppm * 1e-6)), np.searchsorted(sm, M * (1 + ppm * 1e-6))
            c = np.array([x for x in order[lo:hi] if x not in seen], dtype=np.int64)
            if len(c):
                s = (mol_emb[torch.from_numpy(c).to(dev)].to(q.dtype) @ q).cpu().numpy()
                for j in np.argsort(-s):
                    chosen.append((int(c[j]), float(s[j]), ppm)); seen.add(int(c[j]))
            if len(chosen) >= 100:
                break
        if len(chosen) < 25:  # nearest masses as last-resort filler, never leave a row empty
            j = np.searchsorted(sm, M)
            for x in order[max(0, j - 30):j + 30]:
                if int(x) not in seen and len(chosen) < 25:
                    chosen.append((int(x), -1.0, 999)); seen.add(int(x))
        rows.append((mid, ";".join(smiles[[c for c, _, _ in chosen[:25]]])))
        score_rows += [(mid, r + 1, smiles[c], s, p) for r, (c, s, p) in enumerate(chosen[:100])]

    pl.DataFrame(rows, schema=["molecule_id", "smiles"], orient="row").write_csv(args.out)
    pl.DataFrame(score_rows, schema=["molecule_id", "rank", "smiles", "cosine", "ppm_tier"], orient="row") \
        .write_parquet(f"contrastive_scores_{args.model}.parquet")
    print(f"wrote {args.out}: {len(rows)} molecules, {len(test)} spectra, {time.time()-t0:.1f}s on {dev}")


if __name__ == "__main__":
    main()
