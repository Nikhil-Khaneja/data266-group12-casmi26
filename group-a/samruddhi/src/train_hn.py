"""Model C: same two-tower MLP as Model A, trained with HARD NEGATIVES — for every molecule in the
batch, K random structures from the extended pool (train + COCONUT) within 10 ppm of its mass
(isomers / near-isobars). These are exactly the candidates it must separate at test time.

python train_hn.py [--epochs 25] [--k 8] [--full]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "member6_contrastive"))
from models import build  # noqa: E402
from train import Data, load, split  # noqa: E402

DEV = "cuda"
SEED = 0
PPM = 10.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    st, meta, fp, mz, it = load()
    pool = pl.read_parquet(HERE / "work" / "pool.parquet")
    pool_fp = torch.from_numpy(np.load(HERE / "work" / "pool_fp.npy")).to(DEV)
    pmass = pool["mass"].to_numpy()
    porder = np.argsort(pmass)
    psm = pmass[porder]
    D = Data(meta, fp, mz, it)

    np_mols, other = split(meta)
    val = np.concatenate([np_mols, other])
    mol = meta["mol_idx"].to_numpy().astype(np.int64)
    rows = np.arange(len(meta)) if args.full else np.where(~np.isin(mol, val))[0]
    rows = rows[np.argsort(mol[rows], kind="stable")]
    tmol, starts, counts = np.unique(mol[rows], return_index=True, return_counts=True)
    # isobar window of every training molecule in the extended pool (pool index == mol_idx for train)
    m = pmass[tmol]
    lo = np.searchsorted(psm, m * (1 - PPM * 1e-6))
    hi = np.searchsorted(psm, m * (1 + PPM * 1e-6))
    width = hi - lo
    print(f"train molecules {len(tmol)}; isobars per molecule median {np.median(width)-1:.0f}, "
          f"with >=1 isobar {(width > 1).mean():.2%}")

    model = build("a").to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    spe = len(tmol) // args.bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * spe, pct_start=0.05)
    tag = "model_c_full" if args.full else "model_c"
    t0, log = time.time(), []
    for ep in range(args.epochs):
        model.train()
        perm = rng.permutation(len(tmol))
        pick = rows[starts[perm] + (rng.random(len(perm)) * counts[perm]).astype(int)]
        tot = 0.0
        for b in range(spe):
            sl = perm[b * args.bs:(b + 1) * args.bs]
            sidx = torch.from_numpy(pick[b * args.bs:(b + 1) * args.bs].astype(np.int64)).to(DEV)
            midx = torch.from_numpy(tmol[sl]).to(DEV)
            # K hard negatives per molecule, sampled from its mass window; self / no-isobar -> masked
            hn = porder[np.minimum(lo[sl][:, None] + (rng.random((len(sl), args.k)) * width[sl][:, None]).astype(int),
                                   len(porder) - 1)]
            valid = torch.from_numpy((hn != tmol[sl][:, None]) & (width[sl][:, None] > 1)).to(DEV)
            hn = torch.from_numpy(hn.astype(np.int64)).to(DEV)
            with torch.autocast("cuda", torch.bfloat16):
                s = model.encode_spec(*D.spec(sidx, train=True)).float()
                mb = model.encode_mol(D.fp[midx]).float()
                mh = model.encode_mol(pool_fp[hn.reshape(-1)]).float().reshape(len(sl), args.k, -1)
            scale = model.logit_scale.exp().clamp(max=100)
            y = torch.arange(len(sl), device=DEV)
            lb = scale * s @ mb.T                                               # in-batch
            lh = scale * (s[:, None, :] * mh).sum(-1)                           # own hard negatives
            lh = lh.masked_fill(~valid, float("-inf"))
            loss = (F.cross_entropy(torch.cat([lb, lh], 1), y) + F.cross_entropy(lb.T, y)) / 2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            tot += loss.item()
        row = {"epoch": ep + 1, "loss": round(tot / spe, 4), "time": round(time.time() - t0)}
        print(json.dumps(row), flush=True)
        log.append(row)
    torch.save(model.state_dict(), HERE / "work" / f"{tag}.pt")
    (HERE / "work" / f"{tag}_log.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
