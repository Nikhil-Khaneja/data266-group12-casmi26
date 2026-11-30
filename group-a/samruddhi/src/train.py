"""Train a two-tower contrastive model and evaluate MRR@25 on held-out molecules.

python train.py --model a [--epochs 60] [--full]   (--full: train on all molecules, no validation)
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

sys.path.insert(0, str(Path(__file__).parent))
from common import MASS_PPM_TOL, neutral_mass  # noqa: E402
from models import build  # noqa: E402

WORK = Path(__file__).parent / "work"
DEV = "cuda"
VAL_LIBS = ["gnps", "riken", "msdial", "massbank", "mona", "spectraverse"]
N_VAL_OTHER = 2000
SEED = 0


def load():
    st = pl.read_parquet(WORK / "structures.parquet")
    meta = pl.read_parquet(WORK / "spec_meta.parquet")
    fp = np.load(WORK / "fp.npy")
    mz = np.load(WORK / "spec_mz.npy", mmap_mode="r")
    it = np.load(WORK / "spec_int.npy", mmap_mode="r")
    return st, meta, fp, mz, it


def split(meta):
    """Hold out molecules: all 250 enveda-np-examples (closest to test) + 2000 random NP-library molecules."""
    rng = np.random.default_rng(SEED)
    np_mols = meta.filter(pl.col("lib") == "enveda-np-examples")["mol_idx"].unique().to_numpy()
    other = meta.filter(pl.col("lib").is_in(VAL_LIBS) & ~pl.col("mol_idx").is_in(np_mols))["mol_idx"].unique().to_numpy()
    other = rng.choice(np.sort(other), N_VAL_OTHER, replace=False)
    return np_mols, other


def val_queries(meta, np_mols, other):
    """Each query = one molecule with its list of spectra (np-examples: only timsTOF test-like spectra)."""
    m = meta.with_row_index("row")
    q_np = m.filter(pl.col("mol_idx").is_in(np_mols) & (pl.col("lib") == "enveda-np-examples"))
    q_ot = m.filter(pl.col("mol_idx").is_in(other))
    q = pl.concat([q_np.with_columns(pl.lit("np").alias("grp")), q_ot.with_columns(pl.lit("other").alias("grp"))])
    q = q.with_columns(pl.int_range(pl.len()).shuffle(SEED).over("mol_idx").alias("r")).filter(pl.col("r") < 16)
    return q.group_by("mol_idx", "grp", maintain_order=True).agg(pl.col("row"))


class Data:
    def __init__(self, meta, fp, mz, it):
        self.mz = torch.from_numpy(np.ascontiguousarray(mz)).to(DEV)
        self.it = torch.from_numpy(np.ascontiguousarray(it)).to(DEV)
        self.adduct = torch.from_numpy(meta["adduct_id"].to_numpy()).to(DEV)
        self.prec = torch.from_numpy(meta["precursor_mz"].to_numpy().astype(np.float32)).to(DEV)
        self.ce = torch.from_numpy(meta["ce"].to_numpy().astype(np.float32)).to(DEV)
        self.tims = torch.from_numpy(meta["is_tims"].to_numpy()).to(DEV)
        self.fp = torch.from_numpy(fp).to(DEV)

    def spec(self, idx, train=False):
        mz, it = self.mz[idx], self.it[idx]
        if train:  # augmentation: randomly drop 10% of peaks, jitter intensities
            keep = torch.rand_like(mz) > 0.1
            mz = mz * keep
            it = (it.float() * keep * (1 + 0.1 * torch.randn_like(mz))).clamp(min=0)
        return mz, it, self.adduct[idx], self.prec[idx], self.ce[idx], self.tims[idx]


@torch.no_grad()
def encode_all_mols(model, D, bs=8192):
    model.eval()
    out = []
    for i in range(0, D.fp.shape[0], bs):
        with torch.autocast("cuda", torch.bfloat16):
            out.append(model.encode_mol(D.fp[i:i + bs]).float().half())
    return torch.cat(out)


@torch.no_grad()
def evaluate(model, D, queries, st_mass, meta_np):
    model.eval()
    mol_emb = encode_all_mols(model, D)
    order = np.argsort(st_mass)
    sm = st_mass[order]
    res = {"np": [], "other": []}
    pool_sizes, hits = [], []
    for mol, grp, rows in queries.iter_rows():
        rows = np.asarray(rows)
        idx = torch.from_numpy(rows).to(DEV)
        with torch.autocast("cuda", torch.bfloat16):
            e = model.encode_spec(*D.spec(idx)).float()
        q = F.normalize(e.mean(0), dim=0)
        M = np.median(neutral_mass(meta_np["precursor_mz"][rows], meta_np["adduct_id"][rows]))
        tol = M * MASS_PPM_TOL * 1e-6
        lo, hi = np.searchsorted(sm, M - tol), np.searchsorted(sm, M + tol)
        cands = order[lo:hi]
        pool_sizes.append(len(cands))
        if mol not in set(cands.tolist()):
            res[grp].append(0.0); hits.append(0)
            continue
        hits.append(1)
        s = (mol_emb[torch.from_numpy(cands).to(DEV)].float() @ q).cpu().numpy()
        rank = 1 + int((s > s[cands == mol][0]).sum())
        res[grp].append(1.0 / rank if rank <= 25 else 0.0)
    # random-ranking reference
    rand = np.mean([np.sum(1 / np.arange(1, min(n, 25) + 1)) / n if n else 0 for n in pool_sizes])
    return {"mrr_np": float(np.mean(res["np"])), "mrr_other": float(np.mean(res["other"])),
            "mrr_all": float(np.mean(res["np"] + res["other"])), "pool_hit": float(np.mean(hits)),
            "pool_median": float(np.median(pool_sizes)), "mrr_random": float(rand)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="a")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    st, meta, fp, mz, it = load()
    st_mass = st["mass"].to_numpy()
    np_mols, other = split(meta)
    val_mols = np.concatenate([np_mols, other])
    queries = val_queries(meta, np_mols, other)
    print(f"val: {len(np_mols)} np-example + {len(other)} other molecules, {len(queries)} queries")

    D = Data(meta, fp, mz, it)
    meta_np = {"precursor_mz": meta["precursor_mz"].to_numpy(), "adduct_id": meta["adduct_id"].to_numpy()}

    mol = meta["mol_idx"].to_numpy().astype(np.int64)
    train_rows = np.arange(len(meta)) if args.full else np.where(~np.isin(mol, val_mols))[0]
    train_rows = train_rows[np.argsort(mol[train_rows], kind="stable")]
    tmol, starts, counts = np.unique(mol[train_rows], return_index=True, return_counts=True)
    print(f"train: {len(train_rows)} spectra, {len(tmol)} molecules")

    model = build(args.model).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = len(tmol) // args.bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * steps_per_epoch, pct_start=0.05)
    log, best = [], -1
    tag = f"model_{args.model}{'_full' if args.full else ''}"
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        perm = rng.permutation(len(tmol))
        pick = train_rows[starts[perm] + (rng.random(len(perm)) * counts[perm]).astype(int)]
        tot = 0.0
        for b in range(steps_per_epoch):
            sl = slice(b * args.bs, (b + 1) * args.bs)
            sidx = torch.from_numpy(pick[sl].astype(np.int64)).to(DEV)
            midx = torch.from_numpy(tmol[perm[sl]]).to(DEV)
            with torch.autocast("cuda", torch.bfloat16):
                s = model.encode_spec(*D.spec(sidx, train=True))
                m = model.encode_mol(D.fp[midx])
                logits = model.logit_scale.exp().clamp(max=100) * s.float() @ m.float().T
                y = torch.arange(len(sidx), device=DEV)
                loss = (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            tot += loss.item()
        row = {"epoch": ep + 1, "loss": tot / steps_per_epoch, "time": round(time.time() - t0)}
        if not args.full and ((ep + 1) % 5 == 0 or ep + 1 == args.epochs):
            row.update(evaluate(model, D, queries, st_mass, meta_np))
            if row["mrr_np"] + row["mrr_all"] > best:
                best = row["mrr_np"] + row["mrr_all"]
                torch.save(model.state_dict(), WORK / f"{tag}.pt")
        print(json.dumps(row), flush=True)
        log.append(row)
    if args.full:
        torch.save(model.state_dict(), WORK / f"{tag}.pt")
    (WORK / f"{tag}_log.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
