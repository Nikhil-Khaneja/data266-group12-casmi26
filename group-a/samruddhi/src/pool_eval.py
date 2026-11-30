"""Validate the extended pool (train + COCONUT) on the 250 held-out enveda-np-examples molecules.

class1: true structure has public spectra (other libraries) -> in pool, library match available.
class2: no public spectra -> library spectra of the true structure removed; the structure is reachable
        only if it is in COCONUT (train-only pool would never contain it).
Score: cosine(emb) + W * max(0, lib - TAU), Model A validation checkpoint.
"""
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "member6_contrastive"))
sys.path.insert(0, str(HERE))
from common import MASS_PPM_TOL, neutral_mass  # noqa: E402
from fusion_eval import N_POS, lib_cosine  # noqa: E402
from models import build  # noqa: E402
from train import WORK, Data, load, split  # noqa: E402

DEV = "cuda"
W, TAU = 4.0, 0.5


def main():
    st, meta, fp, mz, it = load()
    pool = pl.read_parquet(HERE / "work" / "pool.parquet")
    pool_fp = torch.from_numpy(np.load(HERE / "work" / "pool_fp.npy")).to(DEV)
    co_keys = set(pl.read_parquet(HERE / "work" / "coconut_keys.parquet")["inchikey14"].to_list())
    n_train = len(st)
    np_mols, _ = split(meta)
    D = Data(meta, fp, mz, it)
    model = build("a").to(DEV)
    ckpts = [Path(a) for a in sys.argv[1:]] or [WORK / "model_a.pt"]
    print("checkpoints:", [c.name for c in ckpts])
    models, embs = [], []
    for c in ckpts:
        mdl = build("a").to(DEV)
        mdl.load_state_dict(torch.load(c))
        mdl.eval()
        models.append(mdl)
        with torch.no_grad():
            embs.append(torch.cat([mdl.encode_mol(pool_fp[i:i + 8192]).half() for i in range(0, len(pool_fp), 8192)]).float())

    mol = meta["mol_idx"].to_numpy().astype(np.int64)
    lib = meta["lib"].to_numpy()
    adduct = meta["adduct_id"].to_numpy()
    prec = meta["precursor_mz"].to_numpy()
    lib_rows = np.where(lib != "enveda-np-examples")[0]
    lib_rows = lib_rows[np.argsort(mol[lib_rows], kind="stable")]
    lmol, lstart, lcount = np.unique(mol[lib_rows], return_index=True, return_counts=True)
    lpos = {m: (s, c) for m, s, c in zip(lmol, lstart, lcount)}

    pmass = pool["mass"].to_numpy()
    pkeys = pool["inchikey14"].to_list()
    out = {}
    recs = []
    for name, limit in (("train+COCONUT pool", len(pool)),):
        order = np.argsort(pmass[:limit])
        sm = pmass[:limit][order]
        r1, r2, sizes, cover = [], [], [], 0
        qdf = meta.with_row_index("row").filter(pl.col("mol_idx").is_in(np_mols) & (pl.col("lib") == "enveda-np-examples"))
        for true_mol, rows in qdf.group_by("mol_idx", maintain_order=True).agg("row").iter_rows():
            rows = np.asarray(rows)
            idx = torch.from_numpy(rows).to(DEV)
            qs = []
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                for mdl in models:
                    qs.append(F.normalize(mdl.encode_spec(*D.spec(idx)).float().mean(0), dim=0))
            M = np.median(neutral_mass(prec[rows], adduct[rows]))
            tol = M * MASS_PPM_TOL * 1e-6
            cands = order[np.searchsorted(sm, M - tol):np.searchsorted(sm, M + tol)]
            sizes.append(len(cands))
            ci = torch.from_numpy(cands).to(DEV)
            s_emb = np.mean([(e_[ci] @ q_).cpu().numpy() for e_, q_ in zip(embs, qs)], axis=0)
            s_lib = np.zeros(len(cands))
            pos_q = adduct[rows][0] < N_POS
            for j, c in enumerate(cands):
                if c >= n_train or c not in lpos:
                    continue
                s, n = lpos[c]
                lr = lib_rows[s:s + n]
                lr = lr[(adduct[lr] < N_POS) == pos_q][:64]
                if len(lr):
                    li = torch.from_numpy(lr).to(DEV)
                    s_lib[j] = lib_cosine(D.mz[idx], D.it[idx].float().sqrt(), D.mz[li], D.it[li].float().sqrt()).amax(1).mean().item()
            hit = np.where(cands == true_mol)[0]
            t = int(hit[0]) if len(hit) else None

            def rr(sl):
                tot = s_emb + W * np.maximum(0, sl - TAU)
                r = 1 + int((tot > tot[t]).sum())
                return 1 / r if r <= 25 else 0.0
            r1.append(rr(s_lib) if t is not None else 0.0)
            # class 2: no reference spectra; reachable only through COCONUT in the extended pool
            reachable = t is not None and limit > n_train and pkeys[true_mol] in co_keys
            cover += reachable
            recs.append((s_emb, s_lib, t, reachable))
            if reachable:
                sl = s_lib.copy(); sl[t] = 0
                r2.append(rr(sl))
            else:
                r2.append(0.0)
        out[name] = (np.mean(r1), np.mean(r2), np.median(sizes), cover)
        print(f"{name:20s} class1 {np.mean(r1):.3f}  class2 {np.mean(r2):.3f}  "
              f"median pool {np.median(sizes):.0f}  class2-reachable {cover}/250", flush=True)
    grid(recs)




def grid(recs):
    def rr(s_emb, sl, t, w, tau):
        tot = s_emb + w * np.maximum(0, sl - tau)
        r = 1 + int((tot > tot[t]).sum())
        return 1 / r if r <= 25 else 0.0
    print("W    TAU   class1  class2  mean")
    for w in (2, 4, 8):
        for tau in (0.4, 0.5, 0.6, 0.7):
            c1 = np.mean([rr(a, b, t, w, tau) if t is not None else 0 for a, b, t, _ in recs])
            c2 = np.mean([rr(a, np.where(np.arange(len(b)) == t, 0, b), t, w, tau) if r else 0 for a, b, t, r in recs])
            print(f"{w:<4} {tau:<5} {c1:.3f}   {c2:.3f}   {(c1+c2)/2:.3f}")


if __name__ == "__main__":
    main()
