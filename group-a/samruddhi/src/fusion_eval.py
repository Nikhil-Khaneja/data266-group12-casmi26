"""Validate: contrastive score (Model A) + spectral library search fusion.

Class-1 simulation: queries are the 250 enveda-np-examples molecules (timsTOF, test-like). Their
np-examples spectra are removed from the library, but the same compounds measured by OTHER libraries
stay (as for test molecules with public spectra). Model A checkpoint never trained on these molecules.
Class-2 simulation: same, but the true molecule's library spectra are removed too.
"""
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

M6 = Path(__file__).resolve().parents[1] / "member6_contrastive"
sys.path.insert(0, str(M6))
from common import MASS_PPM_TOL, neutral_mass  # noqa: E402
from models import build  # noqa: E402
from train import WORK, Data, encode_all_mols, load, split  # noqa: E402

DEV = "cuda"
TOL_DA = 0.01
N_POS = 6  # first 6 adducts in common.ADDUCTS are positive mode


def lib_cosine(qmz, qw, lmz, lw):
    """Matched-peak cosine between query spectra (Q,K) and library spectra (L,K), 0.01 Da tolerance.
    Weights are sqrt intensities; each query peak takes its best-matching library peak."""
    qn = qw / qw.norm(dim=1, keepdim=True).clamp(min=1e-9)
    ln = lw / lw.norm(dim=1, keepdim=True).clamp(min=1e-9)
    d = (qmz[:, None, :, None] - lmz[None, :, None, :]).abs()            # Q,L,K,K
    ok = (d < TOL_DA) & (qmz[:, None, :, None] > 0) & (lmz[None, :, None, :] > 0)
    prod = qn[:, None, :, None] * ln[None, :, None, :] * ok
    return prod.amax(-1).sum(-1)                                          # Q,L


def main():
    st, meta, fp, mz, it = load()
    st_mass = st["mass"].to_numpy()
    np_mols, _ = split(meta)
    D = Data(meta, fp, mz, it)
    model = build("a").to(DEV)
    model.load_state_dict(torch.load(WORK / "model_a.pt"))   # validation checkpoint (np molecules held out)
    model.eval()
    mol_emb = encode_all_mols(model, D).float()

    mol = meta["mol_idx"].to_numpy().astype(np.int64)
    lib = meta["lib"].to_numpy()
    adduct = meta["adduct_id"].to_numpy()
    prec = meta["precursor_mz"].to_numpy()
    # library = every spectrum not from enveda-np-examples, grouped by molecule
    lib_rows = np.where(lib != "enveda-np-examples")[0]
    lib_rows = lib_rows[np.argsort(mol[lib_rows], kind="stable")]
    lmol, lstart, lcount = np.unique(mol[lib_rows], return_index=True, return_counts=True)
    lpos = {m: (s, c) for m, s, c in zip(lmol, lstart, lcount)}

    order = np.argsort(st_mass)
    sm = st_mass[order]
    qdf = meta.with_row_index("row").filter(pl.col("mol_idx").is_in(np_mols) & (pl.col("lib") == "enveda-np-examples"))
    queries = qdf.group_by("mol_idx", maintain_order=True).agg("row").iter_rows()

    recs = []
    n_true_has_lib = 0
    for true_mol, rows in queries:
        rows = np.asarray(rows)
        idx = torch.from_numpy(rows).to(DEV)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            e = model.encode_spec(*D.spec(idx)).float()
        q = F.normalize(e.mean(0), dim=0)
        M = np.median(neutral_mass(prec[rows], adduct[rows]))
        tol = M * MASS_PPM_TOL * 1e-6
        cands = order[np.searchsorted(sm, M - tol):np.searchsorted(sm, M + tol)]
        if true_mol not in set(cands.tolist()):
            continue
        s_emb = (mol_emb[torch.from_numpy(cands).to(DEV)] @ q).cpu().numpy()
        # library score per candidate: mean over query spectra of best same-polarity library match
        pos_q = adduct[rows] < N_POS
        s_lib = np.zeros(len(cands))
        for j, c in enumerate(cands):
            if c not in lpos:
                continue
            s, n = lpos[c]
            lr = lib_rows[s:s + n]
            lr = lr[(adduct[lr] < N_POS) == pos_q[0]][:64]
            if len(lr) == 0:
                continue
            li = torch.from_numpy(lr).to(DEV)
            cos = lib_cosine(D.mz[idx], D.it[idx].float().sqrt(), D.mz[li], D.it[li].float().sqrt())
            s_lib[j] = cos.amax(1).mean().item()
        t = int(np.where(cands == true_mol)[0][0])
        n_true_has_lib += s_lib[t] > 0
        recs.append((s_emb, s_lib, t))
    np.save(Path(__file__).parent / "fusion_recs.npy", np.array(recs, dtype=object), allow_pickle=True)
    print(f"{len(recs)} queries in pool (of 250); true molecule has library spectra for {n_true_has_lib}")
    grid(recs)


def mrr(recs, w, tau, class2):
    out = []
    for s_emb, s_lib, t in recs:
        sl = s_lib.copy()
        if class2:
            sl[t] = 0.0
        tot = s_emb + w * np.maximum(0, sl - tau)
        r = 1 + int((tot > tot[t]).sum())
        out.append(1 / r if r <= 25 else 0)
    return np.sum(out) / 250


def grid(recs):
    print("tau   w     class1  class2  mean")
    for tau in (0.0, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9):
        for w in (1, 4, 1e6):
            c1, c2 = mrr(recs, w, tau, False), mrr(recs, w, tau, True)
            print(f"{tau:<5} {w:<5g} {c1:.3f}   {c2:.3f}   {(c1+c2)/2:.3f}")


if __name__ == "__main__":
    main()
