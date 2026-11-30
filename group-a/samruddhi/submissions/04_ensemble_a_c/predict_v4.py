"""Ensemble of Model A + Model C (hard negatives) + gated library search + COCONUT pool. Kaggle or local.

Needs two inputs: the competition data and the `casmi-contrastive-m6` dataset (Model A weights,
pre-computed molecule embeddings, structures). The reference library is built at run time from the
competition's train.parquet, reading only spectra of candidate structures.

score = cosine(spectrum emb, molecule emb) + LIB_W * max(0, library_cosine - LIB_TAU)
Validated on held-out enveda-np-examples molecules: MRR 0.61 -> 0.84 (with public spectra), 0.56 (without).
"""
import argparse
import glob
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

LIB_W, LIB_TAU = 4.0, 0.4
TOL_DA = 0.01
MAX_LIB_PER_CAND = 64
TIERS_PPM = [10, 20, 50]
HERE = Path(__file__).resolve().parent


def find(pattern, local):
    hits = glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)
    return Path(hits[0]) if hits else Path(local)


M6 = find("mol_emb_a.npy", HERE.parents[1] / "member6_contrastive" / "kaggle_dataset" / "mol_emb_a.npy").parent
sys.path.insert(0, str(M6))
from common import ADDUCT_ID, ADDUCTS, ce_mean, neutral_mass, topk_peaks  # noqa: E402
from models import build  # noqa: E402

POSITIVE = np.array([a.endswith("+") for a in ADDUCTS])


def peaks_of(tb):
    lm = tb.column("ms2_mzs").combine_chunks()
    li = tb.column("ms2_normalized_intensities").combine_chunks()
    off, oi = lm.offsets.to_numpy(), li.offsets.to_numpy()
    fm = lm.values.to_numpy(zero_copy_only=False)[off[0]:off[-1]]
    fi = li.values.to_numpy(zero_copy_only=False)[oi[0]:oi[-1]]
    prec = np.nan_to_num(tb.column("precursor_mz").to_numpy(zero_copy_only=False).astype(np.float64), nan=-1.0)
    return topk_peaks(off - off[0], fm, fi, prec), prec


def adduct_ids(adducts, modes=None):
    if modes is None:
        return np.array([ADDUCT_ID.get(a, -1) for a in adducts])
    return np.array([ADDUCT_ID.get(a, ADDUCT_ID["[M+H]+"] if m == "positive" else ADDUCT_ID["[M-H]-"])
                     for a, m in zip(adducts, modes)])


def build_library(train_path, keys, key_mass):
    """Read only spectra whose inchikey14 is a candidate. Returns {key: (mz, sqrt_int, is_positive)}."""
    pf = pq.ParquetFile(train_path)
    vs = pa.array(sorted(keys))
    cols = ["inchikey14", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    parts = []
    for g in range(pf.num_row_groups):
        mask = pc.is_in(pf.read_row_group(g, columns=["inchikey14"]).column("inchikey14"), value_set=vs)
        if not pc.any(mask).as_py():
            continue
        tb = pf.read_row_group(g, columns=cols).filter(mask)
        (pmz, pit, npk), prec = peaks_of(tb)
        ad = adduct_ids(tb.column("adduct").to_pylist())
        k = np.array(tb.column("inchikey14").to_pylist(), dtype=object)
        ok = (ad >= 0) & (npk >= 3) & (prec > 0)
        mass = np.array([key_mass[x] for x in k])
        M = neutral_mass(prec, np.maximum(ad, 0))
        ok &= np.abs(M - mass) / mass * 1e6 <= 20
        parts.append((k[ok], pmz[ok], pit[ok], POSITIVE[ad[ok]]))
    k = np.concatenate([p[0] for p in parts]); mz = np.concatenate([p[1] for p in parts])
    it = np.concatenate([p[2] for p in parts]); pos = np.concatenate([p[3] for p in parts])
    o = np.argsort(k, kind="stable")
    k, mz, it, pos = k[o], mz[o], it[o], pos[o]
    uk, st, ct = np.unique(k, return_index=True, return_counts=True)
    lib = {}
    for key, s, c in zip(uk, st, ct):
        c = min(c, MAX_LIB_PER_CAND)
        lib[key] = (mz[s:s + c], np.sqrt(it[s:s + c].astype(np.float32)), pos[s:s + c])
    return lib, len(k)


def lib_score(qmz, qw, qpos, entry, dev):
    """Mean over query spectra of the best same-polarity matched-peak cosine (0.01 Da)."""
    lmz, lw, lpos = entry
    lmz, lw = torch.from_numpy(lmz).to(dev), torch.from_numpy(lw).to(dev)
    qn = qw / qw.norm(dim=1, keepdim=True).clamp(min=1e-9)
    ln = lw / lw.norm(dim=1, keepdim=True).clamp(min=1e-9)
    d = (qmz[:, None, :, None] - lmz[None, :, None, :]).abs()
    ok = (d < TOL_DA) & (qmz[:, None, :, None] > 0) & (lmz[None, :, None, :] > 0)
    cos = (qn[:, None, :, None] * ln[None, :, None, :] * ok).amax(-1).sum(-1)       # Q,L
    same = torch.from_numpy(qpos[:, None] == lpos[None, :]).to(dev)
    best = torch.where(same, cos, torch.full_like(cos, -1)).amax(1)
    best = best[best >= 0]
    return float(best.mean()) if len(best) else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--test", default=None)
    args = ap.parse_args()
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data_dir = Path(args.test).parent if args.test else find("train.parquet", HERE.parents[1] / "Data" / "train.parquet").parent

    test = pl.read_parquet(data_dir / "test.parquet")
    adduct = adduct_ids(test["adduct"].to_list(), test["ionization_mode"].to_list())
    tb = test.select("ms2_mzs", "ms2_normalized_intensities", "precursor_mz").to_arrow()
    (pmz, pit, _), prec = peaks_of(tb)

    spec = build("a").spec.to(dev).eval()
    spec.load_state_dict(torch.load(M6 / "spec_a.pt", map_location=dev))
    T = lambda a, dt=None: torch.from_numpy(np.ascontiguousarray(a if dt is None else a.astype(dt))).to(dev)  # noqa: E731
    with torch.no_grad():
        e = F.normalize(spec(T(pmz), T(pit, np.float32), T(adduct), T(prec, np.float32),
                             T(ce_mean(test["collision_energy_ev"].to_list())),
                             torch.ones(len(test), dtype=torch.bool, device=dev)), dim=-1)
    qmz_all, qw_all = T(pmz), T(np.sqrt(pit.astype(np.float32)))

    st = pl.read_parquet(M6 / "structures.parquet")
    smiles = np.array(st["smiles"].to_list(), dtype=object)
    keys = np.array(st["inchikey14"].to_list(), dtype=object)
    mass = st["mass"].to_numpy()
    order = np.argsort(mass)
    sm = mass[order]
    mol_emb = torch.from_numpy(np.load(M6 / "mol_emb_a.npy")).to(dev)
    # extended pool: COCONUT structures, int8 embeddings with per-row scale (dequantised once at load)
    CO = find("coconut_structures.parquet", HERE.parent / "kaggle_dataset" / "coconut_structures.parquet").parent
    co = pl.read_parquet(CO / "coconut_structures.parquet")
    q8 = torch.from_numpy(np.load(CO / "coconut_emb_a_int8.npy")).to(dev)
    sc = torch.from_numpy(np.load(CO / "coconut_emb_a_scale.npy")).to(dev).float()
    co_emb = torch.cat([F.normalize(q8[i:i + 65536].float() * sc[i:i + 65536, None], dim=-1)
                        for i in range(0, len(q8), 65536)])
    del q8
    mol_emb = torch.cat([mol_emb.float(), co_emb]) if dev == "cpu" else torch.cat([mol_emb, co_emb.half()])
    smiles = np.concatenate([smiles, np.array(co["smiles"].to_list(), dtype=object)])
    keys = np.concatenate([keys, np.array(co["inchikey14"].to_list(), dtype=object)])
    mass = np.concatenate([mass, co["mass"].to_numpy()])
    order = np.argsort(mass)
    sm = mass[order]
    # Model C: spectrum tower + int8 embeddings of the same pool order (train structures, then COCONUT)
    spec_c = build("a").spec.to(dev).eval()
    spec_c.load_state_dict(torch.load(HERE / "spec_c.pt", map_location=dev))
    with torch.no_grad():
        e_c = F.normalize(spec_c(T(pmz), T(pit, np.float32), T(adduct), T(prec, np.float32),
                                 T(ce_mean(test["collision_energy_ev"].to_list())),
                                 torch.ones(len(test), dtype=torch.bool, device=dev)), dim=-1)
    q8 = torch.from_numpy(np.load(HERE / "pool_emb_c_int8.npy")).to(dev)
    sc = torch.from_numpy(np.load(HERE / "pool_emb_c_scale.npy")).to(dev).float()
    emb_c = torch.cat([F.normalize(q8[i:i + 65536].float() * sc[i:i + 65536, None], dim=-1)
                       for i in range(0, len(q8), 65536)])
    del q8
    emb_c = emb_c if dev == "cpu" else emb_c.half()
    assert len(emb_c) == len(mol_emb) == len(keys)

    # 1) candidates per molecule
    M_all = neutral_mass(prec, adduct)
    groups = test.with_row_index("i").group_by("molecule_id", maintain_order=True).agg("i")
    cand = {}
    for mid, idx in groups.iter_rows():
        M = float(np.median(M_all[np.asarray(idx)]))
        tiers, seen = [], set()
        for ppm in TIERS_PPM:
            c = [int(x) for x in order[np.searchsorted(sm, M * (1 - ppm * 1e-6)):np.searchsorted(sm, M * (1 + ppm * 1e-6))]
                 if int(x) not in seen]
            seen.update(c)
            tiers.append(c)
            if len(seen) >= 100:
                break
        if len(seen) < 25:
            j = np.searchsorted(sm, M)
            tiers.append([int(x) for x in order[max(0, j - 30):j + 30] if int(x) not in seen])
        cand[mid] = (np.asarray(idx), tiers)
    t_cand = time.time() - t0

    # 2) library spectra for the tight-window candidates only
    tight = {keys[c] for _, tiers in cand.values() for c in tiers[0]}
    lib, n_lib = build_library(data_dir / "train.parquet", tight, dict(zip(keys, mass)))
    t_lib = time.time() - t0

    # 3) score
    rows, score_rows = [], []
    for mid, (idx, tiers) in cand.items():
        q = F.normalize(e[idx].mean(0), dim=0)
        q_c = F.normalize(e_c[idx].mean(0), dim=0)
        qmz, qw = qmz_all[idx], qw_all[idx]
        qpos = POSITIVE[adduct[idx]]
        chosen = []
        for ti, c in enumerate(tiers):
            if not c:
                continue
            c = np.asarray(c)
            ci = torch.from_numpy(c).to(dev)
            s_emb = 0.5 * ((mol_emb[ci].to(q.dtype) @ q).float() + (emb_c[ci].to(q_c.dtype) @ q_c).float()).cpu().numpy()
            s_lib = np.array([lib_score(qmz, qw, qpos, lib[keys[x]], dev) if ti == 0 and keys[x] in lib else 0.0
                              for x in c])
            tot = s_emb + LIB_W * np.maximum(0, s_lib - LIB_TAU)
            chosen += [(int(c[j]), float(tot[j]), float(s_emb[j]), float(s_lib[j]), ti) for j in np.argsort(-tot)]
        rows.append((mid, ";".join(smiles[[x[0] for x in chosen[:25]]])))
        score_rows += [(mid, r + 1, smiles[x[0]], x[1], x[2], x[3], x[4]) for r, x in enumerate(chosen[:100])]

    pl.DataFrame(rows, schema=["molecule_id", "smiles"], orient="row").write_csv(args.out)
    pl.DataFrame(score_rows, schema=["molecule_id", "rank", "smiles", "score", "cos_emb", "cos_lib", "tier"],
                 orient="row").write_parquet("m6_v4_scores.parquet")
    print(f"wrote {args.out}: {len(rows)} molecules | candidates {t_cand:.1f}s, library {n_lib} spectra "
          f"{t_lib - t_cand:.1f}s, total {time.time()-t0:.1f}s on {dev}")


if __name__ == "__main__":
    main()
