"""Preprocess train.parquet into compact arrays for contrastive training.

Outputs (in work/):
  structures.parquet  mol_idx, inchikey14, smiles, formula, mass   (one row per 2D structure)
  fp.npy              (n_mol, 256) uint8, packed 2048-bit Morgan r=2 fingerprints
  spec_mz.npy         (n_spec, 64) float32 top-64 peak m/z
  spec_int.npy        (n_spec, 64) float16 relative intensities
  spec_meta.parquet   mol_idx, adduct_id, precursor_mz, ce, is_tims, lib, npk
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).parent))
from common import ADDUCT_ID, ce_mean, neutral_mass, topk_peaks  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "Data" / "train.parquet"
WORK = Path(__file__).parent / "work"
WORK.mkdir(exist_ok=True)
NBITS = 2048
MAX_PPM = 20.0
MIN_PEAKS = 3
TIMS_LIBS = {"enveda-180", "enveda-np-examples"}


def mol_features(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=NBITS)
    fps = np.zeros((len(smiles), NBITS // 8), np.uint8)
    mass = np.full(len(smiles), np.nan)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        fps[i] = np.packbits(gen.GetFingerprintAsNumPy(m).astype(np.uint8))
        mass[i] = Descriptors.ExactMolWt(m)
    return fps, mass


def main():
    t0 = time.time()
    pf = pq.ParquetFile(TRAIN)
    cols = ["ingest_lib", "inchikey14", "normalized_smiles", "molecular_formula", "adduct",
            "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"]
    mzs, its, metas = [], [], []
    for g in range(pf.num_row_groups):
        tb = pf.read_row_group(g, columns=cols)
        adduct = np.array([ADDUCT_ID.get(a, -1) for a in tb.column("adduct").to_pylist()])
        prec = tb.column("precursor_mz").to_numpy(zero_copy_only=False).astype(np.float64)
        prec = np.nan_to_num(prec, nan=-1.0)
        lm = tb.column("ms2_mzs").combine_chunks()
        li = tb.column("ms2_normalized_intensities").combine_chunks()
        off = lm.offsets.to_numpy()
        fm = lm.values.to_numpy(zero_copy_only=False)[off[0]:off[-1]]
        fi = li.values.to_numpy(zero_copy_only=False)[li.offsets.to_numpy()[0]:li.offsets.to_numpy()[-1]]
        off = off - off[0]
        pmz, pit, npk = topk_peaks(off, fm, fi, prec)
        meta = pl.DataFrame({
            "inchikey14": tb.column("inchikey14").to_pylist(),
            "smiles": tb.column("normalized_smiles").to_pylist(),
            "formula": tb.column("molecular_formula").to_pylist(),
            "lib": tb.column("ingest_lib").to_pylist(),
            "adduct_id": adduct,
            "precursor_mz": prec,
            "ce": ce_mean(tb.column("collision_energy_ev").to_pylist()),
            "npk": npk,
        })
        keep = (adduct >= 0) & (prec > 0) & (npk >= MIN_PEAKS) & meta["inchikey14"].is_not_null().to_numpy()
        mzs.append(pmz[keep]); its.append(pit[keep]); metas.append(meta.filter(pl.Series(keep)))
        print(f"group {g+1}/{pf.num_row_groups}: kept {keep.sum()}/{len(keep)}  {time.time()-t0:.0f}s", flush=True)
        del tb, lm, li, fm, fi

    meta = pl.concat(metas)
    spec_mz = np.concatenate(mzs); del mzs
    spec_int = np.concatenate(its); del its

    # structures: one per inchikey14
    st = meta.group_by("inchikey14", maintain_order=True).agg(pl.first("smiles"), pl.first("formula"))
    print(f"{len(st)} structures; computing fingerprints...", flush=True)
    smiles = st["smiles"].to_list()
    chunks = [smiles[i:i + 5000] for i in range(0, len(smiles), 5000)]
    with Pool(16) as p:
        res = p.map(mol_features, chunks)
    fp = np.concatenate([r[0] for r in res])
    mass = np.concatenate([r[1] for r in res])
    st = st.with_columns(pl.Series("mass", mass))

    valid = np.isfinite(mass)
    st = st.filter(pl.Series(valid)).with_row_index("mol_idx")
    fp = fp[valid]

    meta = meta.join(st.select("inchikey14", "mol_idx", "mass"), on="inchikey14", how="left", maintain_order="left")
    # label-quality filter using our own adduct arithmetic
    M = neutral_mass(meta["precursor_mz"].to_numpy(), meta["adduct_id"].to_numpy())
    ppm = np.abs(M - meta["mass"].to_numpy()) / meta["mass"].to_numpy() * 1e6
    good = np.nan_to_num(ppm, nan=1e9) <= MAX_PPM
    print(f"ppm filter keeps {good.sum()}/{len(good)} spectra (median ppm {np.nanmedian(ppm):.2f})")
    meta = meta.filter(pl.Series(good)).with_columns(
        pl.col("lib").is_in(list(TIMS_LIBS)).alias("is_tims"))
    spec_mz, spec_int = spec_mz[good], spec_int[good]

    np.save(WORK / "fp.npy", fp)
    np.save(WORK / "spec_mz.npy", spec_mz)
    np.save(WORK / "spec_int.npy", spec_int)
    st.write_parquet(WORK / "structures.parquet")
    meta.select("mol_idx", "inchikey14", "adduct_id", "precursor_mz", "ce", "is_tims", "lib", "npk").write_parquet(
        WORK / "spec_meta.parquet")
    print(f"done: {len(meta)} spectra, {len(st)} structures, {meta['mol_idx'].n_unique()} with spectra, "
          f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
