"""Extended candidate pool = training structures (same order/indices as Model A) + COCONUT structures
not already among them. Salts stripped (largest fragment), charges neutralised, deduplicated by InChIKey14.

Outputs (work/): pool.parquet (inchikey14, smiles, mass, source), pool_fp.npy (packed 2048-bit Morgan r2).
"""
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
M6W = HERE.parent / "member6_contrastive" / "work"
OUT = HERE / "work"
OUT.mkdir(exist_ok=True)
COCONUT = HERE / "external" / "coconut" / "coconut_csv_lite-11-2026.csv"
NBITS = 2048


def process(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdFingerprintGenerator
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=NBITS)
    chooser, uncharger = rdMolStandardize.LargestFragmentChooser(), rdMolStandardize.Uncharger()
    out = []
    for s in smiles:
        try:
            m = Chem.MolFromSmiles(s)
            if m is None:
                continue
            m = uncharger.uncharge(chooser.choose(m))
            mass = Descriptors.ExactMolWt(m)
            if not 150 <= mass <= 1200:
                continue
            key = Chem.MolToInchiKey(m)[:14]
            if not key:
                continue
            fp = np.packbits(gen.GetFingerprintAsNumPy(m).astype(np.uint8))
            out.append((key, Chem.MolToSmiles(m), mass, fp))
        except Exception:
            continue
    return out


def main():
    t0 = time.time()
    train = pl.read_parquet(M6W / "structures.parquet").select("inchikey14", "smiles", "mass")
    train_fp = np.load(M6W / "fp.npy")
    co = pl.read_csv(COCONUT, columns=["canonical_smiles"], infer_schema=False)["canonical_smiles"].drop_nulls().to_list()
    print(f"COCONUT rows {len(co)}", flush=True)
    chunks = [co[i:i + 4000] for i in range(0, len(co), 4000)]
    with Pool(16) as p:
        res = [r for part in p.imap(process, chunks, chunksize=2) for r in part]
    print(f"parsed {len(res)} in {time.time()-t0:.0f}s", flush=True)
    pl.DataFrame({"inchikey14": sorted({r[0] for r in res})}).write_parquet(OUT / "coconut_keys.parquet")
    seen = set(train["inchikey14"].to_list())
    keys, smi, mass, fps = [], [], [], []
    for k, s, m, f in res:
        if k in seen:
            continue
        seen.add(k)
        keys.append(k); smi.append(s); mass.append(m); fps.append(f)
    new = pl.DataFrame({"inchikey14": keys, "smiles": smi, "mass": mass})
    pool = pl.concat([train.with_columns(pl.lit("train").alias("source")),
                      new.with_columns(pl.lit("coconut").alias("source"))])
    fp = np.concatenate([train_fp, np.stack(fps)]) if fps else train_fp
    pool.write_parquet(OUT / "pool.parquet")
    np.save(OUT / "pool_fp.npy", fp)
    print(f"pool: {len(train)} train + {len(new)} new COCONUT = {len(pool)} structures, {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
