"""Build STAND-IN inputs to test the NK-03 notebook before GPU_DEV's real weights and COCONUT pool arrive. Not for scoring.

    uv run --with-requirements members/nikhil/requirements.txt python -I members/nikhil/kaggle/nk03_tools/make_standin.py \
        data/raw/train.parquet data/derived/exclusion_rows.parquet <outdir> [--corrupt-keys]

<outdir>/input/ holds symlinks to train/test.parquet, casmi26-nk03-weights/ (3 stand-in models + nk03_config.json) and
casmi26-external-pool/ (coconut_pool.parquet with the real column layout + SOURCES.json). Stand-in pool = 15,000 copies of
train structures (collision test: train must win), 3,000 tautomer twins of train structures (must be dropped), and about
40,000 same-formula isomers made by swapping two atoms (decoys in the same mass windows). --corrupt-keys alters 3% of the
stored tautomer keys to test the key-check failure path. Everything here is derived from competition data: keep it local.
"""
import json
import os
import random
import shutil
import sys

import numpy as np
import polars as pl
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path[:0] = [os.path.join(ROOT, "members", "nikhil"), os.path.join(ROOT, "shared")]
from candidates import formula_mass, load_pool  # noqa: E402
from features2 import ADDUCTS10, FP_BITS  # noqa: E402
import torch.nn as nn  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import inchi  # noqa: E402
from rdkit.Chem.MolStandardize import rdMolStandardize  # noqa: E402
from rdkit.Chem.rdMolDescriptors import CalcMolFormula  # noqa: E402

RDLogger.DisableLog("rdApp.*")


def make_net(width, depth, n_in=1000 + 1 + len(ADDUCTS10) + 3):  # same layout as nk02.py make_net on gpu-dev
    layers, d = [], n_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.ReLU(), nn.Dropout(0.2)]
        d = width
    return nn.Sequential(*layers, nn.Linear(d, FP_BITS))


train_p, excl_p, outdir = sys.argv[1:4]
corrupt = "--corrupt-keys" in sys.argv
rng = random.Random(0)
te = rdMolStandardize.TautomerEnumerator()
inp = os.path.join(outdir, "input")
shutil.rmtree(inp, ignore_errors=True)
os.makedirs(os.path.join(inp, "casmi26-nk03-weights"))
os.makedirs(os.path.join(inp, "casmi26-external-pool"))
for n in ("train.parquet", "test.parquet"):
    os.symlink(os.path.abspath(os.path.join(ROOT, "data", "raw", n)), os.path.join(inp, n))

# ---- stand-in weights (width 1024, the NK-02 layout; the real ones are 2048 wide via nk03_config.json)
wd = os.path.join(inp, "casmi26-nk03-weights")
outs = os.path.join(ROOT, "members", "nikhil", "outputs")
torch.manual_seed(44)
src = [os.path.join(outs, "NK-01h", "model.pt"), os.path.join(outs, "NK-02a", "model.pt")]
for name, path in zip(("model_s42.pt", "model_s43.pt"), src):
    shutil.copy(path, os.path.join(wd, name))
torch.save(make_net(1024, 3).state_dict(), os.path.join(wd, "model_s44.pt"))
json.dump({"exp": "NK-03 STAND-IN", "width": 1024, "depth": 3, "n_in": 1000 + 1 + len(ADDUCTS10) + 3, "fp_bits": FP_BITS,
           "adducts": ADDUCTS10, "models": ["model_s42.pt", "model_s43.pt", "model_s44.pt"], "w_with_external_pool": 0.4,
           "w_train_only": 0.2, "rdkit_features": "2026.9.2", "rdkit_pool_keys": "2026.03.3"},
          open(os.path.join(wd, "nk03_config.json"), "w"), indent=1)

# ---- stand-in pool
pool = load_pool(train_p, excl_p)
keys, smi = pool["inchikey14"].to_list(), pool["smiles"].to_list()
rows = []


def add(smiles, key=None):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return
    f = CalcMolFormula(m)
    mass = formula_mass(f)
    if mass is None:
        return
    k = key or inchi.MolToInchiKey(m).split("-")[0]
    t = inchi.MolToInchiKey(te.Canonicalize(m)).split("-")[0]
    rows.append((k, t, Chem.MolToSmiles(m), mass, f, Chem.GetFormalCharge(m) != 0))


idx = rng.sample(range(len(keys)), 15000)
for i in idx:  # collisions with train
    add(smi[i], keys[i])
twins = 0
for i in rng.sample(range(len(keys)), 40000):  # tautomer twins: other tautomer SMILES, new plain key, same tautomer key
    if twins >= 3000:
        break
    m = Chem.MolFromSmiles(smi[i])
    if m is None:
        continue
    alts = [Chem.MolToSmiles(x) for x in te.Enumerate(m)]
    alts = [a for a in alts if a != Chem.MolToSmiles(m)]
    if alts:
        s = alts[0]
        k = inchi.MolToInchiKey(Chem.MolFromSmiles(s)).split("-")[0]
        if k != keys[i]:
            add(s, k)
            twins += 1
iso = 0
for i in rng.sample(range(len(keys)), len(keys)):  # same-formula isomers by swapping two atoms
    if iso >= 40000:
        break
    m = Chem.RWMol(Chem.MolFromSmiles(smi[i]))
    heavy = [a.GetIdx() for a in m.GetAtoms()]
    if len(heavy) < 6:
        continue
    a, b = rng.sample(heavy, 2)
    za, zb = m.GetAtomWithIdx(a).GetAtomicNum(), m.GetAtomWithIdx(b).GetAtomicNum()
    if za == zb:
        continue
    m.GetAtomWithIdx(a).SetAtomicNum(zb), m.GetAtomWithIdx(b).SetAtomicNum(za)
    try:
        Chem.SanitizeMol(m)
        add(Chem.MolToSmiles(m))
        iso += 1
    except Exception:
        pass
df = pl.DataFrame({"inchikey14": [r[0] for r in rows], "tkey": [r[1] for r in rows], "smiles": [r[2] for r in rows],
                   "mass": [r[3] for r in rows], "formula": [r[4] for r in rows], "charged": [r[5] for r in rows],
                   "source": np.ones(len(rows), dtype=np.uint8)}).unique(subset="inchikey14", keep="first").sort(["mass", "inchikey14"])
if corrupt:
    bad = set(rng.sample(range(df.height), int(0.03 * df.height)))
    df = df.with_columns(pl.Series("tkey", [("ZZ" + t[2:] if i in bad else t) for i, t in enumerate(df["tkey"].to_list())]))
df.write_parquet(os.path.join(inp, "casmi26-external-pool", "coconut_pool.parquet"), compression="zstd")
json.dump({"coconut": {"rdkit": "2026.03.3 (STAND-IN: actually the local RDKit)", "stand_in": True}},
          open(os.path.join(inp, "casmi26-external-pool", "SOURCES.json"), "w"))
print("stand-in pool: %d rows (collisions %d, twins %d, isomers %d), corrupt keys: %s; inputs in %s" % (
    df.height, len(idx), twins, iso, corrupt, inp))
