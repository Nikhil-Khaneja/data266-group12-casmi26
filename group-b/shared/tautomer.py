"""Tautomer-canonical InChIKey14 (Kaggle's match key): RDKit TautomerEnumerator.Canonicalize -> InChIKey first block.

    from tautomer import tautomer_key_map
    key_map = tautomer_key_map(pool["inchikey14"].to_list(), pool["smiles"].to_list(), "data/derived/pool_tkeys.npz")
    mrr_at_25(preds, truths, key_map=key_map)      # shared/metric.py

Kaggle pins RDKit 2026.03.3; this machine runs the version in members/nikhil/requirements.txt (check they agree
before trusting the last digit). Cache = keys + tautomer keys only (no competition data beyond identifiers), git-ignored.
Structures whose canonicalization fails keep their plain key.
"""
import os
from multiprocessing import Pool

import numpy as np

_te = None


def _keys(chunk):
    global _te
    from rdkit import Chem, RDLogger
    from rdkit.Chem import inchi
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")
    _te = _te or rdMolStandardize.TautomerEnumerator()
    out = []
    for s in chunk:
        try:
            m = Chem.MolFromSmiles(s)
            out.append(inchi.MolToInchiKey(_te.Canonicalize(m)).split("-")[0])
        except Exception:
            out.append("")
    return out


def tautomer_key_map(keys, smiles, cache=None, workers=8):
    """dict plain inchikey14 -> tautomer-canonical inchikey14 for the given structures (only entries that differ)."""
    keys = np.array(keys)
    if cache and os.path.exists(cache):
        z = np.load(cache, allow_pickle=False)
        done = dict(zip(z["keys"], z["tkey"]))
    else:
        done = {}
    todo = [i for i, k in enumerate(keys) if k not in done]
    if todo:
        chunks = [[smiles[i] for i in todo[a:a + 2000]] for a in range(0, len(todo), 2000)]
        with Pool(workers) as p:
            res = [x for c in p.map(_keys, chunks) for x in c]
        for i, t in zip(todo, res):
            done[keys[i]] = t or keys[i]
        if cache:
            os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
            np.savez(cache, keys=np.array(list(done)), tkey=np.array(list(done.values())))
    return {k: done[k] for k in keys if done[k] != k and done[k] != "ERR"}
