"""Resumable, better balanced version of shared/tautomer.py. Same key function (imported from there), same result.

    from tautomer_fast import tautomer_key_map

Differences: 24 workers, small work units (so one slow molecule does not hold up a big chunk), finished work saved every
PART structures in <cache>.parts/ (git-ignored with data/), RDKit version recorded in the cache and in every part. A cache
or part made with another RDKit version is an error, never silently mixed. A cache written by shared/tautomer.py carries
no version; it is used as is, with a printed note.
"""
import hashlib
import os
import time
from multiprocessing import Pool

import numpy as np

from tautomer import _keys

PART = 50000
UNIT = 100
WORKERS = 24


def _rdkit():
    import rdkit
    return rdkit.__version__


def _save(path, **arrays):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def _check_version(z, path):
    v = str(z["rdkit"]) if "rdkit" in z.files else None
    if v is None:
        print("note: %s has no RDKit version recorded" % path, flush=True)
    elif v != _rdkit():
        raise RuntimeError("%s was made with RDKit %s, this is %s" % (path, v, _rdkit()))


def tautomer_key_map(keys, smiles, cache=None, workers=WORKERS):
    """dict plain inchikey14 -> tautomer-canonical inchikey14 for the given structures (only entries that differ)."""
    keys = np.array(keys)
    done = {}
    if cache and os.path.exists(cache):
        with np.load(cache, allow_pickle=False) as z:
            _check_version(z, cache)
            done = dict(zip(z["keys"], z["tkey"]))
    todo = [i for i, k in enumerate(keys) if k not in done]
    if todo:
        t0 = time.time()
        with Pool(workers) as p:
            for a in range(0, len(todo), PART):
                idx = todo[a:a + PART]
                smi = [smiles[i] for i in idx]
                part = None
                if cache:  # name depends on the exact structures, so a part can never be used for other ones
                    h = hashlib.sha256("\n".join(smi).encode("utf-8")).hexdigest()[:16]
                    part = os.path.join(cache + ".parts", "%s_rdkit%s.npz" % (h, _rdkit()))
                if part and os.path.exists(part):
                    with np.load(part, allow_pickle=False) as z:
                        _check_version(z, part)
                        res = z["tkey"].tolist()
                    how = "reused"
                else:
                    units = [smi[b:b + UNIT] for b in range(0, len(smi), UNIT)]
                    res = [x for u in p.imap(_keys, units) for x in u]
                    if part:
                        _save(part, tkey=np.array(res), rdkit=_rdkit())
                    how = "computed"
                for i, t in zip(idx, res):
                    done[keys[i]] = t or keys[i]
                print("tautomer keys %d of %d %s (%.0fs)" % (a + len(idx), len(todo), how, time.time() - t0), flush=True)
        if cache:
            _save(cache, keys=np.array(list(done)), tkey=np.array(list(done.values())), rdkit=_rdkit())
    return {k: done[k] for k in keys if done[k] != k and done[k] != "ERR"}
