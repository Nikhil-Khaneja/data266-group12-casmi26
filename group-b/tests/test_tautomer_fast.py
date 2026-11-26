"""Tests of shared/tautomer_fast.py on fixed samples (seed 42) of the train pool. Counts and timing only.

    .venv-train/Scripts/python.exe -I tests/test_tautomer_fast.py <mode> data/raw/train.parquet data/derived/exclusion_rows.parquet data/derived

modes: same     old vs new keys on 20,000 structures, then reuse of finished parts
       kill     100,000 structures: kill inside part 2, rerun, compare with an uninterrupted run
       version  a cache or a part from another RDKit version must raise
"""
import glob
import os
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "shared"))


def sample(train_p, excl_p, n):
    from candidates import load_pool
    pool = load_pool(train_p, excl_p)
    pick = np.sort(np.random.default_rng(42).choice(pool.height, n, replace=False))
    return pool["inchikey14"].gather(pick).to_list(), pool["smiles"].gather(pick).to_list()


def clean(*caches):
    for c in caches:  # only this test's own files
        for p in (c, c + ".parts"):
            if os.path.isdir(p):
                shutil.rmtree(p)
            elif os.path.exists(p):
                os.remove(p)


def same(k, s, d):
    import tautomer
    import tautomer_fast
    cache = os.path.join(d, "test_tkeys_fast.npz")
    clean(cache)
    t = time.time()
    old = tautomer.tautomer_key_map(k, s)
    t_old = time.time() - t
    print("old: %.0fs, %.0f keys/s (8 workers)" % (t_old, len(k) / t_old), flush=True)
    t = time.time()
    new = tautomer_fast.tautomer_key_map(k, s, cache)
    t_new = time.time() - t
    print("new: %.0fs, %.0f keys/s (%d workers)" % (t_new, len(k) / t_new, tautomer_fast.WORKERS), flush=True)
    n_same = sum(old.get(x, x) == new.get(x, x) for x in k)
    print("identical keys: %d of %d; differ from the plain key: old %d, new %d" % (n_same, len(k), len(old), len(new)), flush=True)
    assert old == new
    os.remove(cache)  # keep the parts: the rerun must be served from them
    t = time.time()
    assert tautomer_fast.tautomer_key_map(k, s, cache) == new
    print("reuse of finished parts: %.1fs, equal" % (time.time() - t), flush=True)


def kill(k, s, d, argv):
    import tautomer_fast
    a, b = os.path.join(d, "test_tkeys_full.npz"), os.path.join(d, "test_tkeys_kill.npz")
    clean(a, b)
    t = time.time()
    full = tautomer_fast.tautomer_key_map(k, s, a)
    print("uninterrupted: %.0fs, %.0f keys/s" % (time.time() - t, len(k) / (time.time() - t)), flush=True)
    flags = {} if os.name == "nt" else {"start_new_session": True}
    p = subprocess.Popen([sys.executable, "-I", os.path.abspath(__file__), "child"] + argv, **flags)
    parts = lambda: [f for f in glob.glob(os.path.join(b + ".parts", "*.npz")) if not f.endswith(".tmp.npz")]
    t = time.time()
    while not parts():
        assert p.poll() is None and time.time() - t < 1800, "child ended or timed out before its first part"
        time.sleep(0.5)
    time.sleep(15)  # now inside part 2
    assert p.poll() is None and not os.path.exists(b), "child finished before it could be killed"
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], stdout=subprocess.DEVNULL, check=True)
    else:
        os.killpg(p.pid, 9)
    p.wait()
    print("killed the child; finished parts on disk: %d" % len(parts()), flush=True)
    again = tautomer_fast.tautomer_key_map(k, s, b)
    print("resumed keys identical to the uninterrupted run: %d of %d" % (
        sum(full.get(x, x) == again.get(x, x) for x in k), len(k)), flush=True)
    assert full == again


def version(k, s, d):
    import tautomer_fast
    c = os.path.join(d, "test_tkeys_version.npz")
    for what in ("cache", "part"):
        clean(c)
        tautomer_fast.tautomer_key_map(k, s, c, workers=4)
        path = c if what == "cache" else glob.glob(os.path.join(c + ".parts", "*.npz"))[0]
        if what == "part":
            os.remove(c)
        with np.load(path, allow_pickle=False) as z:
            arr = {n: z[n] for n in z.files}
        arr["rdkit"] = np.array("0000.00.0")
        np.savez(path, **arr)
        try:
            tautomer_fast.tautomer_key_map(k, s, c, workers=4)
        except RuntimeError as e:
            assert "RDKit" in str(e)
            print("version mismatch in the %s raised RuntimeError" % what, flush=True)
        else:
            raise AssertionError("no error for a mismatched " + what)


if __name__ == "__main__":
    import rdkit
    mode, train_p, excl_p, d = sys.argv[1:5]
    n = {"same": 20000, "kill": 100000, "child": 100000, "version": 500}[mode]
    keys, smi = sample(train_p, excl_p, n)
    if mode == "child":
        import tautomer_fast
        tautomer_fast.tautomer_key_map(keys, smi, os.path.join(d, "test_tkeys_kill.npz"))
        sys.exit()
    print("mode %s, rdkit %s, sample %d" % (mode, rdkit.__version__, n), flush=True)
    {"same": lambda: same(keys, smi, d), "kill": lambda: kill(keys, smi, d, sys.argv[2:5]),
     "version": lambda: version(keys, smi, d)}[mode]()
    print("PASSED", mode, flush=True)
