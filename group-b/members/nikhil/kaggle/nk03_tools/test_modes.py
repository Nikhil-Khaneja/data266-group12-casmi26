"""Mode-marker tests for the NK-03 notebook, with random-init NK-04 stand-in weights (no real weights needed).

    uv run --quiet --with pyarrow --with numpy --with torch --with rdkit python -I members/nikhil/kaggle/nk03_tools/test_modes.py <work_dir> <dir with train.parquet, test.parquet, casmi26-external-pool/>
Runs the notebook 4 times (also a width-384 NK-04b stand-in) (all stdout is aggregates): full -> nk03_mode.txt 'full'; pool missing -> 'train_only_pool' (loud);
a model file missing -> exit code != 0, 'error', and NO submission.csv.
"""
import json
import os
import shutil
import subprocess
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "nk03"))
import nk04_infer as m  # noqa: E402

work, src = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
NB = os.path.join(HERE, "..", "nk03", "notebook_nk03.py")


def make_input(name, with_pool=True, drop_model=False, width=256):
    d = os.path.join(work, name)
    shutil.rmtree(d, ignore_errors=True)
    wd = os.path.join(d, "casmi26-nk03-weights")
    os.makedirs(wd)
    for f in ("train.parquet", "test.parquet"):
        os.symlink(os.path.join(src, f), os.path.join(d, f))
    if with_pool:
        os.symlink(os.path.join(src, "casmi26-external-pool"), os.path.join(d, "casmi26-external-pool"))
    names = ["nk04_s42.pt", "nk04_s43.pt", "nk04_s44.pt"]
    for i, n in enumerate(names):
        if drop_model and i == 2:
            continue
        torch.manual_seed(i)
        net = m.PeakTransformer(2 * torch.pi / torch.logspace(-2, 3, m.N_FREQ), width=width)
        sd = dict(net.state_dict())
        sd["freq"] = net.freq.clone()
        torch.save(sd, os.path.join(wd, n))
    json.dump({"model_kind": "nk04", "models": names, "w_with_external_pool": 0.4, "w_train_only": 0.2, "rdkit_pool_keys": "2026.03.3"},
              open(os.path.join(wd, "nk03_config.json"), "w"))
    return d


def run(name, **kw):
    d = make_input(name, **kw)
    out = os.path.join(work, "out_" + name)
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    env = dict(os.environ, CASMI_INPUT=d, CASMI_WORKING=out)
    r = subprocess.run([sys.executable, "-I", NB], env=env, capture_output=True, text=True)
    mode = open(os.path.join(out, "nk03_mode.txt")).read().strip() if os.path.exists(os.path.join(out, "nk03_mode.txt")) else None
    return r.returncode, mode, os.path.exists(os.path.join(out, "submission.csv")), r.stdout + r.stderr


rc, mode, sub, log = run("full")
assert (rc, mode, sub) == (0, "full", True), (rc, mode, sub, log[-1500:])
rc, mode, sub, log = run("full384", width=384)  # NK-04b: width read from the checkpoint
assert (rc, mode, sub) == (0, "full", True), (rc, mode, sub, log[-1500:])
rc, mode, sub, log = run("nopool", with_pool=False)
assert (rc, mode, sub) == (0, "train_only_pool", True) and "TRAIN POOL ONLY" in log and "NOT the full NK-03 result" in log, (rc, mode, sub, log[-1500:])
rc, mode, sub, log = run("nomodel", drop_model=True)
assert rc != 0 and mode == "error" and not sub and "model files missing" in log and "FATAL" in log, (rc, mode, sub, log[-1500:])
print("test_modes OK: full -> full, no pool -> train_only_pool (loud), missing model -> error and no submission.csv")
