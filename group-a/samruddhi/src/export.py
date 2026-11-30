"""Build the Kaggle dataset folder: model weights, code, and PRE-COMPUTED candidate embeddings.

Pre-computing the 269k molecule embeddings (fp16) means the Kaggle notebook never runs the
molecule tower and needs no RDKit: inference = encode ~1.2k spectra + one matmul per molecule.
python export.py --model a
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch

sys.path.insert(0, str(Path(__file__).parent))
from models import build  # noqa: E402
from train import WORK  # noqa: E402

OUT = Path(__file__).parent / "kaggle_dataset"

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="a")
args = ap.parse_args()
OUT.mkdir(exist_ok=True)

model = build(args.model).cuda().eval()
model.load_state_dict(torch.load(WORK / f"model_{args.model}_full.pt"))
fp = torch.from_numpy(np.load(WORK / "fp.npy")).cuda()
with torch.no_grad():
    emb = torch.cat([model.encode_mol(fp[i:i + 8192]).half() for i in range(0, len(fp), 8192)])
np.save(OUT / f"mol_emb_{args.model}.npy", emb.cpu().numpy())
torch.save(model.spec.state_dict(), OUT / f"spec_{args.model}.pt")   # only the spectrum tower is needed
pl.read_parquet(WORK / "structures.parquet").select("inchikey14", "smiles", "mass").write_parquet(OUT / "structures.parquet")
shutil.copy(Path(__file__).parent / "kaggle_dataset_src" / "predict.py", OUT / "predict.py")
for f in ["common.py", "models.py"]:
    shutil.copy(Path(__file__).parent / f, OUT / f)
print("exported:", sorted(p.name for p in OUT.iterdir()))
