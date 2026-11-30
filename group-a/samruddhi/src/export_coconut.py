"""Embed the COCONUT-only structures with the final Model A and store them INT8-quantised
(per-row scale), halving the upload vs fp16. Reports the cosine error introduced by quantisation."""
import shutil
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch

HERE = Path(__file__).resolve().parent
M6 = HERE.parent / "member6_contrastive"
sys.path.insert(0, str(M6))
from models import build  # noqa: E402

OUT = HERE / "kaggle_dataset"
pool = pl.read_parquet(HERE / "work" / "pool.parquet")
fp = np.load(HERE / "work" / "pool_fp.npy")
co = (pool["source"] == "coconut").to_numpy()

model = build("a").cuda().eval()
model.load_state_dict(torch.load(M6 / "work" / "model_a_full.pt"))
x = torch.from_numpy(fp[co]).cuda()
with torch.no_grad():
    e = torch.cat([model.encode_mol(x[i:i + 8192]).float() for i in range(0, len(x), 8192)])
scale = e.abs().amax(1, keepdim=True) / 127.0
q = torch.round(e / scale).clamp(-127, 127).to(torch.int8)
deq = q.float() * scale
deq = deq / deq.norm(dim=1, keepdim=True)
err = (e - deq).norm(dim=1)
print(f"{len(e)} COCONUT embeddings; int8 cosine error: mean {(err**2/2).mean():.2e}, max {(err**2/2).max():.2e}")

np.save(OUT / "coconut_emb_a_int8.npy", q.cpu().numpy())
np.save(OUT / "coconut_emb_a_scale.npy", scale.squeeze(1).half().cpu().numpy())
pool.filter(pl.col("source") == "coconut").select("inchikey14", "smiles", "mass").write_parquet(OUT / "coconut_structures.parquet")
print("files:", {p.name: f"{p.stat().st_size/1e6:.1f} MB" for p in OUT.iterdir() if p.is_file()})
