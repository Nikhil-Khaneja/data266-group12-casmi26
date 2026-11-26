# ============ NK-01 inference: spectrum -> fingerprint MLP -> rank mass-window candidates ============
import torch
import torch.nn as nn

try:
    from rdkit import Chem, RDLogger
except ImportError:  # Kaggle image may lack RDKit and internet is off: install the wheel from the attached dataset
    import subprocess
    whl = find_one("rdkit*.whl", [IN_ROOT])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "-q", whl])
    from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
WEIGHTS = os.environ.get("CASMI_WEIGHTS") or find_one("nk01_model.pt", [IN_ROOT])
CFG = json.load(open(os.path.join(os.path.dirname(WEIGHTS), "feature_config.json")))
N_BINS, FP_BITS, ADDUCTS = CFG["n_bins"], CFG["fp_bits"], CFG["adducts"]
N_EXTRA = 1 + len(ADDUCTS) + 3
N_IN = N_BINS + N_EXTRA
assert N_IN == CFG["n_in"]


def featurize(mzs, ints, precursor, adduct, mode, ce):
    """Same as members/nikhil/features.py: 1000 sqrt-intensity bins + precursor, adduct, mode, collision energy."""
    n = len(precursor)
    off = mzs.offsets.to_numpy()
    mz = mzs.values.to_numpy(zero_copy_only=False)[off[0]:off[-1]]
    it = ints.values.to_numpy(zero_copy_only=False)[off[0]:off[-1]]
    row = np.repeat(np.arange(n), np.diff(off))
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz >= 0) & (mz < N_BINS)
    cell = row[ok] * N_BINS + np.floor(mz[ok]).astype(np.int64)
    binned = np.sqrt(np.bincount(cell, weights=it[ok], minlength=n * N_BINS).reshape(n, N_BINS))
    binned /= np.maximum(binned.max(axis=1, keepdims=True), 1e-12)
    extra = np.zeros((n, N_EXTRA), dtype=np.float32)
    extra[:, 0] = np.clip(np.nan_to_num(precursor, nan=0.0), 0, 2000) / 1000.0
    for j, a in enumerate(ADDUCTS):
        extra[:, 1 + j] = (adduct == a)
    k = 1 + len(ADDUCTS)
    extra[:, k] = (mode == "positive")
    ce_mean = np.array([np.nanmean(c) if c is not None and len(c) else np.nan for c in ce], dtype=float)
    missing = ~np.isfinite(ce_mean)
    extra[:, k + 1] = np.where(missing, 0.0, ce_mean / 100.0)
    extra[:, k + 2] = missing
    return np.concatenate([binned.astype(np.float32), extra], axis=1)


h = CFG["hidden"]
model = nn.Sequential(nn.Linear(N_IN, h), nn.ReLU(), nn.Dropout(CFG["dropout"]),
                      nn.Linear(h, h), nn.ReLU(), nn.Dropout(CFG["dropout"]),
                      nn.Linear(h, h), nn.ReLU(), nn.Dropout(CFG["dropout"]),
                      nn.Linear(h, FP_BITS))
model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
model.eval()

# ---- test spectra -> mean predicted fingerprint probabilities per molecule
t = pq.read_table(TEST, columns=["molecule_id", "adduct", "ionization_mode", "precursor_mz", "ms2_mzs",
                                 "ms2_normalized_intensities", "collision_energy_ev"])
cc = lambda c: c.combine_chunks()  # noqa: E731
X = featurize(cc(t["ms2_mzs"]), cc(t["ms2_normalized_intensities"]), t["precursor_mz"].to_numpy(zero_copy_only=False),
              t["adduct"].to_numpy(zero_copy_only=False), t["ionization_mode"].to_numpy(zero_copy_only=False),
              t["collision_energy_ev"].to_pylist())
with torch.no_grad():
    P = torch.sigmoid(model(torch.from_numpy(X))).numpy()
mid = t["molecule_id"].to_numpy(zero_copy_only=False)
uk, inv = np.unique(mid, return_inverse=True)
S = np.zeros((len(uk), FP_BITS))
np.add.at(S, inv, P)
Pm = dict(zip(uk, (S / np.bincount(inv)[:, None]).astype(np.float32)))
log("stage: test features + model, %d spectra, %d molecules, similarity %s" % (len(mid), len(uk), CFG["similarity"]))

# ---- pool and candidates (same rules as the sanity notebook)
excluded = exclusion_rows(TRAIN, TEST) if EXCLUDE else np.zeros(0, dtype=np.int64)
log("stage: exclusion done (%s)" % ("ON" if EXCLUDE else "skipped"))
pool_keys, pool_smiles, pool_mass = load_pool(TRAIN, excluded)
log("stage: pool built, %d structures" % len(pool_keys))
nm = test_neutral_masses(TEST)
win = {m: mass_window(pool_mass, v) for m, v in nm.items()}
need = np.unique(np.concatenate([np.arange(lo, hi) for lo, hi in win.values()] + [np.zeros(0, dtype=np.int64)]))
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_BITS)
fp = {}
for i in need:  # fingerprints only for structures that are candidates of some test molecule
    m = Chem.MolFromSmiles(pool_smiles[i])
    fp[int(i)] = gen.GetFingerprintAsNumPy(m).astype(np.float32) if m is not None else np.zeros(FP_BITS, np.float32)
log("stage: fingerprints for %d candidate structures" % len(fp))

ranked = {}
for m, (lo, hi) in win.items():
    if hi <= lo or m not in Pm:
        ranked[m] = ([], lo, hi, nm[m])
        continue
    C = np.stack([fp[i] for i in range(lo, hi)])
    p = Pm[m]
    dot = C @ p
    if CFG["similarity"] == "cosine":
        sc = dot / (np.linalg.norm(p) * np.linalg.norm(C, axis=1) + 1e-9)
    else:
        sc = dot / (p.sum() + C.sum(1) - dot + 1e-9)
    order = np.lexsort((pool_keys[lo:hi], -sc))  # best score first, ties by key
    ranked[m] = (lo + order, lo, hi, nm[m])
out = os.path.join(WORK, "submission.csv")
log("submission counts:", write_kaggle_csv(ranked, test_ids(TEST), pool_smiles, pool_mass, out), "->", out)
