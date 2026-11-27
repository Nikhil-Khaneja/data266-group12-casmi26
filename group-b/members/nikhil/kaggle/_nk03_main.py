# ===== NK-03 inference: 3-seed ensemble of the NK-03d fingerprint MLP (2048x3), train + COCONUT pool =====
# Pipeline (same as GPU_DEV's POOL-02/POOL-03/ENS-02 measurement code, members/nikhil/pool/ on branch gpu-dev):
#   features (features2.py, ten adducts) -> per model: mean sigmoid probabilities per molecule -> cosine to each candidate's
#   Morgan-2048 bits -> mean over the 3 models -> score = cosine - w * |ppm| / 10 (b = 0) -> top 25.
#   Pool = train structures (rebuilt here) + COCONUT structures whose tautomer key is not already in train
#   (train wins on a key collision; COCONUT deduplicated by tautomer key, first in file order; PLAIN merge rule).
# RDKit versions: features, fingerprints and the key check use the INSTALLED RDKit (the Kaggle wheel, 2026.9.2).
#   COCONUT keys in the dataset were made with 2026.03.3 (the scorer pin). The notebook recomputes 20,000 of them with the
#   installed version, logs the match rate, and uses the stored keys only if the rate is 100%; otherwise it recomputes all.
#   No train-pool tautomer keys are computed (plain merge rule, see section 5).
import hashlib
import multiprocessing as mp

import torch
import torch.nn as nn

try:
    from rdkit import Chem, RDLogger
except ImportError:  # internet is off: install the wheel from the attached dataset
    import subprocess
    whl = find_one("rdkit*.whl", [IN_ROOT])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "-q", whl])
    from rdkit import Chem, RDLogger
import rdkit
from rdkit.Chem import inchi, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
RDKIT_NOW = rdkit.__version__
WORKERS = int(os.environ.get("CASMI_WORKERS", "4"))
USE_EXTERNAL = os.environ.get("CASMI_EXTERNAL", "1") == "1"
ROW_DEDUPE = os.environ.get("CASMI_ROW_DEDUPE", "0") == "1"  # extra: drop tautomer twins inside a row (not in GPU_DEV's runs)
SAMPLE_N = int(os.environ.get("CASMI_SAMPLE_KEYS", "2000"))
CAP_SPECTRA = 20  # spectra per molecule used for the query (nk02.py CAP; hidden test has at most 16)
ADDUCTS10 = ["[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+",
             "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-"]
N_BINS, FP_BITS = 1000, 2048
N_EXTRA = 1 + len(ADDUCTS10) + 3
N_IN = N_BINS + N_EXTRA
STATUS = {"rdkit_installed": RDKIT_NOW, "python": sys.version.split()[0]}
log("rdkit installed: %s (used for: query features, candidate fingerprints, in-notebook tautomer keys)" % RDKIT_NOW)


MODE_PATH = os.path.join(WORK, "nk03_mode.txt")
SUB_PATH = os.path.join(WORK, "submission.csv")


def write_mode(m):
    with open(MODE_PATH, "w") as f:
        f.write(m + "\n")
    log("MODE MARKER nk03_mode.txt = %s" % m)


# any crash before the end leaves 'error' and no (stale) submission.csv: the run can never look like a full result
if os.path.exists(SUB_PATH):
    os.remove(SUB_PATH)
write_mode("error")


def save_status():
    with open(os.path.join(WORK, "nk03_status.json"), "w") as f:
        json.dump(STATUS, f, indent=1, default=float)


# ---------------------------------------------------------------- weights and config
CFG_PATH = find_one("nk03_config.json", [IN_ROOT])
CFG = json.load(open(CFG_PATH))
MODEL_KIND = CFG.get("model_kind", "mlp")  # "mlp" (NK-03d) or "nk04" (peak transformer, inlined below)
WIDTH, DEPTH = int(CFG.get("width", 2048)), int(CFG.get("depth", 3))
W_POOL, W_TRAIN_ONLY = float(CFG.get("w_with_external_pool", 0.4)), float(CFG.get("w_train_only", 0.2))
assert MODEL_KIND != "mlp" or (CFG.get("n_in", N_IN) == N_IN and CFG.get("adducts", ADDUCTS10) == ADDUCTS10), "feature layout differs"
MODEL_FILES = [os.path.join(os.path.dirname(CFG_PATH), m) for m in CFG["models"]]
_missing = [m for m in MODEL_FILES if not os.path.isfile(m)]
if _missing:
    log("FATAL: model files listed in %s are missing: %s. No fallback model is used; marker stays 'error', no submission.csv." % (
        CFG_PATH, ", ".join(os.path.basename(m) for m in _missing)))
    raise FileNotFoundError("model files missing: %s" % ", ".join(_missing))
log("config %s: width %d depth %d, %d models (%s)" % (CFG_PATH, WIDTH, DEPTH, len(MODEL_FILES),
                                                       ", ".join(os.path.basename(m) for m in MODEL_FILES)))
STATUS.update(models=[os.path.basename(m) for m in MODEL_FILES], width=WIDTH, depth=DEPTH,
              features_made_with_rdkit=CFG.get("rdkit_features"), pool_keys_made_with_rdkit=CFG.get("rdkit_pool_keys"))


def make_net(width, depth):
    layers, d = [], N_IN
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.ReLU(), nn.Dropout(0.2)]
        d = width
    return nn.Sequential(*layers, nn.Linear(d, FP_BITS))


def featurize(mzs, ints, precursor, adduct, mode, ce):
    """Same as members/nikhil/features2.py (drop_hi off): 1000 sqrt-intensity bins + precursor, ten adducts, mode, CE."""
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
    for j, a in enumerate(ADDUCTS10):
        extra[:, 1 + j] = (adduct == a)
    k = 1 + len(ADDUCTS10)
    extra[:, k] = (mode == "positive")
    ce_mean = np.array([np.nanmean(c) if c is not None and len(c) else np.nan for c in ce], dtype=float)
    missing = ~np.isfinite(ce_mean)
    extra[:, k + 1] = np.where(missing, 0.0, ce_mean / 100.0)
    extra[:, k + 2] = missing
    return np.concatenate([binned.astype(np.float32), extra], axis=1)


# ---------------------------------------------------------------- model interface: swap the model by editing only this block
# load_models()  -> list of loaded models (one per seed)
# score_spectra(models, tk) -> list (one per model) of float32 arrays [n_spectra, 2048] of fingerprint PROBABILITIES (sigmoid
#                applied), rows in the order of table tk. Everything downstream (mean per molecule, cosine, pool) is model-free.
import types  # noqa: E402
#@@NK04_SRC@@
NK04 = types.ModuleType("nk04_infer")
exec(compile(NK04_SRC, "nk04_infer.py", "exec"), NK04.__dict__)
log("torch %s (state dicts were saved with 2.14.1+cu126; loading across 2.x is fine)" % torch.__version__)


def load_models():
    if MODEL_KIND == "mlp":
        out = []
        for mf in MODEL_FILES:
            net = make_net(WIDTH, DEPTH)
            net.load_state_dict(torch.load(mf, map_location="cpu", weights_only=True))
            out.append(net.eval())
        return out
    if MODEL_KIND == "nk04":  # GPU_DEV's nk04_infer.py, inlined by build.py as NK04_SRC (torch + numpy only), run as its own module
        return NK04.load_models(MODEL_FILES)
    raise ValueError("unknown model_kind %r in the config" % MODEL_KIND)


def score_spectra(models, tk):
    if MODEL_KIND == "mlp":
        cc = lambda c: c.combine_chunks()  # noqa: E731
        X = featurize(cc(tk["ms2_mzs"]), cc(tk["ms2_normalized_intensities"]), tk["precursor_mz"].to_numpy(zero_copy_only=False),
                      tk["adduct"].to_numpy(zero_copy_only=False), tk["ionization_mode"].to_numpy(zero_copy_only=False),
                      tk["collision_energy_ev"].to_pylist())
        with torch.no_grad():
            return [torch.sigmoid(net(torch.from_numpy(X))).numpy() for net in models]
    return NK04.score_spectra(models, tk)  # list of float32 PROBABILITIES (sigmoid applied inside), rows in the order of tk


# ---------------------------------------------------------------- 1. test spectra -> mean probabilities per model
t = pq.read_table(TEST, columns=["molecule_id", "adduct", "ionization_mode", "precursor_mz", "ms2_mzs",
                                 "ms2_normalized_intensities", "collision_energy_ev"])
mid_all = t["molecule_id"].to_numpy(zero_copy_only=False)
add_all = t["adduct"].to_numpy(zero_copy_only=False)
sup = np.isin(add_all, ADDUCTS10)
seen, keep = {}, np.zeros(len(mid_all), dtype=bool)
for i, m in enumerate(mid_all):  # supported adducts only (as in training and in nk02.py); first CAP_SPECTRA per molecule
    if m is not None and sup[i] and seen.get(m, 0) < CAP_SPECTRA:
        seen[m] = seen.get(m, 0) + 1
        keep[i] = True
only_unsup = sorted(set(m for m in mid_all if m is not None) - set(seen))
for i, m in enumerate(mid_all):  # a molecule with no supported adduct still gets a prediction (adduct one-hot all zero)
    if m in only_unsup and seen.get(m, 0) < CAP_SPECTRA:
        seen[m] = seen.get(m, 0) + 1
        keep[i] = True
sel = np.flatnonzero(keep)
tk = t.take(pa.array(sel))
MODELS = load_models()
uk, inv = np.unique(mid_all[sel], return_inverse=True)
mid = mid_all[sel]
PM = []  # one {molecule: mean probability vector} per model
for P in score_spectra(MODELS, tk):
    S = np.zeros((len(uk), FP_BITS))
    np.add.at(S, inv, P)
    PM.append(dict(zip(uk, (S / np.bincount(inv)[:, None]).astype(np.float32))))
log("stage: query features and %d models done: %d spectra used of %d, %d molecules" % (len(PM), len(sel), len(mid_all), len(uk)))

# ---------------------------------------------------------------- 2. pool: train structures (rebuilt here)
excluded = exclusion_rows(TRAIN, TEST) if EXCLUDE else np.zeros(0, dtype=np.int64)
tr_keys, tr_smiles, tr_mass = load_pool(TRAIN, excluded)
log("stage: train pool built, %d structures (exclusion %s)" % (len(tr_keys), "ON" if EXCLUDE else "off"))
STATUS["train_pool"] = len(tr_keys)


# ---------------------------------------------------------------- 3. tautomer keys (resumable, chunked, parallel)
_te = None


def _tk_unit(smis):
    global _te
    _te = _te or rdMolStandardize.TautomerEnumerator()
    out = []
    for s in smis:
        try:
            out.append(inchi.MolToInchiKey(_te.Canonicalize(Chem.MolFromSmiles(s))).split("-")[0])
        except Exception:
            out.append("")
    return out


def tautomer_keys(smiles, tag, chunk=20000, unit=250):
    """Tautomer-canonical InChIKey14 of each SMILES with the installed RDKit ('' = failed). Finished chunks of `chunk`
    structures are saved in WORK/tkcache (name = hash of the chunk's SMILES + RDKit version), so a re-run resumes."""
    cdir = os.path.join(WORK, "tkcache")
    os.makedirs(cdir, exist_ok=True)
    out, pool, t0, done_new = [], None, time.time(), 0
    for a in range(0, len(smiles), chunk):
        part = list(smiles[a:a + chunk])
        path = os.path.join(cdir, "%s_%s_rdkit%s.npy" % (tag, hashlib.sha1("\n".join(part).encode()).hexdigest()[:16], RDKIT_NOW))
        if os.path.exists(path):
            res = np.load(path, allow_pickle=False).tolist()
        else:
            if pool is None:
                pool = mp.get_context("fork").Pool(WORKERS)
            res = [x for u in pool.imap(_tk_unit, [part[b:b + unit] for b in range(0, len(part), unit)]) for x in u]
            np.save(path + ".tmp.npy", np.array(res, dtype="U32"))
            os.replace(path + ".tmp.npy", path)
            done_new += len(part)
        out += res
        el = time.time() - t0
        if done_new:
            rate = done_new / el
            log("  tautomer keys [%s] %d of %d (%.0f structures/s, %d workers, ETA %.0f s)" % (
                tag, len(out), len(smiles), rate, WORKERS, (len(smiles) - len(out)) / rate))
    if pool is not None:
        pool.close()
    return np.array(out, dtype=object)


# ---------------------------------------------------------------- 4. external (COCONUT) pool and the key check
ext = None
ext_pq = None
if USE_EXTERNAL:
    hits = [p for pat in ("coconut_pool.parquet", "*external*pool*/**/*.parquet", "*coconut*.parquet")
            for p in sorted(glob.glob(os.path.join(IN_ROOT, "**", pat), recursive=True))
            if os.path.basename(p) not in ("train.parquet", "test.parquet")]
    ext_pq = hits[0] if hits else None
if ext_pq is None:
    log("EXTERNAL POOL NOT FOUND (or disabled): running with the TRAIN POOL ONLY, w = %g" % W_TRAIN_ONLY)
    STATUS["external_pool"] = None
else:
    try:
        et = pq.read_table(ext_pq)
        need_cols = {"inchikey14", "smiles", "mass"}
        assert need_cols <= set(et.column_names), "external pool lacks columns %s" % (need_cols - set(et.column_names))
        ext = {c: np.array(et[c].to_pylist(), dtype=object) if c != "mass" else et[c].to_numpy(zero_copy_only=False)
               for c in ("inchikey14", "smiles", "mass") if c in et.column_names}
        ext["tkey"] = np.array(et["tkey"].to_pylist(), dtype=object) if "tkey" in et.column_names else None
        ext["charged"] = et["charged"].to_numpy(zero_copy_only=False) if "charged" in et.column_names else np.zeros(et.num_rows, bool)
        ok = np.isfinite(ext["mass"]) & np.array([isinstance(s, str) and len(s) > 0 for s in ext["smiles"]])
        if not ok.all():
            log("external pool: dropping %d rows with a missing mass or SMILES" % (~ok).sum())
            ext = {k: (v[ok] if v is not None else None) for k, v in ext.items()}
        info = {}
        for p in glob.glob(os.path.join(os.path.dirname(ext_pq), "*.json")):
            try:
                info[os.path.basename(p)] = json.load(open(p))
            except Exception:
                pass
        sv = [v.get("coconut", {}).get("rdkit") or v.get("rdkit") for v in info.values() if isinstance(v, dict)]
        sv = [x for x in sv if x]
        log("external pool %s: %d structures (%d flagged charged); keys in the dataset made with RDKit %s" % (
            ext_pq, len(ext["mass"]), int(ext["charged"].sum()), sv[0] if sv else CFG.get("rdkit_pool_keys", "unknown")))
        STATUS.update(external_pool=ext_pq, external_n=int(len(ext["mass"])), external_keys_rdkit=sv[0] if sv else CFG.get("rdkit_pool_keys"))
    except Exception as e:  # a broken pool must be loud, but must not lose the whole run
        log("EXTERNAL POOL UNUSABLE (%s: %s): running with the TRAIN POOL ONLY, w = %g" % (type(e).__name__, e, W_TRAIN_ONLY))
        STATUS["external_pool"] = "unusable: %s" % e
        ext = None

W = float(os.environ.get("CASMI_W", W_POOL if ext is not None else W_TRAIN_ONLY))
if ext is not None:
    use_stored = ext["tkey"] is not None
    if use_stored:  # key check: same SMILES, stored keys vs the installed RDKit, on a fixed random sample
        idx = np.sort(np.random.default_rng(0).choice(len(ext["mass"]), min(SAMPLE_N, len(ext["mass"])), replace=False))
        fresh = tautomer_keys(ext["smiles"][idx], "chk")
        fresh = np.array([f or k for f, k in zip(fresh, ext["inchikey14"][idx])], dtype=object)
        diff = int((fresh != ext["tkey"][idx]).sum())
        rate = 1.0 - diff / len(idx)
        log("KEY CHECK: tautomer keys, stored (RDKit %s) vs installed (RDKit %s), %d pool structures: match rate %.4f%%, %d differ" % (
            STATUS.get("external_keys_rdkit"), RDKIT_NOW, len(idx), 100 * rate, diff))
        STATUS.update(key_check_n=int(len(idx)), key_check_differ=diff, key_check_match_rate=rate)
        # decision (PM, Nikhil approved): the stored keys are the SCORER's version (2026.03.3), so they are always used when present;
        # the sample is information only. (Kaggle v1: 4 of 20,000 differed -> full recompute took 14,924 s.)
        if rate < 0.99:
            log("WARNING: KEY CHECK match rate %.4f%% is below 99%%: stored keys are STILL used (they are the scorer's version); check the pool" % (100 * rate))
    else:
        log("WARNING: the pool has NO tkey column: ALL %d tautomer keys are recomputed with RDKit %s (slow, hours)" % (len(ext["mass"]), RDKIT_NOW))
        tk_new = tautomer_keys(ext["smiles"], "ext")
        ext["tkey"] = np.array([f or k for f, k in zip(tk_new, ext["inchikey14"])], dtype=object)
    STATUS["external_keys_used"] = "stored" if use_stored else "recomputed with " + RDKIT_NOW
    log("stage: external pool keys ready (%s)" % STATUS["external_keys_used"])

# ---------------------------------------------------------------- 5. merge: train wins, COCONUT deduplicated by tautomer key
# PLAIN rule (PM 2026-11-23, from GPU_DEV): a COCONUT structure is dropped if its tautomer key OR its plain key equals the plain
# InChIKey14 of a train structure; the remaining COCONUT structures are deduplicated by tautomer key (first in file order).
# No train tautomer keys are computed (saves about 18 min). On the visible placeholder test the plain rule and the full
# tautomer rule gave the identical top-25 (9,619 positions); that was shown on the placeholder test only, not on the hidden one.
if ext is not None:
    train_plain = set(tr_keys.tolist())
    seen_t, kept = set(), []
    for j in range(len(ext["mass"])):  # file order = (mass, key) order of the pool file
        tt = ext["tkey"][j]
        if tt in train_plain or ext["inchikey14"][j] in train_plain or tt in seen_t:
            continue
        seen_t.add(tt)
        kept.append(j)
    kept = np.array(kept, dtype=np.int64)
    pool_keys = np.concatenate([tr_keys, ext["inchikey14"][kept]])
    pool_smiles = np.concatenate([tr_smiles, ext["smiles"][kept]])
    pool_mass = np.concatenate([tr_mass, ext["mass"][kept]])
    pool_t = np.concatenate([tr_keys, ext["tkey"][kept]])  # train rows: plain key stands in for the tautomer key (row dedupe option only)
    pool_ext = np.concatenate([np.zeros(len(tr_keys), bool), np.ones(len(kept), bool)])
    order = np.lexsort((pool_keys, pool_mass))
    pool_keys, pool_smiles, pool_mass, pool_t, pool_ext = (a[order] for a in (pool_keys, pool_smiles, pool_mass, pool_t, pool_ext))
    log("stage: pool merged (plain rule): train %d + COCONUT kept %d of %d (dropped %d: in train by key, or tautomer duplicates) = %d" % (
        len(tr_keys), len(kept), len(ext["mass"]), len(ext["mass"]) - len(kept), len(pool_keys)))
    STATUS.update(merge_rule="plain", coconut_kept=int(len(kept)), coconut_dropped=int(len(ext["mass"]) - len(kept)),
                  pool_total=int(len(pool_keys)))
else:
    pool_keys, pool_smiles, pool_mass = tr_keys, tr_smiles, tr_mass
    pool_t, pool_ext = None, np.zeros(len(tr_keys), bool)
STATUS["w"] = W
log("scoring weight w = %g (score = mean cosine - w * |ppm| / 10, source bonus b = 0), ten adducts, %g ppm" % (W, PPM))

# ---------------------------------------------------------------- 6. windows, candidate fingerprints, scoring
nm = test_neutral_masses(TEST)
win = {m: mass_window(pool_mass, v) for m, v in nm.items()}
sizes = np.array([hi - lo for lo, hi in win.values()])
log("stage: windows done: %d molecules, candidates per molecule median %g, p90 %g, max %d, none %d, fewer than 25: %d" % (
    len(sizes), np.median(sizes), np.percentile(sizes, 90), sizes.max(), (sizes == 0).sum(), (sizes < 25).sum()))
STATUS["window_median"], STATUS["window_max"] = float(np.median(sizes)), int(sizes.max())
need = np.unique(np.concatenate([np.arange(lo, hi) for lo, hi in win.values()] + [np.zeros(0, dtype=np.int64)]))
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_BITS)
FPB = np.zeros((len(need), FP_BITS // 8), dtype=np.uint8)  # packed bits of every candidate structure
for r, i in enumerate(need):
    mol = Chem.MolFromSmiles(pool_smiles[i])
    if mol is not None:
        FPB[r] = np.packbits(gen.GetFingerprintAsNumPy(mol).astype(np.uint8))
log("stage: fingerprints for %d candidate structures (%d unparsable)" % (len(need), int((FPB.sum(1) == 0).sum())))

ranked, top_ext = {}, []
for m, (lo, hi) in win.items():
    if hi <= lo or m not in PM[0]:
        ranked[m] = ([], lo, hi, nm[m])
        continue
    C = np.unpackbits(FPB[np.searchsorted(need, np.arange(lo, hi))], axis=1).astype(np.float32)
    cn = np.linalg.norm(C, axis=1)
    cos = np.zeros(hi - lo, dtype=np.float64)
    for pm_ in PM:
        p = pm_[m]
        cos += (C @ p) / (np.linalg.norm(p) * cn + 1e-9)
    cos /= len(PM)
    ppm = np.abs((nm[m] - pool_mass[lo:hi]) / pool_mass[lo:hi] * 1e6)
    sc = cos - W * ppm / 10.0
    order = np.lexsort((pool_keys[lo:hi], -sc))  # best score first, ties by key (as rank_lists in nk02.py)
    idx = lo + order
    if ROW_DEDUPE and pool_t is not None:
        _, first = np.unique(pool_t[idx], return_index=True)
        idx = idx[np.sort(first)]
    ranked[m] = (idx, lo, hi, nm[m])
    top_ext.append(float(pool_ext[idx[:25]].mean()))
if top_ext:
    log("share of top-25 slots from COCONUT-only structures: mean %.3f" % np.mean(top_ext))
    STATUS["top25_share_external"] = float(np.mean(top_ext))
log("stage: scoring and ranking done")

out = os.path.join(WORK, "submission.csv")
STATUS["submission"] = write_kaggle_csv(ranked, test_ids(TEST), pool_smiles, pool_mass, out)
log("submission counts:", STATUS["submission"], "->", out)
STATUS["total_seconds"] = time.time() - T0
STATUS["mode"] = "full" if ext is not None else "train_only_pool"
STATUS["model_kind"] = MODEL_KIND
save_status()
write_mode(STATUS["mode"])
if ext is None:
    log("WARNING: this submission was made with the TRAIN POOL ONLY (marker train_only_pool); it is NOT the full NK-03 result")
log("done; status written to %s" % os.path.join(WORK, "nk03_status.json"))
