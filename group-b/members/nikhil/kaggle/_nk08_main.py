# ===== NK-07 inference: NK-06 + PubChem POOL ADDITION (add_T3) + DOCUMENTATION score =====
# Pre-registered spec (PM, reference members/nikhil/lib/nk07_eval.py / nk07_search.py on branch gpu-dev, commit a1a3d9c):
#   (1) section 5b appends add_T3_all.parquet (PubChem structures with nPMID >= 3) to the pool AFTER the COCONUT merge, dropping a row whose inchikey14 or
#       tkey is already a pool key or pool tkey (plain rule); added rows are NOT COCONUT (pool_ext = 0, coco = 0 unless the key is in the COCONUT set).
#   (2) score += DOC_D * log10(1 + n), DOC_D = 0.2, n = max(by_ik[inchikey14], by_tk[tkey]) from doc.parquet (npmid_grp), 0 if absent. Train keys
#       found in doc by inchikey14 need no tautomer key; the others get an RDKit tautomer key (installed RDKit) and are looked up by tkey.
#   (3) any failure / missing dataset: pool and scores stay plain NK-06, STATUS doc = failed, marker doc_failed (check_run.py rejects it).
# Below: the NK-06 header (NK-05 + structure prior).
# ===== NK-06 inference: NK-05 (3-seed NK-04b + spectral-library analog, B = 3.2) + a STRUCTURE PRIOR =====
# Same pipeline as NK-05 (_nk05_main.py) and NK-03 (_nk03_main.py). Section 4b adds the prior, section 6 applies it:
#   score = NK-05 score - PRI_P * e180only + PRI_C * coco   (PRI_P = PRI_C = 0.2, fixed, not tuned here; reference: members/nikhil/lib/nk06_prior.py)
#   e180only = candidate is a train structure whose rows ALL come from ingest_lib enveda-180 (synthetic library: decoys for natural products)
#   coco     = candidate is COCONUT-only, or its inchikey14 is in {inchikey14} U {tkey} of ALL COCONUT pool rows (before the merge drops rows already in train)
# The prior does not depend on the library. If building it fails: plain NK-05 scoring and marker prior_failed (check_run.py rejects it).
# Pipeline (same as GPU_DEV's POOL-02/POOL-03/ENS-02 measurement code, members/nikhil/pool/ on branch gpu-dev):
#   features (features2.py, ten adducts) -> per model: mean sigmoid probabilities per molecule -> cosine to each candidate's
#   Morgan-2048 bits -> mean over the 3 models -> score = cosine - w * |ppm| / 10 (b = 0) -> top 25.
#   Pool = train structures (rebuilt here) + COCONUT structures whose tautomer key is not already in train
#   (train wins on a key collision; COCONUT deduplicated by tautomer key, first in file order; PLAIN merge rule).
# RDKit versions: features, fingerprints and the key check use the INSTALLED RDKit (the Kaggle wheel, 2026.9.2).
#   COCONUT keys in the dataset were made with 2026.03.3 (the scorer pin). The notebook recomputes 20,000 of them with the
#   installed version and only LOGS the match rate: the stored keys (the scorer's version) are ALWAYS used when the pool has them
#   (PM/Nikhil decision 2026-11-24); all keys are recomputed (slow) only if the pool has no tkey column.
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
STATUS = {"notebook": "nk08", "rdkit_installed": RDKIT_NOW, "python": sys.version.split()[0]}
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


# ---------------------------------------------------------------- 2b. NK-05 spectral library: ALL train spectra, searched with the test spectra
# Own code (members/nikhil/lib/nk05_build.py / nk05_search.py). Cosine of sqrt-intensity vectors on 0.01-Da bins (query dilated +-1 bin), fragment
# space and neutral-loss space; analog score of a candidate = weighted mean Tanimoto to the K most similar library MOLECULES (0.5*(fragment +
# loss) cosine >= THR); final score = NK-04b cosine - w*ppm/10 + LIB_B * analog (frozen NK-05 config: analog only, B = 3.2).
# No query row is removed from the library: hidden test spectra are not in train. (Rehearsal on the visible placeholder: see CASMI_LIB_DROP_LIBS.)
# Any failure here is caught: the run then continues with NK-04b only and the marker says library_failed (never 'full').
LIB_B, LIB_K, LIB_THR = float(CFG.get("lib_B", 3.2)), int(CFG.get("lib_k", 10)), float(CFG.get("lib_thr", 0.2))
LIB_ON = os.environ.get("CASMI_LIBRARY", "1") == "1"
LIB_DROP = [x for x in os.environ.get("CASMI_LIB_DROP_LIBS", "").split(",") if x]  # rehearsal only: drop whole source libraries from the library
LIB_BIN, LIB_TOPPEAKS, LIB_MINREL, LIB_PRECGAP = 0.01, 50, 0.01, 1.5
TOPLIB, LIBSMI, LIBKEYS = None, {}, None
STATUS["library"] = "off"


def lib_prep(mz, it, prec):
    keep = (mz < prec - LIB_PRECGAP) & (mz > 0)
    mz, it = mz[keep], it[keep]
    if len(mz) == 0:
        return None
    keep = it >= LIB_MINREL * it.max()
    mz, it = mz[keep], it[keep]
    if len(mz) > LIB_TOPPEAKS:
        sel_ = np.argpartition(-it, LIB_TOPPEAKS - 1)[:LIB_TOPPEAKS]
        mz, it = mz[sel_], it[sel_]
    v = np.sqrt(it)
    return mz, (v / np.linalg.norm(v)).astype(np.float32)


def lib_rows(mzs, its, precs):
    """Binned fragment / neutral-loss peak lists of spectra (python lists) -> (bins_mz, bins_loss, values, offsets) or None entries skipped."""
    A_, L_, V_, off, ok = [], [], [], [0], []
    for i in range(len(precs)):
        r = None
        if mzs[i] is not None and len(mzs[i]) and precs[i] == precs[i]:
            r = lib_prep(np.asarray(mzs[i], dtype=np.float64), np.asarray(its[i], dtype=np.float64), precs[i])
        ok.append(r is not None)
        if r is not None:
            A_.append(np.floor(r[0] / LIB_BIN).astype(np.int32)); L_.append(np.floor((precs[i] - r[0]) / LIB_BIN).astype(np.int32)); V_.append(r[1])
            off.append(off[-1] + len(r[1]))
    if not A_:
        return np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0, np.float32), np.zeros(1, np.int64), np.array(ok)
    return np.concatenate(A_), np.concatenate(L_), np.concatenate(V_), np.asarray(off, dtype=np.int64), np.array(ok)


if LIB_ON:
    try:
        t_lib = time.time()
        pf = pq.ParquetFile(TRAIN)
        ex = set(excluded.tolist()) if len(excluded) else set()
        parts, keyid, key_names, libs_seen, row0 = [], {}, [], {}, 0
        kid_all = []
        for g in range(pf.num_row_groups):  # one row group at a time: memory is bounded by the group plus the packed arrays
            t = pf.read_row_group(g, columns=["ingest_lib", "inchikey14", "normalized_smiles", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"])
            n_g = t.num_rows
            lib_g, key_g, smi_g = t["ingest_lib"].to_pylist(), t["inchikey14"].to_pylist(), t["normalized_smiles"].to_pylist()
            usable = np.array([(key_g[i] is not None and lib_g[i] not in LIB_DROP and (row0 + i) not in ex) for i in range(n_g)])
            A_, L_, V_, off_, ok_ = lib_rows([m if usable[i] else None for i, m in enumerate(t["ms2_mzs"].to_pylist())],
                                             t["ms2_normalized_intensities"].to_pylist(), t["precursor_mz"].to_numpy(zero_copy_only=False))
            ks = []
            for i in np.flatnonzero(ok_):
                k = key_g[i]
                if k not in keyid:
                    keyid[k] = len(key_names); key_names.append(k); LIBSMI[k] = smi_g[i]
                ks.append(keyid[k])
            parts.append((A_, L_, V_, off_, np.array(ks, dtype=np.int32)))
            row0 += n_g
            del t
        nspec = sum(len(p[4]) for p in parts)
        A_all = np.concatenate([p[0] for p in parts]); L_all = np.concatenate([p[1] for p in parts]); V_all = np.concatenate([p[2] for p in parts])
        offs, base = [np.zeros(1, np.int64)], 0
        for p in parts:
            offs.append(p[3][1:] + base); base += int(p[3][-1])
        OFF_all = np.concatenate(offs); K_all = np.concatenate([p[4] for p in parts]); del parts
        order = np.argsort(K_all, kind="stable")  # library spectra sorted by molecule: the per-molecule best is a reduceat over contiguous blocks
        rank = np.empty(nspec, np.int32); rank[order] = np.arange(nspec, dtype=np.int32)  # file-order spectrum -> sorted position
        nb = int(max(A_all.max(), L_all.max())) + 3
        spec_of_peak = np.repeat(rank, np.diff(OFF_all)).astype(np.int32)

        def inverted_index(bins):
            """Posting lists (numpy only, no scipy): for every 0.01-Da bin the sorted-position of the spectra that have a peak there, and the peak values."""
            o = np.argsort(bins, kind="stable")
            st = np.zeros(nb + 2, np.int64)
            np.cumsum(np.bincount(bins, minlength=nb + 1), out=st[1:])
            return st, spec_of_peak[o], V_all[o]

        IXmz, IXls = inverted_index(A_all), inverted_index(L_all)
        del A_all, L_all, spec_of_peak
        K_sorted = K_all[order]; starts = np.searchsorted(K_sorted, np.arange(len(key_names)))
        LIBKEYS = np.array(key_names, dtype=object)
        log("stage: library built: %d spectra, %d molecules, %.0f s, peak RSS %.1f GB" % (nspec, len(key_names), time.time() - t_lib, peak_rss_gb()))
        STATUS.update(library_spectra=int(nspec), library_molecules=len(key_names), library_build_s=time.time() - t_lib)
        # ---- search: top-K library molecules per test spectrum (mixed cosine; query bins dilated by +-1 bin)
        t_s = time.time()
        qa, ql, qv, qoff, qok = lib_rows(tk["ms2_mzs"].to_pylist(), tk["ms2_normalized_intensities"].to_pylist(), tk["precursor_mz"].to_numpy(zero_copy_only=False))
        qrows = np.flatnonzero(qok)

        def space_scores(ix, bins, vals):
            st, ps, pv = ix
            idx, w_ = [], []
            for b, v in zip(bins.tolist(), vals.tolist()):
                for bb in (b - 1, b, b + 1):
                    if 0 <= bb <= nb:
                        a_, z_ = st[bb], st[bb + 1]
                        if z_ > a_:
                            idx.append(ps[a_:z_]); w_.append(pv[a_:z_] * v)
            if not idx:
                return np.zeros(nspec)
            return np.bincount(np.concatenate(idx), weights=np.concatenate(w_), minlength=nspec)

        TOPLIB = [None] * len(tk)
        for j_, r_ in enumerate(qrows):
            sl = slice(qoff[j_], qoff[j_ + 1])
            D = 0.5 * (space_scores(IXmz, qa[sl], qv[sl]) + space_scores(IXls, ql[sl], qv[sl]))
            row_ = np.maximum.reduceat(D, starts)  # best spectrum of every library molecule
            top = np.argpartition(-row_, LIB_K)[:LIB_K]; top = top[row_[top] >= LIB_THR]
            TOPLIB[r_] = (top, row_[top].copy())  # unclipped, as in the frozen-config measurement (nk05_search.py)
        STATUS["library"] = "ok"; STATUS["library_search_s"] = time.time() - t_s
        log("stage: library search done: %d test spectra (%d without peaks) in %.0f s (%.3f s per spectrum), peak RSS %.1f GB" % (
            len(qrows), len(tk) - len(qrows), time.time() - t_s, (time.time() - t_s) / max(len(qrows), 1), peak_rss_gb()))
        del IXmz, IXls
    except Exception as e:  # LOUD, but the NK-04b result is still produced
        TOPLIB = None
        STATUS["library"] = "failed: %s: %s" % (type(e).__name__, e)
        log("WARNING: LIBRARY STEP FAILED (%s: %s): continuing with NK-04b ONLY; marker will be library_failed" % (type(e).__name__, e))
else:
    STATUS["library"] = "off"
    log("WARNING: library disabled (CASMI_LIBRARY=0): NK-04b only; marker will be library_failed")
STATUS["lib_B"] = LIB_B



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

# ---------------------------------------------------------------- 5b. NK-07: PubChem pool addition (add_T3) and documentation counts (doc)
NK08_D = 0.1  # NK-08 pre-registered rule (experiment_log 5e93a18): largest D passing on Val A; GPU_DEV 9c7e881
DOC_D = float(os.environ.get("CASMI_DOC_D", NK08_D))
DOC_ADD = False  # NK-08: doc prior only, no PubChem pool addition  # env override: rehearsal only (0 = no doc score)
DOC_OK, pool_doc, pool_pc = False, np.zeros(len(pool_keys), np.float64), np.zeros(len(pool_keys), bool)
STATUS.update(doc="off", doc_d=DOC_D, doc_add=DOC_ADD)
try:
    t_doc = time.time()
    if ext is None:
        raise RuntimeError("no external pool: the NK-07 addition needs the COCONUT merge")
    f_doc = [p for p in sorted(glob.glob(os.path.join(IN_ROOT, "**", "doc.parquet"), recursive=True))]
    f_add = [p for p in sorted(glob.glob(os.path.join(IN_ROOT, "**", "add_T3_all.parquet"), recursive=True))]
    if not f_doc or not f_add:
        raise FileNotFoundError("pubchem-doc dataset not found (doc.parquet: %d, add_T3_all.parquet: %d)" % (len(f_doc), len(f_add)))
    dd = pq.read_table(f_doc[0], columns=["inchikey14", "tkey", "npmid_grp"])
    d_ik, d_tk, d_n = (dd[c].to_pylist() for c in ("inchikey14", "tkey", "npmid_grp"))
    by_ik, by_tk = {}, {}
    for a_, b_, n_ in zip(d_ik, d_tk, d_n):
        n_ = float(n_ or 0)
        if a_ and n_ > by_ik.get(a_, 0): by_ik[a_] = n_
        if b_ and n_ > by_tk.get(b_, 0): by_tk[b_] = n_
    del dd, d_ik, d_tk, d_n
    at = pq.read_table(f_add[0])
    assert {"inchikey14", "tkey", "smiles", "mass"} <= set(at.column_names), "add_T3_all.parquet lacks columns"
    ad = {c: np.array(at[c].to_pylist(), dtype=object) if c != "mass" else at["mass"].to_numpy(zero_copy_only=False) for c in ("inchikey14", "tkey", "smiles", "mass")}
    ok_ = np.isfinite(ad["mass"]) & np.array([isinstance(s_, str) and len(s_) > 0 for s_ in ad["smiles"]])
    ad = {k_: v_[ok_] for k_, v_ in ad.items()}
    # tautomer keys for the train rows whose inchikey14 is not in doc (installed RDKit; COCONUT and added rows carry stored keys)
    tr_row = np.flatnonzero(~pool_ext)
    need_tk = tr_row[np.array([pool_keys[i] not in by_ik for i in tr_row], dtype=bool)]
    log("stage: doc: %d train keys not in doc by inchikey14 need a tautomer key" % len(need_tk))
    tkn = tautomer_keys(pool_smiles[need_tk], "doc") if len(need_tk) else np.array([], dtype=object)
    tk_pool = np.array(pool_t, dtype=object).copy()
    tk_pool[tr_row] = ""  # train rows: the plain key in pool_t is not a tautomer key
    tk_pool[need_tk] = [x or "" for x in tkn]
    # the file is NOT pre-filtered against train/COCONUT: drop every row whose inchikey14 OR tkey is in the pool's inchikey14 set or the pool's tkey
    # column (train rows: the plain key stands in for the tkey, so no RDKit is needed for the drop), then append (file order). PM 2026-11-28.
    have = set(pool_keys.tolist()) | set(pool_t.tolist())
    add_j = [j for j in range(len(ad["mass"])) if DOC_ADD and ad["inchikey14"][j] not in have and ad["tkey"][j] not in have]
    log("stage: doc dataset: %d doc keys, %d tkeys; add_T3_all rows %d, ADDED %d (dropped %d already in the pool by inchikey14 or tkey; expected added 0 in NK-08)" % (
        len(by_ik), len(by_tk), len(ad["mass"]), len(add_j), len(ad["mass"]) - len(add_j)))
    add_j = np.array(add_j, dtype=np.int64)
    def doc_n(keys_, tks_):
        return np.array([max(by_ik.get(a_, 0.0), by_tk.get(b_, 0.0) if b_ else 0.0) for a_, b_ in zip(keys_, tks_)], dtype=np.float64)
    n_base = doc_n(pool_keys, tk_pool)
    lg_base = np.log10(1.0 + n_base)
    STATUS.update(doc_parity_pool=int(len(pool_keys)), doc_parity_docs_gt0=int((n_base > 0).sum()), doc_parity_sum_log10=float(lg_base.sum()),
                  doc_train_tkeys_computed=int(len(need_tk)), doc_train_tkeys_failed=int((np.array([x == "" for x in tkn], dtype=bool)).sum()) if len(need_tk) else 0)
    STATUS.update(doc_parity_train_docs_gt0=int((n_base[~pool_ext] > 0).sum()), doc_parity_coco_docs_gt0=int((n_base[pool_ext] > 0).sum()),
                  doc_parity_train_sum=float(lg_base[~pool_ext].sum()), doc_parity_coco_sum=float(lg_base[pool_ext].sum()))
    log("PARITY (pool before the addition): %d keys, docs>0 %d, sum log10(1+n) %.4f | train docs>0 %d sum %.4f | COCONUT-only docs>0 %d sum %.4f" % (
        len(pool_keys), int((n_base > 0).sum()), float(lg_base.sum()), STATUS["doc_parity_train_docs_gt0"], STATUS["doc_parity_train_sum"],
        STATUS["doc_parity_coco_docs_gt0"], STATUS["doc_parity_coco_sum"]))
    n_add = doc_n(ad["inchikey14"][add_j], ad["tkey"][add_j])
    # build the new pool in temporaries; nothing is replaced unless everything above and below worked
    nk_ = np.concatenate([pool_keys, ad["inchikey14"][add_j]]); ns_ = np.concatenate([pool_smiles, ad["smiles"][add_j]])
    nm_ = np.concatenate([pool_mass, ad["mass"][add_j].astype(np.float64)]); nt_ = np.concatenate([pool_t, ad["tkey"][add_j]])
    ne_ = np.concatenate([pool_ext, np.zeros(len(add_j), bool)]); npc_ = np.concatenate([np.zeros(len(pool_keys), bool), np.ones(len(add_j), bool)])
    nd_ = np.log10(1.0 + np.concatenate([n_base, n_add]))
    o_ = np.lexsort((nk_, nm_))
    STATUS.update(doc_pool_added=int(len(add_j)), doc_pool_size=int(len(nk_)), doc_docs_gt0=int((nd_ > 0).sum()), doc_sum_log10=float(nd_.sum()),
                  doc_added_docs_gt0=int((n_add > 0).sum()), doc_seconds=time.time() - t_doc)
    log("stage: NK-07 pool %d (+%d PubChem), docs>0 %d, sum log10(1+n) %.4f, DOC_D %g (%.0f s)" % (
        len(nk_), len(add_j), int((nd_ > 0).sum()), float(nd_.sum()), DOC_D, time.time() - t_doc))
    # last step: replace the pool arrays (nothing after this line can fail)
    pool_keys, pool_smiles, pool_mass, pool_t, pool_ext, pool_pc, pool_doc = (a_[o_] for a_ in (nk_, ns_, nm_, nt_, ne_, npc_, nd_))
    DOC_OK = True
    STATUS["doc"] = "ok"
except Exception as e:  # LOUD: pool and scoring stay plain NK-06, marker doc_failed
    DOC_OK = False
    STATUS["doc"] = "failed: %s: %s" % (type(e).__name__, e)
    log("WARNING: NK-07 POOL ADDITION / DOC SCORE FAILED (%s: %s): plain NK-06 pool and scoring; marker will be doc_failed" % (type(e).__name__, e))
    pool_doc, pool_pc = np.zeros(len(pool_keys), np.float64), np.zeros(len(pool_keys), bool)


# ---------------------------------------------------------------- 4b. NK-06 structure prior (flags per pool structure)
PRI_P = float(os.environ.get("CASMI_PRI_P", CFG.get("pri_p", 0.2)))  # env override: rehearsal only (0 and 0 = plain NK-05)
PRI_C = float(os.environ.get("CASMI_PRI_C", CFG.get("pri_c", 0.2)))
PRIOR_OK, pool_e180, pool_coco = False, np.zeros(len(pool_keys), bool), np.zeros(len(pool_keys), bool)
STATUS.update(pri_p=PRI_P, pri_c=PRI_C, prior="off")
try:
    t_pr = time.time()
    pfp = pq.ParquetFile(TRAIN)
    all_k, not180 = set(), set()
    for g in range(pfp.num_row_groups):  # one row group at a time, two columns only
        tt = pfp.read_row_group(g, columns=["inchikey14", "ingest_lib"])
        kk = np.array(tt["inchikey14"].to_pylist(), dtype=object); ll = np.array(tt["ingest_lib"].to_pylist(), dtype=object)
        okk = np.array([x is not None for x in kk], dtype=bool)  # dtype=bool: an empty row group must not become a float index
        all_k.update(np.unique(kk[okk]).tolist()); not180.update(np.unique(kk[okk & (ll != "enveda-180")]).tolist())
        del tt
    e180only = all_k - not180
    coco_set = set()
    if ext is not None:  # ALL external rows, before the merge removed the ones already in train
        coco_set = set(ext["inchikey14"].tolist()) | (set(ext["tkey"].tolist()) if ext["tkey"] is not None else set())
    pool_e180 = np.array([k in e180only for k in pool_keys], dtype=bool)
    pool_coco = pool_ext | np.array([k in coco_set for k in pool_keys], dtype=bool)
    PRIOR_OK = True
    STATUS.update(prior="ok", prior_train_structures=len(all_k), prior_e180only_structures=len(e180only), prior_coconut_key_set=len(coco_set),
                  prior_pool_e180only=int(pool_e180.sum()), prior_pool_coco=int(pool_coco.sum()))
    log("stage: prior built in %.0f s: %d train structures, %d enveda-180-only; COCONUT key set %d; pool flagged e180only %d, coco %d; PRI_P %g, PRI_C %g" % (
        time.time() - t_pr, len(all_k), len(e180only), len(coco_set), int(pool_e180.sum()), int(pool_coco.sum()), PRI_P, PRI_C))
except Exception as e:  # LOUD: plain NK-05 scoring, marker prior_failed
    PRIOR_OK, pool_e180, pool_coco = False, np.zeros(len(pool_keys), bool), np.zeros(len(pool_keys), bool)
    STATUS["prior"] = "failed: %s: %s" % (type(e).__name__, e)
    log("WARNING: STRUCTURE PRIOR FAILED (%s: %s): scoring WITHOUT the prior (plain NK-05); marker will be prior_failed" % (type(e).__name__, e))
share_e, share_c = [], []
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

_lfp = {}


def libfp(j):
    if j not in _lfp:
        mol = Chem.MolFromSmiles(LIBSMI[LIBKEYS[j]])
        _lfp[j] = np.unpackbits(np.packbits(gen.GetFingerprintAsNumPy(mol).astype(np.uint8))) if mol is not None else np.zeros(FP_BITS, np.uint8)
    return _lfp[j]


# NK-05 analog term for ALL molecules first, in one guarded block: any failure here (fingerprints, shapes, ...) drops the library for the WHOLE run
# (no per-molecule silent fallback): TOPLIB = None, AN = {}, marker library_failed.
AN = {}
if TOPLIB is not None:
    try:
        for m, (lo, hi) in win.items():
            if hi <= lo or m not in PM[0]:
                continue
            C = np.unpackbits(FPB[np.searchsorted(need, np.arange(lo, hi))], axis=1).astype(np.float32)
            Cs = C.sum(1)[:, None]
            rr_ = np.flatnonzero(mid == m)  # this molecule's test spectra (rows of tk)
            an = np.zeros(hi - lo)
            for q_ in rr_:
                if TOPLIB[q_] is None or len(TOPLIB[q_][0]) == 0:
                    continue  # spectrum without a library hit contributes 0
                top, sk = TOPLIB[q_]
                Tm = np.stack([libfp(int(t_)) for t_ in top]).astype(np.float32)
                inter = C @ Tm.T
                un = Cs + Tm.sum(1)[None] - inter
                an += (np.where(un > 0, inter / np.maximum(un, 1e-9), 0) * sk).sum(1) / sk.sum()
            AN[m] = an / max(len(rr_), 1)
        log("stage: library analog scores done for %d molecules" % len(AN))
    except Exception as e:
        TOPLIB, AN = None, {}
        STATUS["library"] = "failed (analog scoring): %s: %s" % (type(e).__name__, e)
        log("WARNING: LIBRARY ANALOG SCORING FAILED (%s: %s): continuing with NK-04b ONLY for ALL molecules; marker will be library_failed" % (type(e).__name__, e))

ranked, top_ext, top_pc = {}, [], []
out_skip, out_skip_mols = 0, 0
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
    if PRIOR_OK:  # NK-06 structure prior (after the NK-05 terms are added below it makes no difference: all terms are additive)
        sc = sc - PRI_P * pool_e180[lo:hi] + PRI_C * pool_coco[lo:hi]
        share_e.append(float(pool_e180[lo:hi].mean())); share_c.append(float(pool_coco[lo:hi].mean()))
    if DOC_OK:  # NK-07 documentation score
        sc = sc + DOC_D * pool_doc[lo:hi]
    if m in AN:  # NK-05 analog term (computed for ALL molecules before this loop, see the block above)
        sc = sc + LIB_B * AN[m]
    order = np.lexsort((pool_keys[lo:hi], -sc))  # best score first, ties by key (as rank_lists in nk02.py)
    idx = lo + order
    if ROW_DEDUPE and pool_t is not None:
        _, first = np.unique(pool_t[idx], return_index=True)
        idx = idx[np.sort(first)]
    # NK-07 output-time dedupe (PM): a candidate whose SMILES is already listed higher for this molecule is skipped, the list fills from below
    _, first_ = np.unique(pool_smiles[idx], return_index=True)
    keep_ = np.sort(first_)
    if len(keep_) < len(idx):
        cut_ = keep_[24] if len(keep_) >= 25 else len(idx)  # position (in the old order) of the 25th kept candidate
        n_skip = int((np.setdiff1d(np.arange(len(idx)), keep_) < cut_).sum())
        out_skip += n_skip; out_skip_mols += int(n_skip > 0)
        idx = idx[keep_]
    ranked[m] = (idx, lo, hi, nm[m])
    top_ext.append(float(pool_ext[idx[:25]].mean())); top_pc.append(float(pool_pc[idx[:25]].mean()))
if top_ext:
    log("share of top-25 slots from COCONUT-only structures: mean %.3f" % np.mean(top_ext))
    STATUS["top25_share_external"] = float(np.mean(top_ext)); STATUS["top25_share_pubchem_added"] = float(np.mean(top_pc))
STATUS.update(out_dup_smiles_skipped=int(out_skip), out_dup_smiles_molecules=int(out_skip_mols))
log("OUTPUT DEDUPE: %d candidates skipped inside the top-25 lists because their SMILES was already listed higher (%d molecules)" % (out_skip, out_skip_mols))
log("stage: scoring and ranking done")

out = os.path.join(WORK, "submission.csv")
STATUS["submission"] = write_kaggle_csv(ranked, test_ids(TEST), pool_smiles, pool_mass, out)
log("submission counts:", STATUS["submission"], "->", out)
STATUS["total_seconds"] = time.time() - T0
if share_e:
    STATUS["prior_window_share_e180only"], STATUS["prior_window_share_coco"] = float(np.mean(share_e)), float(np.mean(share_c))
STATUS["mode"] = "library_failed" if TOPLIB is None else ("prior_failed" if not PRIOR_OK else ("doc_failed" if not DOC_OK else ("full" if ext is not None else "train_only_pool")))
STATUS["model_kind"] = MODEL_KIND
save_status()
write_mode(STATUS["mode"])
if not DOC_OK:
    log("WARNING: this submission has NO PUBCHEM ADDITION / DOC SCORE (marker doc_failed): it is plain NK-06, NOT the full NK-07 result")
if not PRIOR_OK:
    log("WARNING: this submission has NO STRUCTURE PRIOR (marker prior_failed): it is plain NK-05, NOT the full NK-06 result")
if TOPLIB is None:
    log("WARNING: this submission has NO LIBRARY SCORE (marker library_failed): it is the NK-04b result only, NOT the full NK-05 result")
if ext is None:
    log("WARNING: this submission was made with the TRAIN POOL ONLY (marker train_only_pool); it is NOT the full NK-03 result")
log("done; status written to %s" % os.path.join(WORK, "nk03_status.json"))
