# =====================================================================================
# SB-01 SUBMISSION NOTEBOOK (Shibin, Track 2: rule-based in-silico fragmentation scoring)
# Kaggle settings: CPU, Internet OFF, limit 9 h.
# Inputs to attach:
#   - the competition data
#   - your "sb01 eval" notebook output (sb01.py + sb01_params.json)
#   - your "sboo setup" notebook output (rdkit wheel; optional sb_coconut_pool.parquet)
#   - optional: Nikhil's dataset casmi26-external-pool (coconut_pool.parquet) - preferred external pool
# Writes /kaggle/working/submission.csv (molecule_id, up to 25 distinct SMILES joined by ';').
# =====================================================================================
import csv, glob, json, os, subprocess, sys, time
import numpy as np
import pyarrow.parquet as pq

IN_ROOT = os.environ.get("CASMI_INPUT", "/kaggle/input")
WORK = os.environ.get("CASMI_WORKING", "/kaggle/working")
os.makedirs(WORK, exist_ok=True)
SUB = os.path.join(WORK, "submission.csv")
if os.path.exists(SUB):
    os.remove(SUB)  # a crash must never leave an old file behind


def find(pattern):
    hits = sorted(glob.glob(os.path.join(IN_ROOT, "**", pattern), recursive=True))
    return hits[0] if hits else None


try:
    import rdkit  # noqa: F401
except ImportError:
    whl = find("rdkit*.whl")
    assert whl, "rdkit missing and no rdkit*.whl attached (attach the sboo setup output)"
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "-q", whl])
sys.path.insert(0, os.path.dirname(find("sb01.py")))
import sb01  # noqa: E402
log = sb01.log
P = json.load(open(find("sb01_params.json")))
log("SB-01 settings tuned on Val A:", json.dumps(P))
STATUS = {"params": P}

# ------------------------------------------------------------------ 1. pool: train structures + external (COCONUT)
TRAIN, TEST = find("train.parquet"), find("test.parquet")
pool_key, pool_smi, pool_mass = sb01.load_train_pool(TRAIN)
n_train = len(pool_key)
ext_path = find("coconut_pool.parquet") or find("sb_coconut_pool.parquet")
if ext_path and os.environ.get("SB_EXTERNAL", "1") == "1":
    e = pq.read_table(ext_path)
    ek = np.array(e["inchikey14"].to_pylist(), dtype=object)
    es = np.array(e["smiles"].to_pylist(), dtype=object)
    em = e["mass"].to_numpy(zero_copy_only=False).astype(float)
    et = np.array(e["tkey"].to_pylist(), dtype=object) if "tkey" in e.column_names else ek
    train_keys = set(pool_key.tolist())
    seen, keep = set(), []
    for j in range(len(ek)):  # train wins on a key collision; external deduplicated by tautomer key
        if not np.isfinite(em[j]) or not isinstance(es[j], str) or ek[j] in train_keys or et[j] in train_keys or et[j] in seen:
            continue
        seen.add(et[j])
        keep.append(j)
    keep = np.array(keep, dtype=int)
    pool_key = np.concatenate([pool_key, ek[keep]])
    pool_smi = np.concatenate([pool_smi, es[keep]])
    pool_mass = np.concatenate([pool_mass, em[keep]])
    o = np.lexsort((pool_key, pool_mass))
    pool_key, pool_smi, pool_mass = pool_key[o], pool_smi[o], pool_mass[o]
    log("external pool %s: %d of %d kept" % (os.path.basename(ext_path), len(keep), len(ek)))
log("pool: %d structures (%d train)" % (len(pool_key), n_train))
STATUS.update(pool=int(len(pool_key)), pool_train=int(n_train), external=os.path.basename(ext_path) if ext_path else None)

# ------------------------------------------------------------------ 2. test molecules -> spectra, neutral mass, window
te = pq.read_table(TEST, columns=["molecule_id", "adduct", "ionization_mode", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"])
mid = te["molecule_id"].to_numpy(zero_copy_only=False)
ids = list(dict.fromkeys(m for m in mid if m is not None))  # submission rows, first-seen order
ad = te["adduct"].to_numpy(zero_copy_only=False)
mo = te["ionization_mode"].to_numpy(zero_copy_only=False)
pr = te["precursor_mz"].to_numpy(zero_copy_only=False)
mzs, its = te["ms2_mzs"], te["ms2_normalized_intensities"]
spec = {m: [] for m in ids}
for i in range(len(mid)):
    m = mid[i]
    if m is None or len(spec[m]) >= sb01.CAP_SPECTRA or pr[i] is None or not np.isfinite(pr[i]):
        continue
    spec[m].append((np.asarray(mzs[i].values), np.asarray(its[i].values), float(pr[i]), ad[i], mo[i] == "positive"))
jobs, meta = [], []
for m in ids:
    lst = spec[m]
    nm = sb01.neutral_mass([s[2] for s in lst], [s[3] for s in lst])
    if nm is None and lst:  # no supported adduct: assume [M+H]+ / [M-H]-
        nm = float(np.median([s[2] - (sb01.PROTON if s[4] else -sb01.PROTON) for s in lst]))
    if nm is None:
        meta.append((m, None, np.zeros(0, int), np.zeros(0)))
        jobs.append(([], []))
        continue
    lo, hi = sb01.window(pool_mass, nm)
    cand = np.arange(lo, hi)
    jobs.append(([(*sb01.prep_peaks(a, b, p), adu, pos) for a, b, p, adu, pos in lst], list(pool_smi[cand])))
    meta.append((m, nm, cand, np.abs(nm - pool_mass[cand]) / pool_mass[cand] * 1e6))
sizes = np.array([len(x[2]) for x in meta])
log("test: %d molecules; candidates per molecule median %g, max %d, none %d" % (len(ids), np.median(sizes), sizes.max(), (sizes == 0).sum()))

# ------------------------------------------------------------------ 3. fragmentation scoring
res = sb01.run_jobs(jobs)
log("fragmentation + matching done (%d candidates)" % sizes.sum())
need = np.unique(np.concatenate([x[2] for x in meta] + [np.zeros(0, int)]))
TK = dict(zip(need.tolist(), sb01.tautomer_keys(pool_smi[need], pool_key[need])))
log("tautomer keys for %d candidates" % len(need))

rows = {}
for (m, nm, cand, ppm), (feats, _) in zip(meta, res):
    if not len(cand):
        rows[m] = []
        continue
    sc = sb01.score(feats, ppm, P["tol_index"], P["lambda"], P["power_index"], P["w"])
    sc = np.nan_to_num(sc, nan=-1e9)
    order = np.lexsort((pool_key[cand], ppm, -sc))
    tks = [TK[i] for i in cand]
    rows[m] = [cand[i] for i in sb01.ranked_unique(order, tks)]

# ------------------------------------------------------------------ 4. write (fill short rows with nearest-mass structures)
n_short = 0
with open(SUB, "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["molecule_id", "smiles"])
    for (m, nm, cand, _) in meta:
        out = list(rows.get(m, []))
        if len(out) < 25:
            n_short += 1
            centre = nm if nm is not None else float(np.median(pool_mass))
            j0 = int(np.searchsorted(pool_mass, centre))
            l, r, used = j0 - 1, j0, set(out)
            while len(out) < 25 and (l >= 0 or r < len(pool_mass)):
                if r >= len(pool_mass) or (l >= 0 and centre - pool_mass[l] <= pool_mass[r] - centre):
                    j, l = l, l - 1
                else:
                    j, r = r, r + 1
                if j not in used:
                    used.add(j)
                    out.append(j)
        smis = list(dict.fromkeys(pool_smi[j] for j in out))[:25]
        w.writerow([m, ";".join(smis)])
STATUS.update(rows=len(ids), filled_rows=n_short, window_median=float(np.median(sizes)), seconds=round(time.time() - sb01.T0))
json.dump(STATUS, open(os.path.join(WORK, "sb01_status.json"), "w"), indent=1, default=float)
log("wrote %s: %d rows (%d filled to 25)" % (SUB, len(ids), n_short))
