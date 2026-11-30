# =============================================================================
# DATA 266 Group 12 — Enveda CASMI 2026
# Baseline: mass-filtered library search with spectral-entropy similarity
#
#   1. Neutral mass of each test molecule from precursor m/z + adduct.
#   2. Candidate structures = all train structures whose formula mass is within
#      PPM_TOL of that mass. (No external DB, so class-3 molecules are out of reach.)
#   3. Score each candidate = sum over the molecule's query spectra of the best
#      entropy similarity to any of that candidate's library spectra
#      (same ionization mode).
#   4. Tie-break / fill by library popularity (number of reference spectra).
#
# CPU only, no internet, uses only competition data. Runs in ~10-25 min.
# Set VALIDATE = True for a local, molecule-held-out MRR@25 estimate.
# =============================================================================
import glob, os, re, time, math
from collections import defaultdict
import numpy as np
import pandas as pd

T0 = time.time()
VALIDATE = False          # True -> local validation on held-out timsTOF NP molecules
PPM_TOL = 10.0            # neutral-mass window for candidates
MIN_DA_TOL = 0.003
MS2_TOL = 0.02            # Da, fragment matching tolerance
MIN_REL_INT = 0.01        # drop peaks < 1% of base peak
TOP_N_PEAKS = 150
TOPK = 25
N_VAL = 250

def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)

def find(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    if not hits:
        hits = glob.glob(f"./**/{name}", recursive=True)
    return hits[0]

# ----------------------------------------------------------------------------- masses
ATOM = {"C": 12.0, "H": 1.00782503207, "N": 14.0030740048, "O": 15.99491461956,
        "S": 31.97207100, "P": 30.97376163, "F": 18.99840322, "Cl": 34.96885268,
        "Br": 78.9183371, "I": 126.904473, "Si": 27.9769265325, "Na": 22.98976928,
        "K": 38.96370668, "B": 11.0093054, "Se": 79.9165213, "As": 74.9215965,
        "Fe": 55.9349375, "Co": 58.933195, "Cu": 62.9295975, "Zn": 63.9291422,
        "Mg": 23.9850417, "Ca": 39.96259098, "Li": 7.01600455, "Al": 26.98153863,
        "Sn": 119.9021947, "Hg": 201.970643, "Pt": 194.9647911, "Ge": 73.9211778,
        "Te": 129.9062244, "Gd": 157.9241039, "Ni": 57.9353429, "Mn": 54.9380451,
        "Cr": 51.9405075, "Ag": 106.905097, "Au": 196.9665687, "Bi": 208.9803987,
        "Sb": 120.9038157, "Ti": 47.9479463, "V": 50.9439595, "Mo": 97.9054082,
        "Ru": 101.9043493, "Rh": 102.905504, "Pd": 105.903486, "W": 183.9509312,
        "D": 2.01410178}
_FTOK = re.compile(r"([A-Z][a-z]?)(\d*)")

def formula_mass(f):
    if not isinstance(f, str) or not f:
        return np.nan
    f = re.sub(r"[+\-]\d*$", "", f.strip())
    m = 0.0
    for el, n in _FTOK.findall(f):
        if el not in ATOM:
            return np.nan
        m += ATOM[el] * (int(n) if n else 1)
    return m

PROTON = 1.007276
H2O = 18.010565
ADDUCT_SHIFT = {  # precursor_mz = M + shift  (all z = 1)
    "[M+H]+": PROTON, "[M+NH4]+": 18.033823, "[M-H2O+H]+": PROTON - H2O,
    "[M-2H2O+H]+": PROTON - 2 * H2O, "[M+Na]+": 22.989218, "[M+K]+": 38.963158,
    "[M-H]-": -PROTON, "[M-H2O-H]-": -PROTON - H2O,
    "[M+CH2O2-H]-": 46.005479 - PROTON, "[M+Cl]-": 34.969402,
}

# ----------------------------------------------------------------------------- spectra
def clean_spectrum(mz, inten, prec_mz):
    mz = np.asarray(mz, dtype=np.float64)
    it = np.asarray(inten, dtype=np.float64)
    if mz.size == 0:
        return mz, it
    keep = (it >= MIN_REL_INT * it.max()) & (mz < prec_mz - 1.6) & (mz > 0)
    mz, it = mz[keep], it[keep]
    if mz.size > TOP_N_PEAKS:
        idx = np.argpartition(-it, TOP_N_PEAKS)[:TOP_N_PEAKS]
        mz, it = mz[idx], it[idx]
    if mz.size == 0:
        return mz, it
    order = np.argsort(mz)
    mz, it = mz[order], it[order]
    # entropy weighting (Li et al., Nat. Methods 2021)
    p = it / it.sum()
    S = -np.sum(p * np.log(p))
    if S < 3.0:
        w = 0.25 + 0.25 * S
        it = np.power(p, w)
        p = it / it.sum()
    return mz, p

def _plogp(x):
    return x * np.log(x)

class PeakIndex:
    """Flat, m/z-sorted index of all peaks of a set of library spectra."""
    def __init__(self, spectra):
        mzs, ints, sids = [], [], []
        for k, (mz, p) in enumerate(spectra):
            mzs.append(mz); ints.append(p); sids.append(np.full(mz.size, k, np.int32))
        self.n = len(spectra)
        if self.n == 0 or sum(m.size for m in mzs) == 0:
            self.mz = np.zeros(0); self.p = np.zeros(0); self.sid = np.zeros(0, np.int32)
            return
        mz = np.concatenate(mzs); order = np.argsort(mz)
        self.mz = mz[order]
        self.p = np.concatenate(ints)[order]
        self.sid = np.concatenate(sids)[order]

    def entropy_sim(self, qmz, qp):
        """Entropy similarity of query vs every indexed spectrum (flash-style)."""
        out = np.zeros(self.n)
        if qmz.size == 0 or self.mz.size == 0:
            return out
        lo = np.searchsorted(self.mz, qmz - MS2_TOL, "left")
        hi = np.searchsorted(self.mz, qmz + MS2_TOL, "right")
        cnt = hi - lo
        if cnt.sum() == 0:
            return out
        qi = np.repeat(np.arange(qmz.size), cnt)
        li = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi) if b > a])
        a, b = qp[qi], self.p[li]
        contrib = (_plogp(a + b) - _plogp(a) - _plogp(b)) / math.log(4)
        # keep only best match per (query peak, library spectrum)
        key = qi.astype(np.int64) * self.n + self.sid[li]
        order = np.lexsort((-contrib, key))
        key, contrib, sid = key[order], contrib[order], self.sid[li][order]
        first = np.r_[True, key[1:] != key[:-1]]
        np.add.at(out, sid[first], contrib[first])
        return np.clip(out, 0, 1)

def mrr25(ranked, truth):
    s = 0.0
    for mol, true_key in truth.items():
        lst = ranked.get(mol, [])
        if true_key in lst[:TOPK]:
            s += 1.0 / (lst.index(true_key) + 1)
    return s / len(truth)

# ----------------------------------------------------------------------------- load
import pyarrow.parquet as pq
TRAIN, TEST = find("train.parquet"), find("test.parquet")
META_COLS = ["inchikey14", "normalized_smiles", "molecular_formula", "ionization_mode",
             "adduct", "precursor_mz", "ingest_lib", "precursor_error_ppm"]
def load_rows(rows, columns):
    """Read only the given (sorted) row numbers of train.parquet, batch by batch."""
    pf, parts, off = pq.ParquetFile(TRAIN), [], 0
    for batch in pf.iter_batches(batch_size=200_000, columns=columns):
        n = batch.num_rows
        idx = rows[(rows >= off) & (rows < off + n)] - off
        if idx.size:
            parts.append(batch.take(idx).to_pandas())
        off += n
    return pd.concat(parts, ignore_index=True)

log("reading train metadata")
meta = pq.read_table(TRAIN, columns=META_COLS).to_pandas()
meta["row"] = np.arange(len(meta))
log("train rows:", len(meta))

# per-structure table: mass, canonical smiles, popularity
struct = (meta.groupby("inchikey14")
          .agg(formula=("molecular_formula", "first"),
               smiles=("normalized_smiles", lambda s: s.value_counts().index[0]),
               nspec=("row", "size"))
          .reset_index())
struct["mass"] = struct["formula"].map(formula_mass)
struct = struct.dropna(subset=["mass"]).sort_values("mass").reset_index(drop=True)
log("structures:", len(struct))

if VALIDATE:
    # hold out timsTOF natural products: queries are their enveda-np-examples spectra,
    # and those spectra are removed from the library (other libraries keep the compound).
    rng = np.random.default_rng(0)
    np_rows = meta[meta.ingest_lib == "enveda-np-examples"]
    keys = rng.choice(np_rows.inchikey14.unique(), size=N_VAL, replace=False)
    qrows = np_rows[np_rows.inchikey14.isin(keys)]
    test = load_rows(np.sort(qrows.row.values), None).reset_index(drop=True)
    kid = {k: f"v_{i:04d}" for i, k in enumerate(keys)}
    test["molecule_id"] = test.inchikey14.map(kid)
    truth = dict(zip(test.molecule_id, test.inchikey14))
    excluded_rows = set(qrows.row.values.tolist())
else:
    test = pd.read_parquet(TEST)
    truth, excluded_rows = None, set()
log("test spectra:", len(test), "molecules:", test.molecule_id.nunique())

# ----------------------------------------------------------------------------- candidates
shift = test.adduct.map(ADDUCT_SHIFT)
shift = shift.fillna(test.ionization_mode.map({"positive": PROTON, "negative": -PROTON}))
test["neutral_mass"] = test.precursor_mz - shift
mol_mass = test.groupby("molecule_id").neutral_mass.median()
masses = struct.mass.values
cand = {}
for mol, m in mol_mass.items():
    tol = max(m * PPM_TOL * 1e-6, MIN_DA_TOL)
    a, b = np.searchsorted(masses, [m - tol, m + tol])
    cand[mol] = struct.iloc[a:b]
cand_keys = set(k for df in cand.values() for k in df.inchikey14)
log("candidate structures (union):", len(cand_keys),
    "| mean per molecule:", np.mean([len(v) for v in cand.values()]).round(1))

# ----------------------------------------------------------------------------- library peaks
need = meta[meta.inchikey14.isin(cand_keys) & ~meta.row.isin(excluded_rows)]
need_rows = np.sort(need.row.values)
log("library spectra to load:", len(need_rows))
pf = pq.ParquetFile(TRAIN)
lib = {}
offset = 0
for batch in pf.iter_batches(batch_size=200_000,
                             columns=["ms2_mzs", "ms2_normalized_intensities", "precursor_mz"]):
    n = batch.num_rows
    idx = need_rows[(need_rows >= offset) & (need_rows < offset + n)] - offset
    if idx.size:
        sub = batch.take(idx).to_pydict()
        for j, r in enumerate(idx + offset):
            lib[int(r)] = clean_spectrum(sub["ms2_mzs"][j],
                                         sub["ms2_normalized_intensities"][j],
                                         sub["precursor_mz"][j])
    offset += n
log("library spectra cleaned:", len(lib))
lib_by_key_mode = defaultdict(list)
for r, k, mode in need[["row", "inchikey14", "ionization_mode"]].itertuples(index=False):
    lib_by_key_mode[(k, mode)].append(r)

# ----------------------------------------------------------------------------- score
ranked, out_rows = {}, []
for i, (mol, g) in enumerate(test.groupby("molecule_id")):
    cdf = cand[mol]
    mode = g.ionization_mode.iloc[0]
    keys = cdf.inchikey14.tolist()
    rows, owner = [], []
    for ci, k in enumerate(keys):
        for r in lib_by_key_mode.get((k, mode), []):
            rows.append(r); owner.append(ci)
    owner = np.asarray(owner, dtype=np.int64)
    score = np.zeros(len(keys))
    if rows:
        idx = PeakIndex([lib[r] for r in rows])
        for q in g.itertuples(index=False):
            qmz, qp = clean_spectrum(q.ms2_mzs, q.ms2_normalized_intensities, q.precursor_mz)
            sims = idx.entropy_sim(qmz, qp)
            best = np.zeros(len(keys))
            np.maximum.at(best, owner, sims)
            score += best
        score /= len(g)
    prior = np.log1p(cdf.nspec.values) * 1e-3
    order = np.argsort(-(score + prior))[:TOPK]
    ranked[mol] = [keys[j] for j in order]
    smi = [cdf.smiles.values[j] for j in order]
    out_rows.append((mol, ";".join(smi) if smi else "C"))
    if i % 50 == 0:
        log(f"molecule {i}: {len(keys)} candidates, {len(rows)} lib spectra")

if VALIDATE:
    hit = np.mean([truth[m] in ranked.get(m, []) for m in truth])
    log(f"VALIDATION  MRR@25 = {mrr25(ranked, truth):.4f}   hit@25 = {hit:.3f}")
else:
    sub = pd.DataFrame(out_rows, columns=["molecule_id", "smiles"])
    ss = pd.read_csv(find("sample_submission.csv"))
    sub = ss[["molecule_id"]].merge(sub, on="molecule_id", how="left")
    sub["smiles"] = sub.smiles.fillna("C")
    sub.to_csv("submission.csv", index=False)
    log("wrote submission.csv", sub.shape)
