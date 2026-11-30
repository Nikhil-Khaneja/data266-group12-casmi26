# =====================================================================================
# SB-01 (Shibin, Track 2): RULE-BASED IN-SILICO FRAGMENTATION SCORING  -  module + evaluation
#
# Idea: the correct structure should explain the observed MS/MS peaks.
#   For every candidate in the +-10 ppm window:
#     1. break bonds in silico: every single non-ring bond (1 or 2 breaks = depth 2) and every pair of bonds
#        inside one ring (rings up to 8 bonds); fragment = connected piece, mass = atoms + their hydrogens
#     2. fragment ions = fragment mass + charge carrier of the adduct (H+, Na+, K+, NH4+ / -H, Cl-, formate)
#        +- 0, 1, 2 hydrogens (hydrogen rearrangements)
#     3. a peak is explained if a fragment ion lies within tol (Da, or 10 ppm if larger)
#   score = explained share of peak intensity - lambda * share of unexplained peaks, averaged over the
#           molecule's spectra; final = z(score) - w * |ppm| / 10 ; tol, lambda, w, weighting tuned on Val A.
#
# Team conventions (repo casmi26-groupb-team): split = shared/split.py (Val A tune, Val B once),
#   NP proxy = shared/proxy.py (250 enveda-np-examples molecules, 0% / 75% of answers removed from the pool),
#   adduct shifts = shared/candidates.py, metric = MRR@25 on the RDKit tautomer InChIKey14 (Kaggle's rule).
#   Prints aggregates only (no ids, no SMILES).
#
# Kaggle: CPU is enough, Internet ON (or attach the rdkit wheel). Run:  !python sb01.py eval
# Output: /kaggle/working/sb01_params.json (tuned settings) + sb01_eval.json (all numbers for the log).
# =====================================================================================
import glob, hashlib, itertools, json, os, sys, time
import multiprocessing as mp
import numpy as np
import pyarrow.parquet as pq

try:
    from rdkit import Chem, RDLogger
except ImportError:  # offline: install the wheel from an attached input (sboo setup output)
    _whl = sorted(glob.glob(os.path.join(os.environ.get("CASMI_INPUT", "/kaggle/input"), "**", "rdkit*.whl"), recursive=True))
    os.system(f"{sys.executable} -m pip install -q --no-deps " + (_whl[0] if _whl else "rdkit==2026.3.3"))
    from rdkit import Chem, RDLogger
from rdkit.Chem import inchi
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog("rdApp.*")

IN_ROOT = os.environ.get("CASMI_INPUT", "/kaggle/input")
WORK = os.environ.get("CASMI_WORKING", "/kaggle/working")
WORKERS = int(os.environ.get("SB_WORKERS", os.cpu_count() or 4))
T0 = time.time()
os.makedirs(WORK, exist_ok=True)

# ------------------------------------------------------------------ constants (same numbers as shared/candidates.py)
PPM = 10.0
H, E = 1.00782503207, 0.000548579909
H2O = 2 * H + 15.99491461956
PROTON = H - E
ADDUCT_SHIFT = {
    "[M+H]+": H - E, "[M+NH4]+": 14.0030740048 + 4 * H - E,
    "[M-H2O+H]+": H - E - H2O, "[M-2H2O+H]+": H - E - 2 * H2O,
    "[M+Na]+": 22.9897692809 - E, "[M+K]+": 38.96370668 - E,
    "[M-H]-": -H + E, "[M-H2O-H]-": -H + E - H2O,
    "[M+CH2O2-H]-": 12.0 + 2 * H + 2 * 15.99491461956 - (H - E), "[M+Cl]-": 34.96885268 + E,
}
# charge carriers a FRAGMENT ion can have, per precursor adduct (the proton/deprotonation always allowed)
CARRIERS = {
    "[M+H]+": [PROTON], "[M-H2O+H]+": [PROTON], "[M-2H2O+H]+": [PROTON],
    "[M+NH4]+": [PROTON, ADDUCT_SHIFT["[M+NH4]+"]], "[M+Na]+": [PROTON, ADDUCT_SHIFT["[M+Na]+"]],
    "[M+K]+": [PROTON, ADDUCT_SHIFT["[M+K]+"]],
    "[M-H]-": [-PROTON], "[M-H2O-H]-": [-PROTON],
    "[M+CH2O2-H]-": [-PROTON, ADDUCT_SHIFT["[M+CH2O2-H]-"]], "[M+Cl]-": [-PROTON, ADDUCT_SHIFT["[M+Cl]-"]],
}
H_SHIFTS = np.array([-2, -1, 0, 1, 2]) * H
TOLS = (0.005, 0.01, 0.02)        # Da (the larger of tol and 10 ppm is used)
LAMBDAS = (0.0, 0.25, 0.5, 1.0)   # penalty for the share of unexplained peaks
POWERS = (0.5, 1.0)               # peak weight = relative intensity ** power
W_GRID = (0.0, 0.1, 0.2, 0.5, 1.0, 2.0)  # mass-error weight (z-units per 10 ppm)
MAX_PEAKS, MIN_REL, CAP_SPECTRA = 50, 0.01, 20
SPLIT_SALT, VALAB_SALT, PROXY_SALT = "casmi26-split-v1:", "casmi26-valab-v1:", "casmi26-proxy-v1:"
VSIM_SALT, VSIM_REMOVE_PER_1000 = "casmi26-vsim-v1:", 265  # shared/validate.py: V-sim drops 26.5% of val answers
NP_LIB = "enveda-np-examples"
_PT = Chem.GetPeriodicTable()


def log(*a):
    print("[%6.0fs]" % (time.time() - T0), *a, flush=True)


def find(pattern):
    hits = sorted(glob.glob(os.path.join(IN_ROOT, "**", pattern), recursive=True))
    return hits[0] if hits else None


# ------------------------------------------------------------------ team split / proxy rules (copied from shared/)
def _h(salt, key):
    return int(hashlib.sha256((salt + key).encode("utf-8")).hexdigest()[:8], 16)


def assign_split(key):
    return "val" if _h(SPLIT_SALT, key) % 100 < 5 else "train"


def val_part(key):
    if assign_split(key) != "val":
        return None
    return "A" if _h(VALAB_SALT, key) % 100 < 50 else "B"


def vsim_removed(key):
    return _h(VSIM_SALT, key) % 1000 < VSIM_REMOVE_PER_1000


def proxy_removed(key, share_permille):
    return _h(PROXY_SALT, key) % 1000 < share_permille


MONO = {"H": 1.00782503207, "C": 12.0, "N": 14.0030740048, "O": 15.99491461956, "F": 18.99840322,
        "P": 30.97376163, "S": 31.972071, "Cl": 34.96885268, "Br": 78.9183371, "I": 126.904473,
        "Na": 22.9897692809, "K": 38.96370668, "B": 11.0093054, "Si": 27.9769265325, "Se": 79.9165213,
        "As": 74.9215965, "Fe": 55.9349375, "Li": 7.016004, "Mg": 23.9850417, "Ca": 39.96259098,
        "Zn": 63.9291422, "Cu": 62.9295975, "Sn": 119.9021947, "Hg": 201.970643}


def formula_mass(f):
    import re
    tot = 0.0
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", f or ""):
        if el not in MONO:
            return np.nan
        tot += MONO[el] * (int(n) if n else 1)
    return tot if tot > 0 else np.nan


# ------------------------------------------------------------------ 1. in-silico fragmentation
def fragment_masses(smi, max_ring=8, max_bridges=400):
    """Sorted unique neutral fragment masses (incl. the whole molecule) of one structure."""
    mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if mol is None or mol.GetNumAtoms() == 0:
        return np.zeros(0)
    n = mol.GetNumAtoms()
    gm = np.array([_PT.GetMostCommonIsotopeMass(a.GetSymbol()) + a.GetTotalNumHs() * H for a in mol.GetAtoms()])
    out = [gm.sum()]
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetIdx(), b.IsInRing(),
              b.GetBondType() == Chem.BondType.SINGLE) for b in mol.GetBonds()]
    cut = [x for x in bonds if (not x[3]) and x[4]][:max_bridges]  # non-ring single bonds = bridges
    cut_ids = {x[2] for x in cut}

    # blocks = pieces left after removing all cuttable bridges (union-find); bridges form a forest over blocks
    par = list(range(n))

    def root(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    for a, b, idx, _, _ in bonds:
        if idx not in cut_ids:
            par[root(a)] = root(b)
    blk = np.array([root(i) for i in range(n)])
    ub, blk = np.unique(blk, return_inverse=True)
    w = np.bincount(blk, weights=gm, minlength=len(ub))
    adj = [[] for _ in range(len(ub))]
    for a, b, idx, _, _ in cut:
        adj[blk[a]].append((blk[b], idx))
        adj[blk[b]].append((blk[a], idx))
    # DFS over the forest: parent, subtree weight, entry/exit times, tree total
    parent = np.full(len(ub), -1)
    seen = np.zeros(len(ub), bool)
    tin, tout, sub, tree_tot = np.zeros(len(ub), int), np.zeros(len(ub), int), w.copy(), np.zeros(len(ub))
    clock, order = 0, []
    for r in range(len(ub)):
        if seen[r]:
            continue
        stack, comp = [(r, 0)], []
        seen[r] = True
        while stack:
            v, state = stack.pop()
            if state == 0:
                tin[v] = clock
                clock += 1
                comp.append(v)
                stack.append((v, 1))
                for u, _ in adj[v]:
                    if not seen[u]:
                        seen[u] = True
                        parent[u] = v
                        stack.append((u, 0))
            else:
                tout[v] = clock
                clock += 1
                order.append(v)
        for v in order[len(order) - len(comp):]:  # post-order: children before parents
            if parent[v] >= 0:
                sub[parent[v]] += sub[v]
        tree_tot[comp] = sub[r]
    ch = np.array([v for v in range(len(ub)) if parent[v] >= 0], dtype=int)  # each tree edge = its child
    if len(ch):
        s, T = sub[ch], tree_tot[ch]
        out += list(s) + list(T - s)                                          # depth 1
        if len(ch) > 1:                                                       # depth 2: two bridges
            i, j = np.triu_indices(len(ch), 1)
            ci, cj = ch[i], ch[j]
            same = tree_tot[ci] == tree_tot[cj]
            i_anc = (tin[ci] < tin[cj]) & (tout[cj] < tout[ci])
            j_anc = (tin[cj] < tin[ci]) & (tout[ci] < tout[cj])
            si, sj, Tt = sub[ci], sub[cj], tree_tot[ci]
            nested_i = same & i_anc
            nested_j = same & j_anc
            apart = same & ~i_anc & ~j_anc
            out += list(sj[nested_i]) + list((si - sj)[nested_i]) + list((Tt - si)[nested_i])
            out += list(si[nested_j]) + list((sj - si)[nested_j]) + list((Tt - sj)[nested_j])
            out += list((Tt - si - sj)[apart])
    # ring openings: two bonds of the same ring (BFS on the full graph without them)
    nb = [[] for _ in range(n)]
    for a, b, idx, _, _ in bonds:
        nb[a].append((b, idx))
        nb[b].append((a, idx))
    done = set()
    for ring in mol.GetRingInfo().BondRings():
        if len(ring) > max_ring:
            continue
        for b1, b2 in itertools.combinations(ring, 2):
            key = (min(b1, b2), max(b1, b2))
            if key in done:
                continue
            done.add(key)
            start = mol.GetBondWithIdx(b1).GetBeginAtomIdx()
            seen_a, stack = {start}, [start]
            while stack:
                v = stack.pop()
                for u, idx in nb[v]:
                    if idx != b1 and idx != b2 and u not in seen_a:
                        seen_a.add(u)
                        stack.append(u)
            if len(seen_a) < n:
                m1 = gm[list(seen_a)].sum()
                out += [m1, gm.sum() - m1]
    out = np.unique(np.round(np.array(out, float), 4))
    return out[out > 10.0]


# ------------------------------------------------------------------ 2. peak matching -> features
def prep_peaks(mz, it, prec):
    mz, it = np.asarray(mz, float), np.asarray(it, float)
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
    mz, it = mz[ok], it[ok]
    if not len(it):
        return mz, it
    it = it / it.max()
    keep = (it >= MIN_REL) & (mz < prec - 0.5)  # the precursor itself is explained by every candidate
    mz, it = mz[keep], it[keep]
    top = np.argsort(-it, kind="stable")[:MAX_PEAKS]
    return mz[top], it[top]


def match_features(frags, spectra):
    """frags: fragment masses of one candidate. spectra: list of (mz, rel_int, adduct, positive).
    Returns float32 (len(TOLS), 3): mean over spectra of [explained share (w=I^0.5), explained share (w=I),
    share of unexplained peaks]. Spectra without usable peaks are skipped."""
    feats, n = np.zeros((len(TOLS), 3)), 0
    for mz, it, adduct, positive in spectra:
        if not len(mz) or not len(frags):
            continue
        car = CARRIERS.get(adduct, [PROTON] if positive else [-PROTON])
        offs = (np.array(car)[:, None] + H_SHIFTS[None, :]).ravel()
        ions = np.sort((frags[:, None] + offs[None, :]).ravel())
        j = np.clip(np.searchsorted(ions, mz), 1, len(ions) - 1)
        d = np.minimum(np.abs(ions[j] - mz), np.abs(ions[j - 1] - mz))
        if len(ions) == 1:
            d = np.abs(ions[0] - mz)
        w05, w1 = np.sqrt(it), it
        for t, tol in enumerate(TOLS):
            ex = d <= np.maximum(tol, mz * PPM * 1e-6)
            feats[t] += (w05[ex].sum() / w05.sum(), w1[ex].sum() / w1.sum(), 1.0 - ex.mean())
        n += 1
    return (feats / n if n else feats).astype(np.float32), n


_FCACHE = {}


def _molecule_job(job):
    """job = (spectra, candidate smiles list) -> features (n_cand, len(TOLS), 3), seconds."""
    spectra, smis = job
    t = time.time()
    out = np.zeros((len(smis), len(TOLS), 3), np.float32)
    for c, s in enumerate(smis):
        fr = _FCACHE.get(s)
        if fr is None:
            fr = fragment_masses(s)
            if len(_FCACHE) < 200000:
                _FCACHE[s] = fr
        out[c], _ = match_features(fr, spectra)
    return out, time.time() - t


def run_jobs(jobs):
    if WORKERS > 1 and len(jobs) > 1:
        with mp.get_context("fork").Pool(WORKERS) as p:
            return list(p.imap(_molecule_job, jobs, chunksize=4))
    return [_molecule_job(j) for j in jobs]


def score(feats, ppm, tol_i, lam, power_i, w):
    """feats (n_cand, len(TOLS), 3) -> final score per candidate (higher = better)."""
    f = feats[:, tol_i]
    raw = f[:, power_i] - lam * f[:, 2]
    z = (raw - raw.mean()) / (raw.std() + 1e-9) if len(raw) > 1 else raw * 0
    return z - w * np.abs(ppm) / 10.0


# ------------------------------------------------------------------ 3. tautomer keys (Kaggle's match rule)
_TE = None


def _tkeys(smis):
    global _TE
    _TE = _TE or rdMolStandardize.TautomerEnumerator()
    out = []
    for s in smis:
        try:
            out.append(inchi.MolToInchiKey(_TE.Canonicalize(Chem.MolFromSmiles(s))).split("-")[0])
        except Exception:
            out.append("")
    return out


def tautomer_keys(smiles, plain_keys):
    parts = [list(smiles[a:a + 500]) for a in range(0, len(smiles), 500)]
    if WORKERS > 1 and len(parts) > 1:
        with mp.get_context("fork").Pool(WORKERS) as p:
            res = [x for r in p.map(_tkeys, parts) for x in r]
    else:
        res = [x for part in parts for x in _tkeys(part)]
    return np.array([t or k for t, k in zip(res, plain_keys)], dtype=object)


def ranked_unique(order, tk, k=25):
    """Candidate positions in rank order, skipping tautomer duplicates (a duplicate would waste a slot)."""
    seen, out = set(), []
    for i in order:
        if tk[i] in seen:
            continue
        seen.add(tk[i])
        out.append(i)
        if len(out) == k:
            break
    return out


# ------------------------------------------------------------------ 4. pool + windows
def load_train_pool(train_path):
    """Team rule (shared/candidates.py): unique inchikey14, first SMILES in file order, mass from the formula."""
    t = pq.read_table(train_path, columns=["inchikey14", "normalized_smiles", "molecular_formula"])
    k = t["inchikey14"].to_numpy(zero_copy_only=False)
    _, first = np.unique(k, return_index=True)
    first = np.sort(first)
    keys = k[first]
    smi = t["normalized_smiles"].to_numpy(zero_copy_only=False)[first]
    mass = np.array([formula_mass(f) for f in t["molecular_formula"].to_numpy(zero_copy_only=False)[first]])
    ok = np.isfinite(mass)
    o = np.lexsort((keys[ok], mass[ok]))
    return keys[ok][o], smi[ok][o], mass[ok][o]


def neutral_mass(prec, adducts):
    v = [p - ADDUCT_SHIFT[a] for p, a in zip(prec, adducts) if a in ADDUCT_SHIFT and np.isfinite(p)]
    return float(np.median(v)) if v else None


def window(pool_mass, m):
    t = m * PPM * 1e-6
    return int(np.searchsorted(pool_mass, m - t, "left")), int(np.searchsorted(pool_mass, m + t, "right"))


# ------------------------------------------------------------------ 5. evaluation on Val A and the NP proxy
def evaluate_main():
    N_VAL = int(os.environ.get("SB_VAL_N", 1000))
    TRAIN = find("train.parquet")
    assert TRAIN, "train.parquet not found - attach the competition data"
    pool_key, pool_smi, pool_mass = load_train_pool(TRAIN)
    log("train pool: %d structures" % len(pool_key))

    # query molecules: a fixed Val A sample (deterministic) + the NP proxy molecules
    meta = pq.read_table(TRAIN, columns=["inchikey14", "ingest_lib"])
    keys_all = meta["inchikey14"].to_numpy(zero_copy_only=False)
    libs = meta["ingest_lib"].to_numpy(zero_copy_only=False)
    np_keys = set(keys_all[libs == NP_LIB])
    va = sorted({k for k in set(keys_all) if val_part(k) == "A"}, key=lambda k: _h("sb01-sample:", k))
    vsim_drop = np.array(sorted(k for k in set(keys_all) if assign_split(k) == "val" and vsim_removed(k)), dtype=object)
    va_keys = set(va[:N_VAL])
    log("Val A molecules: %d, used (fixed sample): %d; NP proxy molecules: %d" % (
        sum(1 for k in set(keys_all) if val_part(k) == "A"), len(va_keys), len(np_keys)))
    del meta

    # spectra of the query molecules (streamed; NP molecules use their np-examples spectra only)
    spec = {("A", k): [] for k in va_keys}
    spec.update({("NP", k): [] for k in np_keys})
    cols = ["inchikey14", "ingest_lib", "adduct", "ionization_mode", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    for b in pq.ParquetFile(TRAIN).iter_batches(batch_size=100000, columns=cols):
        k = b.column("inchikey14").to_numpy(zero_copy_only=False)
        lib = b.column("ingest_lib").to_numpy(zero_copy_only=False)
        rows = [i for i in range(len(k)) if k[i] in va_keys or (k[i] in np_keys and lib[i] == NP_LIB)]
        if not rows:
            continue
        ad = b.column("adduct").to_numpy(zero_copy_only=False)
        mo = b.column("ionization_mode").to_numpy(zero_copy_only=False)
        pr = b.column("precursor_mz").to_numpy(zero_copy_only=False)
        mzs, its = b.column("ms2_mzs"), b.column("ms2_normalized_intensities")
        for i in rows:
            for tag in (("A",) if k[i] in va_keys else ()) + (("NP",) if (k[i] in np_keys and lib[i] == NP_LIB) else ()):
                lst = spec[(tag, k[i])]
                if len(lst) < CAP_SPECTRA and ad[i] in ADDUCT_SHIFT:
                    lst.append((np.asarray(mzs[i].values), np.asarray(its[i].values), float(pr[i]), ad[i], mo[i] == "positive"))
    log("query spectra loaded: Val A %d, NP %d" % (sum(len(v) for (t, _), v in spec.items() if t == "A"),
                                                 sum(len(v) for (t, _), v in spec.items() if t == "NP")))

    # jobs: candidates in the window of the FULL pool (the 75% proxy drops structures afterwards)
    jobs, meta_q = [], []
    for (tag, k), lst in spec.items():
        nm = neutral_mass([s[2] for s in lst], [s[3] for s in lst])
        if nm is None:
            continue
        lo, hi = window(pool_mass, nm)
        cand = np.arange(lo, hi)
        spectra = [(*prep_peaks(m, i, p), a, pos) for m, i, p, a, pos in lst]
        jobs.append((spectra, list(pool_smi[cand])))
        meta_q.append((tag, k, cand, np.abs(nm - pool_mass[cand]) / pool_mass[cand] * 1e6))
    log("jobs: %d molecules, %d candidate scorings, workers %d" % (len(jobs), sum(len(j[1]) for j in jobs), WORKERS))
    res = run_jobs(jobs)
    secs = sum(r[1] for r in res)
    n_cand = sum(len(j[1]) for j in jobs)
    log("fragmentation + matching done: %.1f ms per candidate (CPU time)" % (1000 * secs / max(1, n_cand)))

    # tautomer keys for every candidate seen and every truth
    need = np.unique(np.concatenate([m[2] for m in meta_q]))
    tk_need = tautomer_keys(pool_smi[need], pool_key[need])
    TK = dict(zip(need.tolist(), tk_need))
    key_pos = {k: i for i, k in enumerate(pool_key)}
    truth_tk = {k: TK.get(key_pos.get(k), k) for (_, k, _, _) in meta_q}
    log("tautomer keys: %d candidates" % len(need))

    removed_np = {750: np.array(sorted(k for k in np_keys if proxy_removed(k, 750)), dtype=object)}

    def mrr(tag, scorer, removed_share=0):
        rr, cov = [], []
        for (t, k, cand, ppm), (feats, _) in zip(meta_q, res):
            if t != tag:
                continue
            if removed_share == "vsim":  # team standard for Val A: 26.5% of validation answers removed from the pool
                keep = ~np.isin(pool_key[cand], vsim_drop)
            elif removed_share:  # proxy: the removed NP molecules' own structures are not in the pool
                keep = ~np.isin(pool_key[cand], removed_np[removed_share])
            else:
                keep = np.ones(len(cand), bool)
            c, f, p = cand[keep], feats[keep], ppm[keep]
            tks = [TK[i] for i in c]
            cov.append(truth_tk[k] in tks)
            if not len(c):
                rr.append(0.0)
                continue
            sc = scorer(f, p)
            order = np.lexsort((pool_key[c], p, -sc))  # best score, then smaller mass error, then key
            top = ranked_unique(order, tks)
            hit = [r for r, i in enumerate(top, 1) if tks[i] == truth_tk[k]]
            rr.append(1.0 / hit[0] if hit else 0.0)
        return float(np.mean(rr)), float(np.mean(cov)), len(rr)

    mass_only = lambda f, p: -np.abs(p)  # noqa: E731  team floor: rank by mass error
    out = {"val_a_n": None, "settings_grid": {"tols": TOLS, "lambdas": LAMBDAS, "powers": POWERS, "w": W_GRID}}
    base, cov, n = mrr("A", mass_only)
    out.update(val_a_n=n, val_a_vin_coverage=cov, val_a_vin_mass_only=base)
    log("Val A V-in (answers always in pool; n=%d, coverage %.3f): mass-error only MRR@25 = %.4f" % (n, cov, base))
    base, cov, n = mrr("A", mass_only, "vsim")
    out.update(val_a_vsim_coverage=cov, val_a_vsim_mass_only=base)
    log("Val A V-sim (team standard, 26.5%% answers removed; coverage %.3f): mass-error only MRR@25 = %.4f" % (cov, base))

    # tune on Val A: fragmentation only (w=0) and with the mass term
    best, grid = None, []
    for ti, li, pi, w in itertools.product(range(len(TOLS)), LAMBDAS, range(len(POWERS)), W_GRID):
        v, _, _ = mrr("A", lambda f, p: score(f, p, ti, li, pi, w), "vsim")  # tuned on V-sim, like the team
        grid.append((v, TOLS[ti], li, POWERS[pi], w))
        if best is None or v > best[0]:
            best = (v, ti, li, pi, w)
    frag_only = max(g for g in grid if g[4] == 0.0)
    v, ti, li, pi, w = best
    log("Val A V-sim fragmentation only (best w=0 setting tol %.3f, lambda %.2f, power %.1f): MRR@25 = %.4f" % (
        frag_only[1], frag_only[2], frag_only[3], frag_only[0]))
    log("Val A V-sim SB-01 (tol %.3f, lambda %.2f, power %.1f, w %.1f): MRR@25 = %.4f" % (TOLS[ti], li, POWERS[pi], w, v))
    params = {"tol": TOLS[ti], "tol_index": ti, "lambda": li, "power": POWERS[pi], "power_index": pi, "w": w,
              "max_peaks": MAX_PEAKS, "min_rel": MIN_REL, "ppm": PPM}
    out.update(val_a_vsim_sb01=v, val_a_vsim_frag_only=frag_only[0], params=params)
    v_in, _, _ = mrr("A", lambda f, p: score(f, p, ti, li, pi, w))
    out["val_a_vin_sb01"] = v_in
    log("Val A V-in SB-01 (same settings): MRR@25 = %.4f" % v_in)

    best_scorer = lambda f, p: score(f, p, ti, li, pi, w)  # noqa: E731
    for share in (0, 750):
        m0, c0, n0 = mrr("NP", mass_only, share)
        m1, c1, _ = mrr("NP", best_scorer, share)
        out["np%d_mass_only" % (share // 10)] = m0
        out["np%d_sb01" % (share // 10)] = m1
        out["np%d_coverage" % (share // 10)] = c1
        log("NP proxy %d%% removed (n=%d, coverage %.3f): mass-error only %.4f -> SB-01 %.4f" % (share // 10, n0, c1, m0, m1))
    out["ms_per_candidate"] = 1000 * secs / max(1, n_cand)
    out["top_settings"] = sorted(grid, reverse=True)[:10]
    json.dump(params, open(os.path.join(WORK, "sb01_params.json"), "w"), indent=1)
    json.dump(out, open(os.path.join(WORK, "sb01_eval.json"), "w"), indent=1, default=float)
    log("saved sb01_params.json and sb01_eval.json")


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "eval":
    evaluate_main()
