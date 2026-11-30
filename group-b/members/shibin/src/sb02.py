# =====================================================================================
# SB-02 (Shibin, Track 2): LEARNED BOND-BREAK WEIGHTS for in-silico fragmentation scoring
#
# SB-01 treated every bond break as equally likely. SB-02 learns which bonds really break:
#   1. Training (CPU, train split only - never Val or the 250 NP molecules): for ~30k training molecules,
#      label every bond 1 if cutting it gives a fragment seen in the molecule's spectra, else 0.
#      Fit a logistic model on 28 simple bond features (bond type, ring, ring size, atoms, carbonyl, ester/amide,
#      sugar (anomeric C-O), ring substituent, fragment size...). One model for positive, one for negative mode.
#   2. Scoring: fragment weight = p(bond) (one break) or p(b1)*p(b2) (two breaks / ring opening).
#      F_w    = share of peak intensity explained, each peak credited with the weight of its best fragment
#      F_u    = SB-01 share (unweighted)          F_miss = weight share of likely fragments NOT seen
#      final  = z(F_w) + a*z(F_u) - b*z(F_miss) - w*|ppm|/10     (tol, a, b, w tuned on Val A V-sim)
#   3. Validation uses BOTH the train-only pool and train + COCONUT (the submission pool; removed answers stay
#      reachable through COCONUT, like hidden class 2). SB-01 is re-measured in the same run as the baseline.
#
# Needs sb01.py (attach your "sb01 eval" notebook). Kaggle: CPU, Internet ON or the rdkit wheel attached.
#   eval  : !python sb02.py eval     -> sb02_model.json, sb02_eval.json (+ copies sb01.py into the output)
#   submit: !python sb02.py submit   -> submission.csv   (Internet OFF; attach the "sb02 eval" output)
# Prints aggregates only.
# =====================================================================================
import glob, itertools, json, os, shutil, sys, time
import multiprocessing as mp
import numpy as np
import pyarrow.parquet as pq

IN_ROOT = os.environ.get("CASMI_INPUT", "/kaggle/input")
WORK = os.environ.get("CASMI_WORKING", "/kaggle/working")
os.makedirs(WORK, exist_ok=True)
_here = os.path.dirname(os.path.abspath(__file__))
_sb01 = os.path.join(_here, "sb01.py") if os.path.exists(os.path.join(_here, "sb01.py")) else \
    (sorted(glob.glob(os.path.join(IN_ROOT, "**", "sb01.py"), recursive=True)) or [None])[0]
assert _sb01, "sb01.py not found - attach your 'sb01 eval' notebook as an input"
sys.path.insert(0, os.path.dirname(_sb01))
import sb01  # noqa: E402  (installs rdkit from the attached wheel if needed)
from sb01 import log, find, H, PROTON, CARRIERS, H_SHIFTS, PPM, CAP_SPECTRA, NP_LIB, ADDUCT_SHIFT  # noqa: E402
from rdkit import Chem  # noqa: E402

WORKERS = sb01.WORKERS
TOLS = (0.003, 0.005)
A_GRID, B_GRID, W_GRID = (0.0, 0.5, 1.0), (0.0, 0.25, 0.5, 1.0), (0.0, 0.5, 1.0, 2.0, 3.0, 5.0)
MAX_DEPTH2 = 120   # bridges used for two-break fragments (very large molecules: first 120)
NF = 28
_PT = Chem.GetPeriodicTable()
EL = {"C": 0, "N": 1, "O": 2, "S": 3, "P": 4, "F": 5, "Cl": 5, "Br": 5, "I": 5}  # 6 = other
MODEL = None  # {"pos": coef, "neg": coef}


# ------------------------------------------------------------------ 1. structure analysis
def _carbonyl(a):
    return a.GetSymbol() == "C" and any(b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(a).GetSymbol() == "O"
                                        for b in a.GetBonds())


def _anomeric(a):
    return a.GetSymbol() == "C" and sum(n.GetSymbol() == "O" for n in a.GetNeighbors()) >= 2


def analyse(smi):
    """Crash-proof wrapper: a structure RDKit cannot handle is skipped (scored 0), never stops the run."""
    try:
        return _analyse(smi)
    except Exception:
        return None


def _analyse(smi):
    """-> None or dict(m=fragment masses, b1, b2 = bond index per fragment (-1 = none), X = bond features (n_b, NF),
    total = whole-molecule mass). Same fragments as SB-01 (one/two non-ring single-bond breaks, ring-bond pairs)."""
    mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    n, nb = mol.GetNumAtoms(), mol.GetNumBonds()
    gm = np.array([_PT.GetMostCommonIsotopeMass(a.GetSymbol()) + a.GetTotalNumHs() * H for a in mol.GetAtoms()])
    total = gm.sum()
    M, B1, B2 = [total], [-1], [-1]
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetIdx(), b.IsInRing(), b.GetBondType() == Chem.BondType.SINGLE)
             for b in mol.GetBonds()]
    cut = [x for x in bonds if (not x[3]) and x[4]]
    cut_ids = {x[2] for x in cut}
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
    nbk = len(ub)
    w = np.bincount(blk, weights=gm, minlength=nbk)
    adj = [[] for _ in range(nbk)]
    for a, b, idx, _, _ in cut:
        adj[blk[a]].append((blk[b], idx))
        adj[blk[b]].append((blk[a], idx))
    parent, pbond = np.full(nbk, -1), np.full(nbk, -1)
    seen = np.zeros(nbk, bool)
    tin, tout, sub, tot = np.zeros(nbk, int), np.zeros(nbk, int), w.copy(), np.zeros(nbk)
    clock, order = 0, []
    for r in range(nbk):
        if seen[r]:
            continue
        stack, comp = [(r, 0)], []
        seen[r] = True
        while stack:
            v, st = stack.pop()
            if st == 0:
                tin[v] = clock
                clock += 1
                comp.append(v)
                stack.append((v, 1))
                for u, idx in adj[v]:
                    if not seen[u]:
                        seen[u] = True
                        parent[u], pbond[u] = v, idx
                        stack.append((u, 0))
            else:
                tout[v] = clock
                clock += 1
                order.append(v)
        for v in order[len(order) - len(comp):]:
            if parent[v] >= 0:
                sub[parent[v]] += sub[v]
        tot[comp] = sub[r]
    side_ratio, side_small = np.zeros(nb), np.zeros(nb)
    ch = np.array([v for v in range(nbk) if parent[v] >= 0], dtype=int)
    if len(ch):
        s, T, bid = sub[ch], tot[ch], pbond[ch]
        mn = np.minimum(s, T - s)
        side_ratio[bid], side_small[bid] = mn / T, mn < 50
        M += list(s) + list(T - s)
        B1 += list(bid) * 2
        B2 += [-1] * (2 * len(ch))
        c2 = ch[:MAX_DEPTH2]
        if len(c2) > 1:
            i, j = np.triu_indices(len(c2), 1)
            ci, cj = c2[i], c2[j]
            same = tot[ci] == tot[cj]
            ia = same & (tin[ci] < tin[cj]) & (tout[cj] < tout[ci])
            ja = same & (tin[cj] < tin[ci]) & (tout[ci] < tout[cj])
            ap = same & ~ia & ~ja
            si, sj, Tt, bi, bj = sub[ci], sub[cj], tot[ci], pbond[ci], pbond[cj]
            for mask, pieces in ((ia, (sj, si - sj, Tt - si)), (ja, (si, sj - si, Tt - sj)), (ap, (Tt - si - sj,))):
                for pc in pieces:
                    M += list(pc[mask])
                    B1 += list(bi[mask])
                    B2 += list(bj[mask])
    nbr = [[] for _ in range(n)]
    for a, b, idx, _, _ in bonds:
        nbr[a].append((b, idx))
        nbr[b].append((a, idx))
    done = set()
    for ring in mol.GetRingInfo().BondRings():
        if len(ring) > 8:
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
                for u, idx in nbr[v]:
                    if idx != b1 and idx != b2 and u not in seen_a:
                        seen_a.add(u)
                        stack.append(u)
            if len(seen_a) < n:
                m1 = gm[list(seen_a)].sum()
                M += [m1, total - m1]
                B1 += [b1, b1]
                B2 += [b2, b2]
    M = np.array(M, float)
    keep = M > 10.0
    # bond features
    ri = mol.GetRingInfo()
    X = np.zeros((nb, NF), np.float32)
    for b in mol.GetBonds():
        k, f = b.GetIdx(), X[b.GetIdx()]
        bt = b.GetBondType()
        f[{Chem.BondType.SINGLE: 0, Chem.BondType.DOUBLE: 1, Chem.BondType.TRIPLE: 2}.get(bt, 3)] = 1
        inr = b.IsInRing()
        f[4] = inr
        if inr:
            rs = ri.MinBondRingSize(k)
            f[5 + (0 if rs <= 4 else 1 if rs == 5 else 2 if rs == 6 else 3)] = 1
        f[9] = b.GetIsConjugated()
        a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
        for a in (a1, a2):
            f[10 + EL.get(a.GetSymbol(), 6)] += 1
        f[17] = a1.GetSymbol() != "C" or a2.GetSymbol() != "C"
        f[18] = (a1.GetDegree() + a2.GetDegree()) / 8.0
        f[19] = (a1.GetTotalNumHs() + a2.GetTotalNumHs()) / 6.0
        f[20] = a1.GetIsAromatic() or a2.GetIsAromatic()
        single = bt == Chem.BondType.SINGLE
        c1, c2_ = _carbonyl(a1), _carbonyl(a2)
        f[21] = single and (c1 or c2_)
        f[22] = single and ((c1 and a2.GetSymbol() in "ON") or (c2_ and a1.GetSymbol() in "ON"))
        syms = {a1.GetSymbol(), a2.GetSymbol()}
        f[23] = single and syms == {"C", "O"} and (_anomeric(a1) or _anomeric(a2))
        f[24] = (not inr) and (a1.IsInRing() or a2.IsInRing())
        f[25] = side_ratio[k]
        f[26] = side_small[k]
        f[27] = 1.0
    return {"m": M[keep], "b1": np.array(B1)[keep], "b2": np.array(B2)[keep], "X": X, "total": total}


def _offsets(adduct, positive):
    car = CARRIERS.get(adduct, [PROTON] if positive else [-PROTON])
    return (np.array(car)[:, None] + H_SHIFTS[None, :]).ravel()


def _matched(m, offs, mz, tol):
    """bool per fragment: any of its ions within tol (Da, or 10 ppm) of an observed peak."""
    if not len(mz) or not len(m):
        return np.zeros(len(m), bool)
    ps = np.sort(mz)
    ions = (m[:, None] + offs[None, :]).ravel()
    j = np.clip(np.searchsorted(ps, ions), 1, len(ps) - 1) if len(ps) > 1 else np.zeros(len(ions), int)
    d = np.minimum(np.abs(ps[j] - ions), np.abs(ps[j - 1] - ions)) if len(ps) > 1 else np.abs(ps[0] - ions)
    ok = d <= np.maximum(tol, ions * PPM * 1e-6)
    return ok.reshape(len(m), len(offs)).any(1)


# ------------------------------------------------------------------ 2. bond labels (training) and the logistic model
def _label_job(job):
    """job = (smiles, spectra) -> list of (polarity, X rows, y) for the molecule's bonds."""
    smi, spectra = job
    try:
        return _label_job_inner(smi, spectra)
    except Exception:
        return []


def _label_job_inner(smi, spectra):
    info = analyse(smi)
    if info is None or not len(info["X"]):
        return []
    out = []
    for pos in (True, False):
        sp = [s for s in spectra if s[3] == pos and len(s[0])]
        if not sp:
            continue
        hit = np.zeros(len(info["m"]), bool)
        for mz, it, adduct, p in sp:
            hit |= _matched(info["m"], _offsets(adduct, p), mz, 0.005)
        y = np.zeros(len(info["X"]), np.float32)
        b1, b2 = info["b1"][hit], info["b2"][hit]
        one = b2 < 0                      # single breaks label their bond; ring openings label both bonds
        y[b1[(b1 >= 0) & one]] = 1
        ring = (b1 >= 0) & (b2 >= 0)
        # two bridges (depth 2) are not used as labels: ambiguous which bond broke; ring pairs are
        rb = np.array([info["X"][b, 4] > 0 for b in b1[ring]], bool) if ring.any() else np.zeros(0, bool)
        y[b1[ring][rb]] = 1
        y[b2[ring][rb]] = 1
        out.append((pos, info["X"], y))
    return out


def fit_logreg(X, y, l2=1.0, iters=30):
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        g = X.T @ (p - y) + l2 * w
        Hm = (X * (p * (1 - p))[:, None]).T @ X + l2 * np.eye(X.shape[1])
        step = np.linalg.solve(Hm, g)
        w -= step
        if np.abs(step).max() < 1e-6:
            break
    return w


def auc(y, s):
    o = np.argsort(s)
    r = np.empty(len(s))
    r[o] = np.arange(1, len(s) + 1)
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / max(1, n1 * n0))


# ------------------------------------------------------------------ 3. candidate features
_ACACHE = {}


def candidate_features(info, spectra):
    """-> (len(TOLS), 3): mean over spectra of [F_w, F_u, F_miss]."""
    out, n = np.zeros((len(TOLS), 3)), 0
    if info is None or not len(info["m"]):
        return out
    m, b1, b2 = info["m"], info["b1"], info["b2"]
    for mz, it, adduct, pos in spectra:
        if not len(mz):
            continue
        p = 1 / (1 + np.exp(-(info["X"] @ MODEL["pos" if pos else "neg"])))
        wf = np.where(b1 < 0, 1.0, p[np.maximum(b1, 0)]) * np.where(b2 < 0, 1.0, p[np.maximum(b2, 0)])
        offs = _offsets(adduct, pos)
        ions = (m[:, None] + offs[None, :]).ravel()
        wi = np.repeat(wf, len(offs))
        o = np.argsort(ions, kind="stable")
        ions, wi = ions[o], wi[o]
        sw = np.sqrt(it)
        prec_ok = m < (mz.max() + 1.0) if len(mz) else np.zeros(len(m), bool)
        for t, tol in enumerate(TOLS):
            tv = np.maximum(tol, mz * PPM * 1e-6)
            lo = np.searchsorted(ions, mz - tv, "left")
            hi = np.searchsorted(ions, mz + tv, "right")
            mx = np.array([wi[a:b].max() if b > a else 0.0 for a, b in zip(lo, hi)])
            seenf = _matched(m, offs, mz, tol)
            den = wf[prec_ok].sum()
            out[t] += ((sw * mx).sum() / sw.sum(), (sw * (hi > lo)).sum() / sw.sum(),
                       (wf[prec_ok & ~seenf].sum() / den) if den > 0 else 0.0)
        n += 1
    return out / n if n else out


def _score_job(job):
    spectra, smis = job
    res = np.zeros((len(smis), len(TOLS), 3), np.float32)
    for c, s in enumerate(smis):
        info = _ACACHE.get(s)
        if info is None:
            info = analyse(s)
            if len(_ACACHE) < 3000:
                _ACACHE[s] = info
        try:
            res[c] = candidate_features(info, spectra)
        except Exception:
            res[c] = 0.0  # unusable candidate: neutral features, never stops the run
    return res


def run_parallel(fn, jobs, chunksize=4, what="jobs"):
    """Runs fn over jobs on all CPUs, logging progress about every 10% so a long run is visibly alive."""
    out, step = [], max(1, len(jobs) // 10)
    it = None
    if WORKERS > 1 and len(jobs) > 1:
        pool = mp.get_context("fork").Pool(WORKERS)
        it = pool.imap(fn, jobs, chunksize=chunksize)
    else:
        pool, it = None, map(fn, jobs)
    for i, r in enumerate(it, 1):
        out.append(r)
        if i % step == 0 or i == len(jobs):
            log("  %s: %d of %d done" % (what, i, len(jobs)))
    if pool is not None:
        pool.close()
        pool.join()
    return out


def zs(v):
    return (v - v.mean()) / (v.std() + 1e-9) if len(v) > 1 else np.zeros_like(v)


def sb02_score(f, ppm, ti, a, b, w):
    return zs(f[:, ti, 0]) + a * zs(f[:, ti, 1]) - b * zs(f[:, ti, 2]) - w * np.abs(ppm) / 10.0


def sb01_score(f, ppm):  # SB-01 as submitted: tol 0.005, power 0.5, lambda 0, w 2.0
    return zs(f[:, TOLS.index(0.005), 1]) - 2.0 * np.abs(ppm) / 10.0


# ------------------------------------------------------------------ 4. pool (train + external)
def build_pool(train_path):
    """Train structures + external pool (COCONUT): train wins on a key collision, external deduplicated by tautomer
    key when it has one. Returns keys, smiles, mass, is_train, train_also_in_external."""
    k, s, m = sb01.load_train_pool(train_path)
    is_tr = np.ones(len(k), bool)
    ext_path = find("coconut_pool.parquet") or find("sb_coconut_pool.parquet")
    in_ext = np.zeros(len(k), bool)
    if ext_path and os.environ.get("SB_EXTERNAL", "1") == "1":
        e = pq.read_table(ext_path)
        ek = np.array(e["inchikey14"].to_pylist(), dtype=object)
        es = np.array(e["smiles"].to_pylist(), dtype=object)
        em = e["mass"].to_numpy(zero_copy_only=False).astype(float)
        et = np.array(e["tkey"].to_pylist(), dtype=object) if "tkey" in e.column_names else ek
        tr = set(k.tolist())
        ek_set = set(ek.tolist())
        in_ext = np.array([x in ek_set for x in k.tolist()], bool)  # set lookup (np.isin on text is extremely slow)
        seen, keep = set(), []
        for j in range(len(ek)):
            if not np.isfinite(em[j]) or not isinstance(es[j], str) or ek[j] in tr or et[j] in tr or et[j] in seen:
                continue
            seen.add(et[j])
            keep.append(j)
        keep = np.array(keep, dtype=int)
        k, s, m = np.concatenate([k, ek[keep]]), np.concatenate([s, es[keep]]), np.concatenate([m, em[keep]])
        is_tr = np.concatenate([is_tr, np.zeros(len(keep), bool)])
        in_ext = np.concatenate([in_ext, np.zeros(len(keep), bool)])
        log("external pool %s: %d of %d added" % (os.path.basename(ext_path), len(keep), len(ek)))
    o = np.lexsort((k, m))
    return k[o], s[o], m[o], is_tr[o], in_ext[o], ext_path


def read_spectra(train_path, want):
    """want: dict key -> (tag list, lib filter or None). Returns {(tag, key): [(mz, it, prec, adduct, pos)]}."""
    out = {}
    cols = ["inchikey14", "ingest_lib", "adduct", "ionization_mode", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    for b in pq.ParquetFile(train_path).iter_batches(batch_size=100000, columns=cols):
        kk = b.column("inchikey14").to_numpy(zero_copy_only=False)
        lib = b.column("ingest_lib").to_numpy(zero_copy_only=False)
        rows = [i for i in range(len(kk)) if kk[i] in want]
        if not rows:
            continue
        ad = b.column("adduct").to_numpy(zero_copy_only=False)
        mo = b.column("ionization_mode").to_numpy(zero_copy_only=False)
        pr = b.column("precursor_mz").to_numpy(zero_copy_only=False)
        mzs, its = b.column("ms2_mzs"), b.column("ms2_normalized_intensities")
        for i in rows:
            for tag, libf, cap in want[kk[i]]:
                if libf and lib[i] != libf:
                    continue
                lst = out.setdefault((tag, kk[i]), [])
                if len(lst) < cap and ad[i] in ADDUCT_SHIFT and pr[i] is not None and np.isfinite(pr[i]):
                    lst.append((np.asarray(mzs[i].values), np.asarray(its[i].values), float(pr[i]), ad[i], mo[i] == "positive"))
    return out


# ------------------------------------------------------------------ 5. EVAL: train the bond model, validate, tune
def evaluate_main():
    global MODEL
    N_TRAIN, N_VAL = int(os.environ.get("SB_TRAIN_N", 30000)), int(os.environ.get("SB_VAL_N", 1000))
    TRAIN = find("train.parquet")
    assert TRAIN, "attach the competition data"
    meta = pq.read_table(TRAIN, columns=["inchikey14", "ingest_lib", "normalized_smiles"])
    keys_all = meta["inchikey14"].to_numpy(zero_copy_only=False)
    libs = meta["ingest_lib"].to_numpy(zero_copy_only=False)
    smi_all = meta["normalized_smiles"].to_numpy(zero_copy_only=False)
    uk, first = np.unique(keys_all, return_index=True)
    smi_of = dict(zip(uk, smi_all[first]))
    np_keys = set(keys_all[libs == NP_LIB])
    del meta
    va = sorted({k for k in uk if sb01.val_part(k) == "A"}, key=lambda k: sb01._h("sb01-sample:", k))[:N_VAL]
    tr = sorted({k for k in uk if sb01.assign_split(k) == "train" and k not in np_keys},
                key=lambda k: sb01._h("sb02-train:", k))[:N_TRAIN]
    vsim_drop = set(k for k in uk if sb01.assign_split(k) == "val" and sb01.vsim_removed(k))
    np75_drop = set(k for k in np_keys if sb01.proxy_removed(k, 750))
    log("bond-model training molecules: %d (train split only, no val, no NP); Val A sample %d; NP %d" % (len(tr), len(va), len(np_keys)))

    want = {}
    for k in tr:
        want.setdefault(k, []).append(("T", None, 5))
    for k in va:
        want.setdefault(k, []).append(("A", None, CAP_SPECTRA))
    for k in np_keys:
        want.setdefault(k, []).append(("NP", NP_LIB, CAP_SPECTRA))
    spec = read_spectra(TRAIN, want)
    log("spectra loaded for %d molecule sets" % len(spec))

    # --- 5a. bond labels + logistic model (90% fit / 10% held out by molecule)
    tr_keys = [k for k in tr if ("T", k) in spec]
    jobs = [(smi_of[k], [(*sb01.prep_peaks(m, i, p), a, pos) for m, i, p, a, pos in spec[("T", k)]]) for k in tr_keys]
    lab = run_parallel(_label_job, jobs, chunksize=16, what="bond labels")
    hold = np.array([sb01._h("sb02-hold:", k) % 10 == 0 for k in tr_keys])
    MODEL, model_info = {}, {}
    for pol in ("pos", "neg"):
        Xf, yf, Xh, yh = [], [], [], []
        for h, rows in zip(hold, lab):
            for pos, X, y in rows:
                if pos == (pol == "pos"):
                    (Xh if h else Xf).append(X)
                    (yh if h else yf).append(y)
        if not Xf:
            MODEL[pol] = np.zeros(NF)
            MODEL[pol][-1] = -1.0
            continue
        Xf, yf = np.concatenate(Xf).astype(float), np.concatenate(yf).astype(float)
        coef = fit_logreg(Xf, yf)
        MODEL[pol] = coef
        if Xh:
            Xh, yh = np.concatenate(Xh).astype(float), np.concatenate(yh).astype(float)
            ph = 1 / (1 + np.exp(-(Xh @ coef)))
            model_info[pol] = {"fit_bonds": int(len(yf)), "base_rate": float(yf.mean()), "holdout_bonds": int(len(yh)),
                               "holdout_auc": auc(yh, ph),
                               "holdout_logloss": float(-np.mean(yh * np.log(ph + 1e-9) + (1 - yh) * np.log(1 - ph + 1e-9)))}
            log("bond model %s: %d bonds, %.1f%% observed; held-out AUC %.3f" % (
                pol, len(yf), 100 * yf.mean(), model_info[pol]["holdout_auc"]))

    # --- 5b. candidates (window over train + COCONUT), features
    pool_key, pool_smi, pool_mass, is_tr, in_ext, ext_path = build_pool(TRAIN)
    log("pool: %d structures (%d train); scoring the Val A and NP candidates next (about 10-20 min)" % (len(pool_key), is_tr.sum()))
    qs, jobs = [], []
    for (tag, k), lst in spec.items():
        if tag == "T":
            continue
        nm = sb01.neutral_mass([s[2] for s in lst], [s[3] for s in lst])
        if nm is None:
            continue
        lo, hi = sb01.window(pool_mass, nm)
        cand = np.arange(lo, hi)
        qs.append((tag, k, cand, np.abs(nm - pool_mass[cand]) / pool_mass[cand] * 1e6))
        jobs.append(([(*sb01.prep_peaks(m, i, p), a, pos) for m, i, p, a, pos in lst], list(pool_smi[cand])))
    t0 = time.time()
    feats = run_parallel(_score_job, jobs, what="candidate scoring")
    n_c = sum(len(q[2]) for q in qs)
    log("features: %d molecules, %d candidate scorings, %.1f ms per candidate (wall, %d workers)" % (
        len(qs), n_c, 1000 * (time.time() - t0) / max(1, n_c), WORKERS))
    need = np.unique(np.concatenate([q[2] for q in qs]))
    TK = dict(zip(need.tolist(), sb01.tautomer_keys(pool_smi[need], pool_key[need])))
    pos_of = {k: i for i, k in enumerate(pool_key)}
    log("tautomer keys: %d candidates" % len(need))

    # --- 5c. precompute every evaluation setting once (fast grid)
    def setting(tag, pool, drop):
        rows = []
        for (t, k, cand, ppm), f in zip(qs, feats):
            if t != tag:
                continue
            keep = np.ones(len(cand), bool)
            if pool == "train":
                keep &= is_tr[cand]
            if drop:  # removed answers leave the TRAIN pool; with COCONUT they stay reachable if COCONUT has them
                gone = np.array([pool_key[c] in drop for c in cand], bool)
                keep &= ~(gone & (~in_ext[cand] | (pool == "train")) & is_tr[cand])
            c = cand[keep]
            tks = np.array([TK[i] for i in c], dtype=object)
            truth = TK.get(pos_of.get(k), k)
            rows.append((c, tks, tks == truth, f[keep], ppm[keep]))
        return rows

    def mrr(rows, scorer):
        rr, cov = [], []
        for c, tks, hitm, f, ppm in rows:
            cov.append(hitm.any())
            if not len(c) or not hitm.any():
                rr.append(0.0)
                continue
            order = np.lexsort((pool_key[c], ppm, -scorer(f, ppm)))
            seen, r = set(), 0
            for i in order:
                if tks[i] in seen:
                    continue
                seen.add(tks[i])
                r += 1
                if hitm[i]:
                    rr.append(1.0 / r)
                    break
                if r == 25:
                    rr.append(0.0)
                    break
            else:
                rr.append(0.0)
        return float(np.mean(rr)), float(np.mean(cov)), len(rr)

    S = {("A", "coco"): setting("A", "coco", vsim_drop), ("A", "train"): setting("A", "train", vsim_drop),
         ("NP0", "coco"): setting("NP", "coco", None), ("NP0", "train"): setting("NP", "train", None),
         ("NP75", "coco"): setting("NP", "coco", np75_drop), ("NP75", "train"): setting("NP", "train", np75_drop)}
    mass_only = lambda f, p: -np.abs(p)  # noqa: E731
    best, grid = None, []
    for ti, a, b, w in itertools.product(range(len(TOLS)), A_GRID, B_GRID, W_GRID):
        v, _, _ = mrr(S[("A", "coco")], lambda f, p: sb02_score(f, p, ti, a, b, w))
        grid.append((v, TOLS[ti], a, b, w))
        if best is None or v > best[0]:
            best = (v, ti, a, b, w)
    v, ti, a, b, w = best
    params = {"tol": TOLS[ti], "tol_index": ti, "a": a, "b": b, "w": w}
    log("SB-02 tuned on Val A V-sim (train + COCONUT pool): tol %.3f, a %.1f, b %.2f, w %.1f -> %.4f" % (TOLS[ti], a, b, w, v))
    sb02 = lambda f, p: sb02_score(f, p, ti, a, b, w)  # noqa: E731
    out = {"params": params, "bond_model": model_info, "pool": int(len(pool_key)), "external": os.path.basename(ext_path or "none")}
    log("%-22s %-14s %10s %10s %10s %9s" % ("set", "pool", "mass-only", "SB-01", "SB-02", "coverage"))
    for (sname, pool), rows in S.items():
        m0, cov, n = mrr(rows, mass_only)
        m1, _, _ = mrr(rows, sb01_score)
        m2, _, _ = mrr(rows, sb02)
        label = {"A": "Val A V-sim", "NP0": "NP proxy 0%", "NP75": "NP proxy 75%"}[sname]
        log("%-22s %-14s %10.4f %10.4f %10.4f %9.3f   (n=%d)" % (label, "train+COCONUT" if pool == "coco" else "train only",
                                                              m0, m1, m2, cov, n))
        out["%s_%s" % (sname, pool)] = {"mass_only": m0, "sb01": m1, "sb02": m2, "coverage": cov, "n": n}
    out["top_settings"] = sorted(grid, reverse=True)[:10]
    json.dump({"pos": MODEL["pos"].tolist(), "neg": MODEL["neg"].tolist(), "params": params, "nf": NF},
              open(os.path.join(WORK, "sb02_model.json"), "w"), indent=1)
    json.dump(out, open(os.path.join(WORK, "sb02_eval.json"), "w"), indent=1, default=float)
    if os.path.abspath(_sb01) != os.path.abspath(os.path.join(WORK, "sb01.py")):
        shutil.copy(_sb01, os.path.join(WORK, "sb01.py"))  # so the submission notebook needs only this output
    log("saved sb02_model.json, sb02_eval.json (+ sb01.py)")


# ------------------------------------------------------------------ 6. SUBMIT: hidden test -> submission.csv
def submit_main():
    global MODEL
    import csv
    SUB = os.path.join(WORK, "submission.csv")
    if os.path.exists(SUB):
        os.remove(SUB)
    J = json.load(open(find("sb02_model.json")))
    MODEL = {"pos": np.array(J["pos"]), "neg": np.array(J["neg"])}
    P = J["params"]
    log("SB-02 settings:", json.dumps(P))
    pool_key, pool_smi, pool_mass, is_tr, _, ext_path = build_pool(find("train.parquet"))
    log("pool: %d structures (%d train), external: %s" % (len(pool_key), is_tr.sum(), ext_path))
    te = pq.read_table(find("test.parquet"), columns=["molecule_id", "adduct", "ionization_mode", "precursor_mz",
                                                     "ms2_mzs", "ms2_normalized_intensities"])
    mid = te["molecule_id"].to_numpy(zero_copy_only=False)
    ids = list(dict.fromkeys(m for m in mid if m is not None))
    ad, mo = te["adduct"].to_numpy(zero_copy_only=False), te["ionization_mode"].to_numpy(zero_copy_only=False)
    pr = te["precursor_mz"].to_numpy(zero_copy_only=False)
    mzs, its = te["ms2_mzs"], te["ms2_normalized_intensities"]
    spec = {m: [] for m in ids}
    for i in range(len(mid)):
        if mid[i] is None or len(spec[mid[i]]) >= CAP_SPECTRA or pr[i] is None or not np.isfinite(pr[i]):
            continue
        spec[mid[i]].append((np.asarray(mzs[i].values), np.asarray(its[i].values), float(pr[i]), ad[i], mo[i] == "positive"))
    meta, jobs = [], []
    for m in ids:
        lst = spec[m]
        nm = sb01.neutral_mass([s[2] for s in lst], [s[3] for s in lst])
        if nm is None and lst:
            nm = float(np.median([s[2] - (PROTON if s[4] else -PROTON) for s in lst]))
        if nm is None:
            meta.append((m, None, np.zeros(0, int), np.zeros(0)))
            jobs.append(([], []))
            continue
        lo, hi = sb01.window(pool_mass, nm)
        cand = np.arange(lo, hi)
        meta.append((m, nm, cand, np.abs(nm - pool_mass[cand]) / pool_mass[cand] * 1e6))
        jobs.append(([(*sb01.prep_peaks(a, b, p), adu, pos) for a, b, p, adu, pos in lst], list(pool_smi[cand])))
    sizes = np.array([len(x[2]) for x in meta])
    log("test: %d molecules; candidates median %g, max %d, none %d" % (len(ids), np.median(sizes), sizes.max(), (sizes == 0).sum()))
    feats = run_parallel(_score_job, jobs, what="candidate scoring")
    log("features done")
    need = np.unique(np.concatenate([x[2] for x in meta] + [np.zeros(0, int)]))
    TK = dict(zip(need.tolist(), sb01.tautomer_keys(pool_smi[need], pool_key[need])))
    n_short = 0
    with open(SUB, "w", newline="") as fh:
        wr = csv.writer(fh, lineterminator="\n")
        wr.writerow(["molecule_id", "smiles"])
        for (m, nm, cand, ppm), f in zip(meta, feats):
            out = []
            if len(cand):
                sc = np.nan_to_num(sb02_score(f, ppm, P["tol_index"], P["a"], P["b"], P["w"]), nan=-1e9)
                order = np.lexsort((pool_key[cand], ppm, -sc))
                out = [cand[i] for i in sb01.ranked_unique(order, [TK[i] for i in cand])]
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
            wr.writerow([m, ";".join(list(dict.fromkeys(pool_smi[j] for j in out))[:25])])
    json.dump({"params": P, "rows": len(ids), "filled_rows": n_short, "pool": int(len(pool_key)),
               "external": os.path.basename(ext_path or "none"), "seconds": round(time.time() - sb01.T0)},
              open(os.path.join(WORK, "sb02_status.json"), "w"), indent=1)
    log("wrote %s: %d rows (%d filled to 25)" % (SUB, len(ids), n_short))


if __name__ == "__main__" and len(sys.argv) > 1:
    {"eval": evaluate_main, "submit": submit_main}[sys.argv[1]]()
