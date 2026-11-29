# %% [markdown]
# # CASMI26 | Sree: Learning-to-Rank over Library Candidates (Group 12)
# **Owner:** Sree Datta Bachampally. **Role in proposal:** features, experiment log, boosted ranker, second feature set.
#
# Pipeline: (1) curate train spectra into a reference library, (2) build a candidate pool per test molecule from
# train structures within a ppm window of the neutral mass, (3) compute spectrum-to-candidate features,
# (4) train a LightGBM ranker on simulated queries (leave-own-library-out), (5) rank and write `submission.csv`.
#
# Switch architectures with `EXP` below. Each EXP is committed as its own notebook version and submitted.
#
# | EXP | Model | Features |
# |---|---|---|
# | `A_lambdarank_fs1` | LightGBM LambdaRank | FS1: spectral similarity + mass + library priors |
# | `B_lambdarank_fs12` | LightGBM LambdaRank | FS1 + FS2: formula chemistry, neutral-loss, timsTOF and CE-matched similarity |
# | `C_binary_fs12` | LightGBM binary (pointwise) | FS1 + FS2 |

# %%
EXP = 'B_lambdarank_fs12'          # 'A_lambdarank_fs1' | 'B_lambdarank_fs12' | 'C_binary_fs12'
SEED = 42
PPM_WINDOW = 10.0                  # candidate pool: |cand mass - neutral mass| <= PPM_WINDOW
MAX_CAND = 300                     # keep at most this many candidates per molecule (closest mass first)
LIB_PER_KEY = 3                    # library spectra kept per (structure, adduct)
BIN_W = 0.02                       # Da, bin width for sparse cosine
MAX_PEAKS = 64
REL_FLOOR = 0.01                   # drop peaks below 1% of base peak
N_TRAIN_Q = {'enveda-180': 2500, 'gnps': 700, 'riken': 700, 'massbank': 300, 'mona': 300}
N_ENT_TOP = 30                     # entropy similarity computed for top-N library rows per query spectrum
TIME_LIMIT_H = 8.0

import os, re, time, json, math, gc, warnings
from pathlib import Path
from collections import defaultdict
import numpy as np, pandas as pd, pyarrow.parquet as pq
import scipy.sparse as sp
import lightgbm as lgb
warnings.filterwarnings('ignore')
T0 = time.time()
rng = np.random.default_rng(SEED)
FS2 = EXP.endswith('fs12')
OBJ = 'binary' if EXP.startswith('C_') else 'lambdarank'

def elapsed(): return f'{(time.time()-T0)/60:.1f} min'

CANDS = [Path('/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra'),
         Path('/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra'),
         Path('/kaggle/input/enveda-casmi26-molecule-id-mass-spectra'),
         Path(os.environ.get('CASMI_DATA', 'data'))]
COMP = next(p for p in CANDS if (p / 'sample_submission.csv').is_file())
OUT = Path('/kaggle/working') if Path('/kaggle/working').is_dir() else Path('.')
print('data:', COMP, '| EXP:', EXP)

# %% [markdown]
# ## 1. Chemistry helpers: adduct to neutral mass, formula to monoisotopic mass

# %%
PROTON = 1.007276
ADDUCT_SHIFT = {   # neutral M = precursor_mz - shift   (all z = 1)
    '[M+H]+': PROTON, '[M+NH4]+': 18.033823, '[M-H2O+H]+': PROTON - 18.010565,
    '[M-2H2O+H]+': PROTON - 36.021130, '[M+Na]+': 22.989218, '[M+K]+': 38.963158,
    '[M-H]-': -PROTON, '[M-H2O-H]-': -PROTON - 18.010565, '[M+CH2O2-H]-': 44.998203,
    '[M+Cl]-': 34.969402}
ADDUCTS = list(ADDUCT_SHIFT)
MONO = {'C': 12.0, 'H': 1.0078250319, 'N': 14.0030740052, 'O': 15.9949146221, 'S': 31.97207069,
        'P': 30.97376151, 'F': 18.99840320, 'Cl': 34.96885271, 'Br': 78.9183376, 'I': 126.904468,
        'Si': 27.9769265327, 'Na': 22.98976966, 'K': 38.9637069, 'B': 11.0093055, 'Se': 79.9165218,
        'As': 74.9215964, 'Fe': 55.9349421, 'Co': 58.9332002, 'Mg': 23.98504187, 'Ca': 39.9625912,
        'Zn': 63.9291466, 'Cu': 62.9296011, 'Li': 7.0160040, 'Al': 26.98153844, 'Sn': 119.9021966,
        'Hg': 201.970617, 'Pt': 194.964774, 'Ge': 73.9211782, 'Te': 129.9062228, 'Gd': 157.924101,
        'Mn': 54.9380496, 'Ni': 57.9353479, 'Cr': 51.9405119, 'Ti': 47.9479471, 'V': 50.9439637,
        'Bi': 208.980383, 'Au': 196.966552, 'Ag': 106.905093, 'Sb': 120.9038180, 'Ru': 101.9043495,
        'Rh': 102.905504, 'Pd': 105.903483, 'W': 183.950933, 'Mo': 97.9054078, 'Ba': 137.905241,
        'Sr': 87.9056143, 'Cs': 132.905447, 'Rb': 84.9117893, 'Zr': 89.9047037, 'Tl': 204.974412,
        'Pb': 207.976636, 'Ga': 68.925581, 'In': 114.903878, 'Cd': 113.903358, 'D': 2.0141017780}
TOK = re.compile(r'([A-Z][a-z]?)(\d*)')

def parse_formula(f):
    if not isinstance(f, str): return None
    f = f.strip().rstrip('+-')
    if not f or not re.fullmatch(r'([A-Z][a-z]?\d*)+', f): return None
    c = defaultdict(int)
    for el, n in TOK.findall(f):
        if el not in MONO: return None
        c[el] += int(n) if n else 1
    return dict(c)

def formula_mass(c): return sum(MONO[e] * n for e, n in c.items())

def neutral_mass(mz, adduct):
    s = ADDUCT_SHIFT.get(adduct)
    return None if s is None else float(mz) - s

assert abs(neutral_mass(181.0495, '[M+H]+') - formula_mass(parse_formula('C9H8O4'))) < 0.001  # aspirin

# %% [markdown]
# ## 2. Spectrum preprocessing and similarity
# Curation follows the host's guidance: drop peaks above the precursor, 1% relative floor, keep top 64 peaks,
# square-root intensities for cosine. Entropy similarity (Li et al., Nat. Methods 2021) is implemented in NumPy
# because notebooks run without internet, so `ms_entropy` cannot be pip-installed.

# %%
def clean_peaks(mz, it, prec):
    mz = np.asarray(mz, np.float64); it = np.asarray(it, np.float64)
    if mz.size == 0: return mz, it
    keep = (mz <= prec - 1.6) & (it >= REL_FLOOR * it.max()) & np.isfinite(mz)
    mz, it = mz[keep], it[keep]
    if mz.size > MAX_PEAKS:
        top = np.argsort(-it)[:MAX_PEAKS]; mz, it = mz[top], it[top]
    o = np.argsort(mz)
    return mz[o], it[o]

def _H(p): p = p[p > 0]; return float(-(p * np.log(p)).sum())

def _weight(p):
    h = _H(p)
    if h < 3:
        p = p ** (0.25 + h * 0.25); p = p / p.sum()
    return p

def entropy_sim(mza, ita, mzb, itb, tol=0.02):
    """Weighted spectral entropy similarity in [0,1]; also returns matched peak count."""
    if mza.size == 0 or mzb.size == 0: return 0.0, 0
    pa = _weight(ita / ita.sum()); pb = _weight(itb / itb.sum())
    j = np.searchsorted(mzb, mza)
    jr = np.clip(j, 0, mzb.size - 1); jl = np.clip(j - 1, 0, mzb.size - 1)
    dr = np.abs(mzb[jr] - mza); dl = np.abs(mzb[jl] - mza)
    best = np.where(dl < dr, jl, jr)
    best = np.where(np.minimum(dl, dr) <= tol, best, -1)
    m = best >= 0
    if not m.any(): return 0.0, 0
    ia, ib = np.flatnonzero(m), best[m]
    _, first = np.unique(ib, return_index=True)          # one-to-one matches
    ia, ib = ia[first], ib[first]
    a, b = pa[ia] / 2, pb[ib] / 2
    # only matched peaks change the merged entropy
    gain = ((a + b) * np.log(a + b) - a * np.log(a) - b * np.log(b)).sum()
    return float(gain / math.log(4)), int(ia.size)

def binned_vec(mz, it, n_bins, sqrt=True):
    b = np.floor(mz / BIN_W).astype(np.int64)
    ok = (b >= 0) & (b < n_bins)
    v = np.sqrt(it[ok]) if sqrt else it[ok]
    return b[ok], v

N_BINS = int(2000 / BIN_W)

def to_csr(peaks, n_bins=N_BINS, neutral_loss=False):
    rows, cols, vals = [], [], []
    for r, (mz, it, prec) in enumerate(peaks):
        if neutral_loss:
            mz = prec - mz; o = np.argsort(mz); mz, it = mz[o], it[o]
        b, v = binned_vec(mz, it, n_bins)
        n = np.sqrt((v ** 2).sum()) or 1.0
        rows.append(np.full(b.size, r)); cols.append(b); vals.append(v / n)
    if not rows: return sp.csr_matrix((0, n_bins))
    M = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(len(peaks), n_bins))
    M.sum_duplicates(); return M

# %% [markdown]
# ## 3. Load train metadata and build the reference library + structure table

# %%
META = ['spectrum_id', 'molecule_id', 'adduct', 'ionization_mode', 'precursor_mz', 'collision_energy_ev',
        'base_peak_intensity', 'normalized_smiles', 'inchikey14', 'molecular_formula', 'ingest_lib',
        'precursor_error_ppm', 'num_peaks', 'instrument_type']
tr_file = pq.ParquetFile(COMP / 'train.parquet')
have = set(tr_file.schema_arrow.names)
meta = pd.read_parquet(COMP / 'train.parquet', columns=[c for c in META if c in have])
meta['row'] = np.arange(len(meta))
print('train columns:', list(meta.columns))
if 'num_peaks' not in meta: meta['num_peaks'] = 0
print('train spectra', len(meta), '| structures', meta.inchikey14.nunique(), '|', elapsed())

def ce_mean(v):
    try:
        a = np.atleast_1d(np.asarray(v, float)); return float(np.nanmean(a)) if a.size else np.nan
    except Exception: return np.nan
meta['ce'] = meta.collision_energy_ev.map(ce_mean) if 'collision_energy_ev' in meta else np.nan
meta['tims'] = meta.ingest_lib.isin(['enveda-180', 'enveda-np-examples'])

# structure table: one row per inchikey14
st = (meta.groupby('inchikey14', sort=False)
          .agg(smiles=('normalized_smiles', 'first'), formula=('molecular_formula', 'first'),
               n_spec=('row', 'size'), n_libs=('ingest_lib', 'nunique'),
               libs=('ingest_lib', lambda s: '|'.join(sorted(set(s))))).reset_index())
st['fc'] = st.formula.map(parse_formula)
st = st[st.fc.notna()].reset_index(drop=True)
st['mass'] = st.fc.map(formula_mass)
st['only_e180'] = st.libs.eq('enveda-180')
st['in_np_lib'] = st.libs.str.contains('gnps|riken|enveda-np-examples|massbank|mona|msdial|spectraverse')
st = st.sort_values('mass').reset_index(drop=True)
ST_MASS = st.mass.values
IK_TO_ST = dict(zip(st.inchikey14, st.index))
print('structures with parsable formula', len(st), '|', elapsed())

# library rows: adducts seen in test only, sane precursor error, best LIB_PER_KEY spectra per (structure, adduct)
lib = meta[meta.adduct.isin(ADDUCTS) & meta.inchikey14.isin(IK_TO_ST)].copy()
if 'precursor_error_ppm' in lib:
    lib = lib[lib.precursor_error_ppm.abs().fillna(0) <= 20]
lib['q'] = lib.tims.astype(int) * 1000 + lib.num_peaks.fillna(0).clip(0, 500)
lib = lib.sort_values('q', ascending=False).groupby(['inchikey14', 'adduct'], sort=False).head(LIB_PER_KEY)
lib = lib.sort_values('row').reset_index(drop=True)
print('library spectra kept', len(lib), '|', elapsed())

def read_peaks(rows):
    """Read peak arrays for selected train row indices, by row group, to bound memory."""
    rows = np.sort(np.asarray(rows)); out = {}
    starts = np.cumsum([0] + [tr_file.metadata.row_group(i).num_rows for i in range(tr_file.num_row_groups)])
    for g in range(tr_file.num_row_groups):
        sel = rows[(rows >= starts[g]) & (rows < starts[g + 1])]
        if sel.size == 0: continue
        t = tr_file.read_row_group(g, columns=['ms2_mzs', 'ms2_normalized_intensities'])
        t = t.take(sel - starts[g]).to_pydict()
        for r, a, b in zip(sel, t['ms2_mzs'], t['ms2_normalized_intensities']): out[int(r)] = (a, b)
    return out

pk = read_peaks(lib.row.values)
LIB_PEAKS = [clean_peaks(*pk[r], p) + (p,) for r, p in zip(lib.row.values, lib.precursor_mz.values)]
del pk; gc.collect()
LIB_M = to_csr(LIB_PEAKS)
LIB_NL = to_csr(LIB_PEAKS, neutral_loss=True) if FS2 else None
LIB_ST = lib.inchikey14.map(IK_TO_ST).values
LIB_LIB = lib.ingest_lib.values; LIB_ADD = lib.adduct.values
LIB_MODE = lib.ionization_mode.values; LIB_CE = lib.ce.values; LIB_TIMS = lib.tims.values
ST_LIBROWS = defaultdict(list)
for i, s in enumerate(LIB_ST): ST_LIBROWS[s].append(i)
print('library matrix', LIB_M.shape, LIB_M.nnz, '|', elapsed())

# %% [markdown]
# ## 4. Candidate generation and features
# For each molecule: neutral mass = median over spectra of (precursor - adduct shift). Candidates are train
# structures inside the ppm window. In training queries, the library spectra of the true structure that come from
# the same source library as the query are hidden (leave-own-library-out), so the model does not learn to trust
# a perfect self-match.

# %%
def featurize(spectra, exclude=None):
    """spectra: DataFrame for one molecule. exclude: (struct_idx, ingest_lib) to hide. Returns candidate frame."""
    nm = [neutral_mass(m, a) for m, a in zip(spectra.precursor_mz, spectra.adduct)]
    nm = np.array([x for x in nm if x is not None])
    if nm.size == 0: return None
    M = float(np.median(nm))
    lo, hi = np.searchsorted(ST_MASS, [M * (1 - PPM_WINDOW * 1e-6), M * (1 + PPM_WINDOW * 1e-6)])
    cand = np.arange(lo, hi)
    if cand.size == 0: return None
    if cand.size > MAX_CAND:
        cand = cand[np.argsort(np.abs(ST_MASS[cand] - M))[:MAX_CAND]]
    rows = np.array([r for c in cand for r in ST_LIBROWS.get(c, [])], dtype=np.int64)
    if exclude is not None and rows.size:
        rows = rows[~((LIB_ST[rows] == exclude[0]) & (LIB_LIB[rows] == exclude[1]))]
    qpeaks = [clean_peaks(a, b, p) + (p,) for a, b, p in
              zip(spectra.ms2_mzs, spectra.ms2_normalized_intensities, spectra.precursor_mz)]
    nq = len(qpeaks)
    F = {k: np.zeros((nq, cand.size)) for k in ['cos', 'cos_same', 'ent', 'nmatch', 'nl', 'cos_tims', 'cos_ce']}
    pos = {c: i for i, c in enumerate(cand)}
    if rows.size:
        Q = to_csr(qpeaks); S = (LIB_M[rows] @ Q.T).toarray()            # rows x nq cosine
        NL = (LIB_NL[rows] @ to_csr(qpeaks, neutral_loss=True).T).toarray() if FS2 else None
        cidx = np.array([pos[s] for s in LIB_ST[rows]])
        for j, row in enumerate(spectra.itertuples(index=False)):
            same_mode = LIB_MODE[rows] == row.ionization_mode
            s = np.where(same_mode, S[:, j], 0)
            np.maximum.at(F['cos'][j], cidx, s)
            np.maximum.at(F['cos_same'][j], cidx, np.where(LIB_ADD[rows] == row.adduct, s, 0))
            if FS2:
                np.maximum.at(F['nl'][j], cidx, np.where(same_mode, NL[:, j], 0))
                np.maximum.at(F['cos_tims'][j], cidx, np.where(LIB_TIMS[rows], s, 0))
                qce = ce_mean(row.collision_energy_ev)
                ce_ok = np.abs(LIB_CE[rows] - qce) <= 15 if np.isfinite(qce) else np.zeros(rows.size, bool)
                np.maximum.at(F['cos_ce'][j], cidx, np.where(ce_ok, s, 0))
            mzq, itq, _ = qpeaks[j]
            for r in np.argsort(-s)[:N_ENT_TOP]:
                if s[r] <= 0: break
                mzl, itl, _ = LIB_PEAKS[rows[r]]
                e, nmt = entropy_sim(mzq, itq, mzl, itl)
                c = cidx[r]
                if e > F['ent'][j, c]: F['ent'][j, c] = e
                if nmt > F['nmatch'][j, c]: F['nmatch'][j, c] = nmt
    d = pd.DataFrame({'st': cand})
    for k in ['cos', 'cos_same', 'ent']:
        d[k + '_max'] = F[k].max(0); d[k + '_mean'] = F[k].mean(0)
    d['n_q_hit'] = (F['cos'] > 0.5).sum(0)
    d['has_spec'] = np.isin(cand, LIB_ST[rows]) if rows.size else False
    d['ppm'] = (ST_MASS[cand] - M) / M * 1e6; d['abs_ppm'] = d.ppm.abs()
    d['log_nspec'] = np.log1p(st.n_spec.values[cand]); d['n_libs'] = st.n_libs.values[cand]
    d['only_e180'] = st.only_e180.values[cand].astype(int); d['in_np_lib'] = st.in_np_lib.values[cand].astype(int)
    d['pool'] = cand.size; d['nq'] = nq; d['mass'] = M
    best = d[['cos_max', 'ent_max']].max(1)
    d['gap_best'] = best.max() - best; d['rank_ent'] = d.ent_max.rank(ascending=False)
    if FS2:
        for k in ['nl', 'cos_tims', 'cos_ce']: d[k + '_max'] = F[k].max(0)
        d['nmatch_max'] = F['nmatch'].max(0)
        fc = st.fc.values[cand]
        for el in ['C', 'H', 'N', 'O', 'S', 'P', 'Cl', 'Br', 'F']:
            d['n_' + el] = [f.get(el, 0) for f in fc]
        C = d.n_C.clip(lower=1)
        d['dbe'] = d.n_C - (d.n_H + d.n_Cl + d.n_Br + d.n_F) / 2 + d.n_N / 2 + 1
        d['o_c'] = d.n_O / C; d['h_c'] = d.n_H / C; d['n_c'] = d.n_N / C
        d['halogen'] = ((d.n_Cl + d.n_Br + d.n_F) > 0).astype(int)
    return d

FEATS = None   # set after first featurize

# %% [markdown]
# ## 5. Simulated training queries (molecule-level split)
# Validation = `enveda-np-examples` (same instrument and pipeline as the hidden test, natural products).
# Training = molecules sampled from other libraries, with test-set adducts only.

# %%
qmeta = meta[meta.adduct.isin(ADDUCTS) & meta.inchikey14.isin(IK_TO_ST)]
val_keys = qmeta[qmeta.ingest_lib == 'enveda-np-examples'].inchikey14.unique()
tr_parts = []
for libname, n in N_TRAIN_Q.items():
    ks = qmeta[(qmeta.ingest_lib == libname) & ~qmeta.inchikey14.isin(val_keys)].inchikey14.unique()
    if ks.size: tr_parts += [(libname, k) for k in rng.choice(ks, min(n, ks.size), replace=False)]
val_parts = [('enveda-np-examples', k) for k in val_keys]
print('train queries', len(tr_parts), '| val queries', len(val_parts))

need = qmeta[qmeta.set_index(['ingest_lib', 'inchikey14']).index.isin(tr_parts + val_parts)]
need = need.sort_values('num_peaks', ascending=False).groupby(['ingest_lib', 'inchikey14']).head(6)
pk = read_peaks(need.row.values)
need = need.assign(ms2_mzs=[pk[r][0] for r in need.row], ms2_normalized_intensities=[pk[r][1] for r in need.row])
del pk; gc.collect()

def build(parts):
    frames, n_total = [], 0
    for (libname, ik), g in need.groupby(['ingest_lib', 'inchikey14'], sort=False):
        if (libname, ik) not in parts: continue
        n_total += 1
        sidx = IK_TO_ST[ik]
        d = featurize(g, exclude=(sidx, libname))
        if d is None: continue
        d['y'] = (d.st == sidx).astype(int); d['qid'] = f'{libname}:{ik}'
        frames.append(d)
    return pd.concat(frames, ignore_index=True), n_total

tr_df, n_tr = build(set(tr_parts)); print('train rows', len(tr_df), '|', elapsed())
va_df, n_va = build(set(val_parts)); print('val rows', len(va_df), '|', elapsed())
FEATS = [c for c in tr_df.columns if c not in ('st', 'y', 'qid')]
print(len(FEATS), 'features:', FEATS)

# %% [markdown]
# ## 6. Train the ranker and evaluate MRR@25 on held-out molecules

# %%
def mrr25(df, score, n_queries):
    df = df.assign(s=score).sort_values(['qid', 's'], ascending=[True, False])
    df['r'] = df.groupby('qid').cumcount() + 1
    hit = df[(df.y == 1) & (df.r <= 25)]
    return float((1 / hit.r).sum() / n_queries), float(len(hit) / n_queries)

def baseline_score(df): return df.ent_max + 0.5 * df.cos_max - 0.01 * df.abs_ppm

def fit(df):
    df = df[df.groupby('qid').y.transform('max') == 1]          # queries whose answer is in the pool
    df = df.sort_values('qid', kind='stable')
    grp = df.groupby('qid', sort=False).size().values
    params = dict(objective=OBJ, learning_rate=0.05, num_leaves=31, min_data_in_leaf=20,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, seed=SEED, verbose=-1)
    if OBJ == 'lambdarank':
        params.update(metric='ndcg', eval_at=[1, 5, 25], lambdarank_truncation_level=25)
    ds = lgb.Dataset(df[FEATS], df.y, group=grp if OBJ == 'lambdarank' else None)
    return lgb.train(params, ds, num_boost_round=400)

model = fit(tr_df)
b_mrr, b_hit = mrr25(va_df, baseline_score(va_df), n_va)
m_mrr, m_hit = mrr25(va_df, model.predict(va_df[FEATS]), n_va)
print(f'VAL (np-examples, {n_va} molecules) | hit@25 {m_hit:.3f}')
print(f'  heuristic entropy+cosine baseline MRR@25 = {b_mrr:.4f}')
print(f'  {EXP} MRR@25 = {m_mrr:.4f}')
imp = pd.Series(model.feature_importance('gain'), FEATS).sort_values(ascending=False)
print(imp.head(15).round(0).to_string())

# refit on train + val for the final model
model = fit(pd.concat([tr_df, va_df], ignore_index=True))

# %% [markdown]
# ## 7. Score the test molecules and write submission.csv

# %%
te = pd.read_parquet(COMP / 'test.parquet')
sub_ids = pd.read_csv(COMP / 'sample_submission.csv', dtype=str).molecule_id
FALLBACK = st.smiles.iloc[st.n_spec.values.argmax()]
answers = {}
for mid, g in te.groupby('molecule_id', sort=False):
    if time.time() - T0 > TIME_LIMIT_H * 3600: break
    d = featurize(g)
    if d is None or d.empty: continue
    d['s'] = model.predict(d[FEATS])
    smi, seen = [], set()
    for s_idx in d.sort_values('s', ascending=False).st:
        k = st.inchikey14.iat[s_idx]
        if k in seen: continue
        seen.add(k); smi.append(st.smiles.iat[s_idx])
        if len(smi) == 25: break
    answers[str(mid)] = ';'.join(smi)
sub = pd.DataFrame({'molecule_id': sub_ids, 'smiles': [answers.get(m) or FALLBACK for m in sub_ids]})
assert sub.smiles.notna().all() and sub.molecule_id.is_unique
sub.to_csv(OUT / 'submission.csv', index=False)
print('wrote', len(sub), 'rows; molecules with candidates:', len(answers), '|', elapsed())

log = dict(exp=EXP, date=time.strftime('%Y-%m-%d'), owner='Sree Datta Bachampally', n_features=len(FEATS),
           val_molecules=n_va, val_hit25=round(m_hit, 4), val_mrr25=round(m_mrr, 4),
           heuristic_val_mrr25=round(b_mrr, 4), runtime_min=round((time.time() - T0) / 60, 1),
           top_features=imp.head(8).index.tolist())
(OUT / f'exp_{EXP}.json').write_text(json.dumps(log, indent=2)); print(json.dumps(log, indent=2))
