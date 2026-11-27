"""Offline test: learned PubChem-channel scorer vs the pipeline's hand-set prior, on the 250-molecule NP panel.

Scenario B ("truth only in PubChem"): candidates already in the pipeline's pool are removed except the answer, as in the
benchmark's own replay. Metrics: MRR@25 and top-1 of the PubChem list, plus how often a confident leader is correct
(that decides the rank-1 promotion). Learned weights use 5-fold grouped CV over molecules: weights are fitted on 200
molecules and scored on the 50 held out.
usage: python pubchem_rerank.py <panel_dir> [fp_column]
"""
import sys
import numpy as np
import pandas as pd

D = sys.argv[1]
FPCOL = sys.argv[2] if len(sys.argv) > 2 else 'fpnet_score'
rng = np.random.default_rng(0)

c = pd.read_parquet(f'{D}/pubchem_candidates.parquet')
s = pd.read_parquet(f'{D}/pubchem_signals.parquet', columns=['tier_row', 'molecule', 'lotus_refs', 'pubchemlite_member',
                                                             'np_member', 'spectral_source', 'src_mask', 'same_formula'])
c = c.merge(s, on=['molecule', 'tier_row'], how='left')
if FPCOL != 'fpnet_score':
    f = pd.read_parquet(f'{D}/panel_fpnet_scores.parquet')
    c = c.drop(columns=['fpnet_score']).merge(f[['molecule', 'tier_row', FPCOL]].rename(columns={FPCOL: 'fpnet_score'}),
                                              on=['molecule', 'tier_row'], how='left')
c = c[np.isfinite(c.fpnet_score)]
c = c[~c.in_pool | c.is_truth].copy()
c['ident'] = np.where(c.scorer_key != '', c.scorer_key, c.connectivity)
# one row per scored identity: keep the best-scoring representative
c = c.sort_values('fpnet_score', ascending=False).drop_duplicates(['molecule', 'ident'])
g = c.groupby('molecule', observed=True)
c['z'] = (c.fpnet_score - g.fpnet_score.transform('mean')) / (g.fpnet_score.transform('std') + 1e-9)
c['n_win'] = g.fpnet_score.transform('size')
c['ls'] = c.log_substances.astype(float)
c['lp'] = c.log_pubmed.astype(float)
c['lpat'] = c.log_patents.astype(float)
c['np_any'] = (c.np_flags.fillna(0) != 0).astype(float)
c['lotus'] = np.log1p(c.lotus_refs.fillna(0).astype(float))
c['src1'] = ((c.src_mask.fillna(0).astype(int) & 1) != 0).astype(float)
c['plite'] = c.pubchemlite_member.fillna(False).astype(float)
c['spec'] = c.spectral_source.fillna(False).astype(float)
c['samef'] = c.same_formula.fillna(False).astype(float)
c['zrank'] = g.z.rank(ascending=False, method='first')
c['top1z'] = (c.zrank == 1).astype(float)

mols = np.array(sorted(c.molecule.unique()))
N_ALL = 250
lam = 0.15 * np.clip(np.log1p(c.n_win) / np.log1p(1000.0), 0.5, 1.5)
c['pipeline'] = c.z + lam * (c.ls + c.lp + 0.5 * c.src1 + 1.0 * c.np_any + 0.5 * c.lotus)
c['readme'] = c.z + 0.25 * (c.ls + c.lp)
import os
FEATS = os.environ.get('FEATS', 'z,ls,lp,lpat,np_any,lotus,src1,plite,spec,samef').split(',')


def rr_table(score_col):
    d = c[['molecule', 'is_truth', score_col]].sort_values(['molecule', score_col], ascending=[True, False])
    d['rank'] = d.groupby('molecule', observed=True).cumcount() + 1
    t = d[d.is_truth].groupby('molecule', observed=True)['rank'].min()
    return t.reindex(mols)


def report(name, ranks, subset=None):
    r = ranks if subset is None else ranks.reindex(subset)
    rr = np.where(r.notna() & (r <= 25), 1.0 / r, 0.0)
    n = N_ALL if subset is None else len(subset)
    return dict(rule=name, mrr25=rr.sum() / n, top1=(r == 1).sum() / n)


def fit_listwise(train_mols, l2=1e-3, iters=400, lr=0.5):
    """Linear listwise softmax model: maximise log P(answer) within each molecule's candidate list."""
    d = c[c.molecule.isin(train_mols)]
    X = d[FEATS].to_numpy(float); y = d.is_truth.to_numpy(bool)
    grp = pd.factorize(d.molecule)[0]; G = grp.max() + 1
    has = np.bincount(grp, weights=y, minlength=G) > 0
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xs = (X - mu) / sd
    w = np.zeros(len(FEATS)); w[0] = 1.0
    for _ in range(iters):
        s_ = Xs @ w
        m = np.full(G, -np.inf); np.maximum.at(m, grp, s_)
        e = np.exp(s_ - m[grp]); Z = np.bincount(grp, weights=e, minlength=G)
        p = e / Z[grp]
        tgt = y.astype(float)
        gradrow = (tgt - p) * has[grp]
        grad = Xs.T @ gradrow / has.sum() - l2 * w
        w += lr * grad
    return w / sd, -(w / sd) @ mu


folds = rng.permutation(mols)
fold_of = {m: i % 5 for i, m in enumerate(folds)}
c['fold'] = c.molecule.map(fold_of)
c['learned'] = np.nan
W = []
for k in range(5):
    tr = [m for m in mols if fold_of[m] != k]
    w, b = fit_listwise(tr)
    W.append(w)
    idx = c.fold == k
    c.loc[idx, 'learned'] = c.loc[idx, FEATS].to_numpy(float) @ w + b

rows = [report(n, rr_table(n)) for n in ('z', 'readme', 'pipeline', 'learned')]
print(f'fingerprint column: {FPCOL}; candidates {len(c):,}; molecules with answer in window {c[c.is_truth].molecule.nunique()}')
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f'{v:.4f}'))

# paired bootstrap of learned - pipeline
a = rr_table('learned'); b_ = rr_table('pipeline')
ra = np.where(a.notna() & (a <= 25), 1 / a, 0); rb = np.where(b_.notna() & (b_ <= 25), 1 / b_, 0)
dlt = ra - rb
bs = [dlt[rng.integers(0, len(dlt), len(dlt))].sum() / N_ALL for _ in range(4000)]
print(f'learned - pipeline: {dlt.sum() / N_ALL:+.4f}  95% CI [{np.quantile(bs, .025):+.4f}, {np.quantile(bs, .975):+.4f}]'
      f'  better {int((dlt > 0).sum())} / worse {int((dlt < 0).sum())} molecules')
Wm = np.mean(W, 0); Ws = np.std(W, 0)
print('learned weights (mean ± sd over folds, raw feature units):')
for f_, m_, s_ in zip(FEATS, Wm, Ws):
    print(f'   {f_:7} {m_:+.3f} ± {s_:.3f}')
