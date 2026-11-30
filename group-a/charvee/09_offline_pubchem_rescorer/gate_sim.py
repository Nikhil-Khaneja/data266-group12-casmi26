"""Pipeline-faithful replay of the PubChem channel + rank-1 gate on the 250-molecule NP panel ("answer only in PubChem").

Channel (as in the pipeline's probe_one): pass-2 set = top 5000 by partial fingerprint score U top 200 by pop;
zf = z-score of the full fingerprint score over the pass-2 set; S = zf + POP_LAM * pop,
pop = ls + lp + SRC_BONUS*src1 + NP_BONUS*np + LOTUS_W*log1p(lotus refs)   (synonym term omitted: not in the panel).
Gate: leader promoted to rank 1 if S > 6 and pop >= 5; otherwise PubChem items go to slots [2,4,6,8,10] (aggressive)
or [4,8,12,16,20] (gentle). The main list holds no answer in this scenario, so the answer's final rank = its slot.
Weights are chosen by 5-fold molecule-grouped CV from a grid; gate thresholds can be rescaled.
usage: python gate_sim.py <panel_dir>
"""
import itertools
import sys
import numpy as np
import pandas as pd

D = sys.argv[1]
rng = np.random.default_rng(0)
c = pd.read_parquet(f'{D}/pubchem_candidates.parquet', columns=['molecule', 'tier_row', 'connectivity', 'scorer_key', 'is_truth',
                                                                  'in_pool', 'log_substances', 'log_pubmed', 'np_flags'])
s = pd.read_parquet(f'{D}/pubchem_signals.parquet', columns=['molecule', 'tier_row', 'lotus_refs', 'src_mask'])
f = pd.read_parquet(f'{D}/panel_fpnet_scores.parquet', columns=['molecule', 'tier_row', 'fold0_full', 'fold0_partial'])
c = c.merge(s, on=['molecule', 'tier_row']).merge(f, on=['molecule', 'tier_row'])
c = c[np.isfinite(c.fold0_full) & np.isfinite(c.fold0_partial)]
c['ls'] = c.log_substances.astype(float); c['lp'] = c.log_pubmed.astype(float)
c['np1'] = (c.np_flags.fillna(0) != 0).astype(float)
c['lot'] = np.log1p(c.lotus_refs.fillna(0).astype(float))
c['src1'] = ((c.src_mask.fillna(0).astype(int) & 1) != 0).astype(float)
c['ident'] = np.where(c.scorer_key != '', c.scorer_key, c.connectivity)
mols = sorted(c.molecule.unique())
N = 250
GENTLE, AGG = [4, 8, 12, 16, 20], [2, 4, 6, 8, 10]

M = {}
for m, g in c.groupby('molecule', observed=True):
    M[m] = dict(part=g.fold0_partial.to_numpy(), full=g.fold0_full.to_numpy(), ls=g.ls.to_numpy(), lp=g.lp.to_numpy(),
                np1=g.np1.to_numpy(), lot=g.lot.to_numpy(), src1=g.src1.to_numpy(), truth=g.is_truth.to_numpy(),
                excl=(g.in_pool & ~g.is_truth).to_numpy(), ident=g.ident.to_numpy())


def run(m, lam, src, npb, lot, s_tau=6.0, p_tau=5.0, slots=GENTLE):
    d = M[m]
    pop = d['ls'] + d['lp'] + src * d['src1'] + npb * d['np1'] + lot * d['lot']
    n1 = min(5000, len(pop))
    p2 = np.argpartition(-d['part'], n1 - 1)[:n1] if n1 < len(pop) else np.arange(len(pop))
    ku = min(200, len(pop))
    p2 = np.union1d(p2, np.argpartition(-pop, ku - 1)[:ku])
    fz = d['full'][p2]; zf = (fz - fz.mean()) / (fz.std() + 1e-9)
    sc = zf + lam * pop[p2]
    order = p2[np.argsort(-sc, kind='stable')]
    seen, lst, lead_S, lead_pop = set(), [], None, None
    for j, i in enumerate(order):
        k = d['ident'][i]
        if k in seen:
            continue
        seen.add(k)
        if d['excl'][i]:
            continue
        if lead_S is None:
            lead_S = float(np.sort(sc)[::-1][j]); lead_pop = float(pop[i])
        lst.append(bool(d['truth'][i]))
        if len(lst) >= 25:
            break
    if not lst:
        return 0.0, False, False
    promoted = lead_S > s_tau and lead_pop >= p_tau
    pos = [1] + [x for x in range(1, 26) if x != 1] if promoted else slots
    # rank of the answer = slot of its position in the PubChem list (slots beyond the list fill from the main list)
    t = next((j for j, v in enumerate(lst) if v), None)
    if t is None:
        return 0.0, promoted, False
    if promoted:
        rank = 1 if t == 0 else (slots[t - 1] if t - 1 < len(slots) else 99)
    else:
        rank = slots[t] if t < len(slots) else 99
    return (1.0 / rank if rank <= 25 else 0.0), promoted, promoted and t == 0


def evaluate(ms, params, **kw):
    out = [run(m, *params, **kw) for m in ms]
    rr = np.array([o[0] for o in out]); pr = np.array([o[1] for o in out]); ok = np.array([o[2] for o in out])
    return rr, pr, ok


PIPE = (0.15, 0.5, 1.0, 0.5)
grid = list(itertools.product([0.15, 0.25, 0.4, 0.6], [0.5, 2.0], [1.0, 3.0, 6.0, 10.0], [0.5, 2.0, 4.0]))

folds = {m: i % 5 for i, m in enumerate(rng.permutation(mols))}
cv_rr = np.zeros(len(mols)); chosen = []
idx = {m: i for i, m in enumerate(mols)}
for k in range(5):
    tr = [m for m in mols if folds[m] != k]; te = [m for m in mols if folds[m] == k]
    best = max(grid, key=lambda p: evaluate(tr, p)[0].sum())
    chosen.append(best)
    rr, _, _ = evaluate(te, best)
    for m, v in zip(te, rr):
        cv_rr[idx[m]] = v

base_rr, base_pr, base_ok = evaluate(mols, PIPE)
print(f'pipeline weights {PIPE}: channel MRR {base_rr.sum() / N:.4f} | promotions {base_pr.sum()} (correct {base_ok.sum()})')
print(f'CV-chosen weights:            channel MRR {cv_rr.sum() / N:.4f}   per-fold choices {chosen}')
dl = cv_rr - base_rr
bs = [dl[rng.integers(0, len(dl), len(dl))].sum() / N for _ in range(4000)]
print(f'  delta {dl.sum() / N:+.4f}  95% CI [{np.quantile(bs, .025):+.4f}, {np.quantile(bs, .975):+.4f}]  better {(dl > 0).sum()} worse {(dl < 0).sum()}')
from collections import Counter
final = Counter(chosen).most_common(1)[0][0]
for p in [final]:
    rr, pr, ok = evaluate(mols, p)
    print(f'final weights {p}: channel MRR {rr.sum() / N:.4f} | promotions {pr.sum()} (correct {ok.sum()}, wrong {pr.sum() - ok.sum()})')
    for st, pt in [(6, 5), (6, 8), (8, 8), (10, 10), (12, 12)]:
        rr2, pr2, ok2 = evaluate(mols, p, s_tau=st, p_tau=pt)
        print(f'   gate S>{st} pop>={pt}: MRR {rr2.sum() / N:.4f} promotions {pr2.sum()} correct {ok2.sum()} wrong {pr2.sum() - ok2.sum()}')
