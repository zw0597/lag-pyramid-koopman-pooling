"""Order-aware aggregator baselines on CTR-GCN-S (NTU-60 X-Sub, joint, seed 1): Transformer ('tf') and temporal
pyramid pooling ('tpp') against GAP, GAP-MLP and LKP of the same seed. Last-epoch accuracy + exact McNemar tests.
python ordered_stats.py -> ../analysis/ordered_stats.json"""
import json, os, numpy as np
from scipy.stats import binomtest

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs', 'spatial')
SETTINGS = [('ntu60', 'xsub', [1, 2]), ('ntu60', 'xview', [1]), ('ntu120', 'xsub', [1])]


def load(data, split, head, seed):
    p = os.path.join(R, f'{data}_{split}_j_{head}_tk1_s{seed}')
    if not os.path.exists(os.path.join(p, 'final.json')):
        return None
    j = json.load(open(os.path.join(p, 'final.json')))
    L, Y = np.load(os.path.join(p, 'logits.npy')), np.load(os.path.join(p, 'labels.npy'))
    hist = [a for e, a in j['hist']]
    return dict(acc=100 * j['final'], pred=L.argmax(1), y=Y, last10=100 * float(np.mean(hist[-10:])),
                min10=100 * min(hist[-10:]), max10=100 * max(hist[-10:]), params=j['params'], hours=j['hours'])


def mcnemar(a, b):
    """a, b: run dicts on the same test set. returns (n10, n01, p): n10 = a right & b wrong."""
    assert np.array_equal(a['y'], b['y'])
    ca, cb = a['pred'] == a['y'], b['pred'] == b['y']
    n10, n01 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    return n10, n01, binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0


H = os.path.dirname(os.path.abspath(__file__))
runs = {h: load('ntu60', 'xsub', h, 1) for h in ('gap', 'gapmlp', 'tf', 'tpp', 'mkp')}
out = {h: (None if r is None else {k: r[k] for k in ('acc', 'last10', 'min10', 'max10', 'params', 'hours')}) for h, r in runs.items()}
for a in ('tf', 'tpp', 'mkp'):
    for b in ('gap', 'gapmlp', 'tf', 'tpp'):
        if a != b and runs[a] and runs[b] and not (a in ('tf', 'tpp') and b in ('tf', 'tpp') and a > b):
            n10, n01, p = mcnemar(runs[a], runs[b])
            out[f'{a}_vs_{b}'] = dict(n10=n10, n01=n01, p=p, diff=runs[a]['acc'] - runs[b]['acc'])
            print(f'{a:4s} vs {b:6s} {runs[a]["acc"]:.2f} vs {runs[b]["acc"]:.2f}  {n10}/{n01}  p={p:.2e}')
json.dump(out, open(os.path.join(H, '..', 'analysis', 'ordered_stats.json'), 'w'), indent=1)
