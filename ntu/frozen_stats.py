"""Final numbers for the frozen per-frame feature experiment (runs/frozen): last-epoch accuracy, exact McNemar
test of every aggregator against GAP and of LKP against every other aggregator, on the same test set.
Only finished runs (final.json + logits.npy) are used.
python frozen_stats.py            -> prints a table and writes analysis/frozen_final.json (ntu/analysis)
"""
import glob, json, os, numpy as np
from scipy.stats import binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, 'runs', 'frozen')
HEADS = [('gap', 'GAP'), ('gapmlp', 'GAP-MLP'), ('tpp', 'TPP'), ('tf', 'Transformer'), ('mkp', 'LKP')]


def load(head, seed=1):
    p = os.path.join(R, f'ntu60_xsub_hr2d_{head}_s{seed}')
    if not os.path.exists(os.path.join(p, 'final.json')):
        c = sorted(glob.glob(os.path.join(R, f'ntu60_xsub_hr2d_{head}_s{seed}_adamw_*')))   # tuned variant (12-21)
        if not c or not os.path.exists(os.path.join(c[-1], 'final.json')):
            return None
        p = c[-1]
    j = json.load(open(os.path.join(p, 'final.json')))
    L, Y = np.load(os.path.join(p, 'logits.npy')), np.load(os.path.join(p, 'labels.npy'))
    return dict(acc=100 * j['final'], pred=L.argmax(1), y=Y, params=j['params'], hours=j['hours'], vhist=j.get('vhist', []))


def mcnemar(a, b):
    """a, b: run dicts on the same test set. returns (n10, n01, p): n10 = a right & b wrong."""
    assert np.array_equal(a['y'], b['y'])
    ca, cb = a['pred'] == a['y'], b['pred'] == b['y']
    n10, n01 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    return n10, n01, binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0


runs = {h: load(h) for h, _ in HEADS}
out = {h: (None if r is None else {x: r[x] for x in ('acc', 'params', 'hours')}) for h, r in runs.items()}
for a, b in (('mkp', 'gap'), ('mkp', 'gapmlp'), ('mkp', 'tpp'), ('mkp', 'tf')):
    if runs[a] and runs[b]:
        n10, n01, p = mcnemar(runs[a], runs[b])
        out[f'lkp_vs_{b}'] = dict(n10=n10, n01=n01, p=p, diff=runs[a]['acc'] - runs[b]['acc'])
os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'analysis'), exist_ok=True)
json.dump(out, open(os.path.join(HERE, 'analysis', 'frozen_final.json'), 'w'), indent=1)
for h, name in HEADS:
    r = runs[h]
    print(f'{name:12s}' + ('  --' if r is None else f"  {r['acc']:.2f}  params {r['params']:,}  {r['hours']:.1f} h"))
for k, v in out.items():
    if k.startswith('lkp_vs_'):
        print(f"LKP vs {k[7:]:8s} diff {v['diff']:+.2f}  McNemar {v['n10']}/{v['n01']}  p={v['p']:.3g}")
