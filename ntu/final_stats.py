"""Final numbers for the spatial-only (CTR-GCN-S, tk=1) comparisons: last-epoch accuracy, last-10-evaluation mean,
exact McNemar test LKP vs GAP on the same test set.  Only finished runs (final.json + logits.npy) are used.
python final_stats.py            -> prints a table and writes ../analysis/spatial_final.json
"""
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


out = {}
for data, split, seeds in SETTINGS:
    for s in seeds:
        g, k, m = load(data, split, 'gap', s), load(data, split, 'mkp', s), load(data, split, 'gapmlp', s)
        key = f'{data}_{split}_s{s}'
        row = {h: (None if r is None else {x: r[x] for x in ('acc', 'last10', 'min10', 'max10', 'params', 'hours')})
               for h, r in (('gap', g), ('lkp', k), ('gapmlp', m))}
        if g and k:
            n10, n01, p = mcnemar(k, g); row['lkp_vs_gap'] = dict(n10=n10, n01=n01, p=p, diff=k['acc'] - g['acc'])
        if m and k:
            n10, n01, p = mcnemar(k, m); row['lkp_vs_gapmlp'] = dict(n10=n10, n01=n01, p=p, diff=k['acc'] - m['acc'])
        out[key] = row
        f = lambda r: '  --  ' if r is None else f"{r['acc']:.2f}"
        line = f"{key:18s} GAP {f(g)}  GAP-MLP {f(m)}  LKP {f(k)}"
        if 'lkp_vs_gap' in row:
            c = row['lkp_vs_gap']; line += f"  diff {c['diff']:+.2f}  McNemar {c['n10']}/{c['n01']} p={c['p']:.2g}"
        print(line)
json.dump(out, open(os.path.join(os.path.dirname(R), '..', '..', 'analysis', 'spatial_final.json'), 'w'), indent=1)
