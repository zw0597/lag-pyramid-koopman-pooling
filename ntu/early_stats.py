"""Statistics for early action recognition (early_eval.py output).
Per observation ratio: accuracy of each model (mean over seeds), exact McNemar tests per seed, and the mean accuracy
over all ratios 0.1-1.0 (area under the observation curve).  -> analysis/early_stats.json
"""
import json, os, numpy as np
from scipy.stats import binomtest

H = os.path.dirname(os.path.abspath(__file__))
R = lambda p: os.path.join(H, 'runs', p)
SETS = {
    'ntu60_xsub': dict(gap=['spatial/ntu60_xsub_j_gap_tk1_s1', 'spatial/ntu60_xsub_j_gap_tk1_s2'],
                       lkp=['spatial/ntu60_xsub_j_mkp_tk1_s1', 'spatial/ntu60_xsub_j_mkp_tk1_s2'],
                       gapmlp=['spatial/ntu60_xsub_j_gapmlp_tk1_s1'],
                       full_gap=['main/ntu60_xsub_j_gap_s1'], full_lkp=['mainv5/ntu60_xsub_j_mkp_s1']),
    'ntu120_xsub': dict(gap=['spatial/ntu120_xsub_j_gap_tk1_s1'], lkp=['spatial/ntu120_xsub_j_mkp_tk1_s1'],
                        gapmlp=['spatial/ntu120_xsub_j_gapmlp_tk1_s1']),
}
PAIRS = [('gap', 'lkp'), ('gapmlp', 'lkp'), ('gap', 'gapmlp'), ('full_gap', 'full_lkp')]


def load(run):
    f = os.path.join(R(run), 'early.npz')
    if not os.path.exists(f):
        return None
    z = np.load(f); y = z['labels']
    ks = sorted([k for k in z.files if k.startswith('p')], key=lambda k: float(k[1:]))
    return {float(k[1:]): z[k].argmax(1) == y for k in ks}


out = {}
for name, models in SETS.items():
    C = {m: [c for c in (load(r) for r in runs) if c is not None] for m, runs in models.items()}
    C = {m: v for m, v in C.items() if v}
    if not C:
        continue
    ratios = sorted(next(iter(C.values()))[0])
    acc = {m: {p: float(np.mean([c[p].mean() for c in v]) * 100) for p in ratios} for m, v in C.items()}
    auc = {m: float(np.mean(list(a.values()))) for m, a in acc.items()}
    tests = []
    for a, b in PAIRS:
        if a not in C or b not in C:
            continue
        for s, (ca, cb) in enumerate(zip(C[a], C[b]) if len(C[a]) == len(C[b]) else ((C[a][0], x) for x in C[b])):
            for p in ratios:
                n01, n10 = int((~ca[p] & cb[p]).sum()), int((ca[p] & ~cb[p]).sum())
                tests.append(dict(a=a, b=b, run=s + 1, p=p, b_only=n01, a_only=n10,
                                  diff=float((cb[p].mean() - ca[p].mean()) * 100),
                                  pval=float(binomtest(n01, n01 + n10).pvalue) if n01 + n10 else 1.0))
    out[name] = dict(acc=acc, mean_over_ratios=auc, n_runs={m: len(v) for m, v in C.items()}, mcnemar=tests)
    print(f'== {name}  (runs: {out[name]["n_runs"]})')
    print('ratio   ' + ' '.join(f'{m:>9s}' for m in acc))
    for p in ratios:
        print(f'{p:5.1f}   ' + ' '.join(f'{acc[m][p]:9.2f}' for m in acc))
    print('mean    ' + ' '.join(f'{auc[m]:9.2f}' for m in acc))
    for a, b in PAIRS:
        rows = [t for t in tests if t['a'] == a and t['b'] == b]
        if rows:
            print(f'  {b} vs {a}: ' + '  '.join(f"p{t['p']}/r{t['run']} {t['diff']:+.2f}({t['pval']:.1g})" for t in rows))
os.makedirs(os.path.join(H, '..', 'analysis'), exist_ok=True)
json.dump(out, open(os.path.join(H, '..', 'analysis', 'early_stats.json'), 'w'), indent=1)
