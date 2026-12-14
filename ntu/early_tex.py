"""analysis/early_stats.json -> LaTeX table for the Supplementary Material (early recognition on NTU RGB+D)."""
import json, os
H = os.path.dirname(os.path.abspath(__file__))
S = json.load(open(os.path.join(H, '..', 'analysis', 'early_stats.json')))
ROWS = [('ntu60_xsub', 'gap', 'CTR-GCN-S + GAP'), ('ntu60_xsub', 'gapmlp', 'CTR-GCN-S + GAP-MLP'),
        ('ntu60_xsub', 'lkp', 'CTR-GCN-S + LKP'), ('ntu60_xsub', 'full_gap', 'CTR-GCN (GAP)'),
        ('ntu60_xsub', 'full_lkp', 'CTR-GCN + LKP'),
        ('ntu120_xsub', 'gap', 'CTR-GCN-S + GAP'), ('ntu120_xsub', 'gapmlp', 'CTR-GCN-S + GAP-MLP'),
        ('ntu120_xsub', 'lkp', 'CTR-GCN-S + LKP')]
NAME = {'ntu60_xsub': 'NTU RGB+D 60 X-Sub', 'ntu120_xsub': 'NTU RGB+D 120 X-Sub'}
ratios = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
L = [r'\begin{tabular}{@{}l' + 'r' * len(ratios) + 'r@{}}', r'\toprule',
     'Model & ' + ' & '.join(f'{int(p * 100)}\\%' for p in ratios) + r' & Mean \\', r'\midrule']
cur = None
for ds, m, lab in ROWS:
    if ds not in S or m not in S[ds]['acc']:
        continue
    if ds != cur:
        if cur is not None:
            L.append(r'\midrule')
        L.append(r'\multicolumn{%d}{@{}l}{\emph{%s}} \\' % (len(ratios) + 2, NAME[ds])); cur = ds
    a = S[ds]['acc'][m]; n = S[ds]['n_runs'][m]
    L.append(lab + (f' ({n} seeds)' if n > 1 else '') + ' & ' +
             ' & '.join(f'{a[str(p)]:.1f}' for p in ratios) + f" & {S[ds]['mean_over_ratios'][m]:.1f} \\\\")
L += [r'\bottomrule', r'\end{tabular}']
open(os.path.join(H, '..', 'analysis', 'early_table.tex'), 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
# McNemar summary: number of ratios (0.1-0.9) where LKP is significantly better / worse than GAP, per run
for ds in S:
    for a, b in (('gap', 'lkp'), ('gapmlp', 'lkp'), ('full_gap', 'full_lkp')):
        t = [x for x in S[ds]['mcnemar'] if x['a'] == a and x['b'] == b and x['p'] < 1]
        if t:
            up = sum(x['diff'] > 0 and x['pval'] < 0.05 for x in t); dn = sum(x['diff'] < 0 and x['pval'] < 0.05 for x in t)
            print(f'{ds} {b} vs {a}: {len(t)} tests, sig better {up}, sig worse {dn}')
