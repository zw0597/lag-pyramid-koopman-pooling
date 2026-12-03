"""Final small-data numbers for the paper: accuracy table, robustness summary, McNemar tests, params."""
import glob, os, json, numpy as np, collections
from math import lgamma, log, exp
DS = ('msr', 'florence', 'utk')
def runs(t, m, d): return {os.path.basename(f).split('_')[-1][:-4]: np.load(f) for f in sorted(glob.glob(f'results/{t}/{d}_{m}_*.npz'))}
def accs(t, m, d): return [100 * (z['P'].argmax(1) == z['y']).mean() for z in runs(t, m, d).values()]
def mcn(a, b):
    n01 = int((a & ~b).sum()); n10 = int((~a & b).sum()); n = n01 + n10; k = min(n01, n10)
    lp = [lgamma(n+1)-lgamma(i+1)-lgamma(n-i+1)-n*log(2) for i in range(k+1)]; mx = max(lp)
    return n01, n10, min(1, 2*exp(mx)*sum(exp(x-mx) for x in lp))
def pooled(ta, ma, tb, mb, ds=DS):
    A, B = [], []
    for d in ds:
        ra, rb = runs(ta, ma, d), runs(tb, mb, d)
        for k in sorted(set(ra) & set(rb)):
            A.append(ra[k]['P'].argmax(1) == ra[k]['y']); B.append(rb[k]['P'].argmax(1) == rb[k]['y'])
    return mcn(np.concatenate(A), np.concatenate(B))
ROB = {}
for t in ('repro', 'v2'):
    for d in DS:
        fn = f'results/robust_{t}_{d}.json'
        if os.path.exists(fn): ROB[(t, d)] = json.load(open(fn))
def rob(t, m, key):
    per = []
    for d in DS:
        R = ROB.get((t, d), {}); v = [R[k][key] for k in R if k.split('|')[0] == m]
        if v: per.append(100 * np.mean(v))
    return np.mean(per) if len(per) == 3 else np.nan
ROWS = [('repro','lstm'),('repro','sttr'),('repro','stgcn'),('repro','ctrgcn'),('repro','psgcn+gap'),('repro','psgcn+gapmlp'),('v2','psgcn+lkp'),
        ('repro','pgcn+gap'),('repro','pgcn+gapmlp'),('repro','pgcn+attn'),('repro','pgcn+tf'),('v2','pgcn+lkp')]
if __name__ == '__main__':
    for t, m in ROWS:
        c = [accs(t, m, d) for d in DS]
        tempo = np.mean([rob(t, m, f'tempo|{x}') for x in (0.5, 0.71, 1.41, 2.0)])
        z = list(runs(t, m, 'msr').values())[0]
        print(f'{t+":"+m:18s} ' + ' '.join(f'{np.mean(v):6.2f}±{np.std(v):4.2f}' for v in c) + f'  mean {np.mean([np.mean(v) for v in c]):6.2f}  tempo {tempo:5.1f}  part60 {rob(t,m,"partial|0.6"):5.1f}  warp.75 {rob(t,m,"warp|0.75"):5.1f}  params {int(z["params"])/1e6:.3f}')
    for a, b in [(('repro','psgcn+gap'),('v2','psgcn+lkp')), (('repro','psgcn+gapmlp'),('v2','psgcn+lkp')), (('repro','pgcn+gap'),('v2','pgcn+lkp')), (('repro','pgcn+gapmlp'),('v2','pgcn+lkp'))]:
        print(a[1], '->', b[1], 'pooled', pooled(*a, *b), ' per-ds', [pooled(*a, *b, ds=(d,))[2].__round__(4) for d in DS])
