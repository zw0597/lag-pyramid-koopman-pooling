"""Collect all results into results/summary.json (accuracies, std, params, timing, McNemar p-values, robustness)."""
import glob, json, os, numpy as np, collections
from scipy.stats import binomtest
S = {}


def runs(tag, ds, m):
    fs = sorted(glob.glob(f'results/{tag}/{ds}_{m}_*.npz'))
    return [np.load(f) for f in fs]


def acc(tag, ds, m):
    R = runs(tag, ds, m)
    if not R:
        return None
    a = [100 * float((r['P'].argmax(1) == r['y']).mean()) for r in R]
    return dict(mean=float(np.mean(a)), std=float(np.std(a)), n=len(a), runs=a, params=int(R[0]['params']),
                infer_ms=float(np.mean([r['infer_ms'] for r in R])), train_s=float(np.mean([r['train_s'] for r in R])))


def mcnemar(tag, ds, a, b):
    A, B = runs(tag, ds, a), runs(tag, ds, b)
    if not A or len(A) != len(B):
        return None
    ca = np.concatenate([r['P'].argmax(1) == r['y'] for r in A]); cb = np.concatenate([r['P'].argmax(1) == r['y'] for r in B])
    n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    return dict(n01=n01, n10=n10, p=float(binomtest(n01, n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0)


for tag in sorted(set(f.split('/')[1] for f in glob.glob('results/*/*.npz'))):
    for f in glob.glob(f'results/{tag}/*.npz'):
        ds, rest = os.path.basename(f).split('_', 1); m = rest.rsplit('_', 1)[0]
        k = f'{tag}|{ds}|{m}'
        if k not in S:
            S[k] = acc(tag, ds, m)
for ds in ['msr', 'florence', 'utk']:
    for a, b in [('pgcn+lkp', 'pgcn+gap'), ('psgcn+lkp', 'psgcn+gap'), ('pgcn+lkp', 'pgcn+gapmlp'), ('pgcn+lkp', 'pgcn+tf'),
                 ('pgcn+lkp', 'ctrgcn'), ('psgcn+lkp', 'pgcn+gap')]:
        S[f'mcnemar|{ds}|{a}|{b}'] = mcnemar('main', ds, a, b)
for f in glob.glob('results/robust_*.json'):
    S['robust|' + os.path.basename(f)[7:-5]] = json.load(open(f))
json.dump(S, open('results/summary.json', 'w'), indent=1)
if __name__ == '__main__':
    for k, v in sorted(S.items()):
        if k.startswith('robust') or v is None:
            continue
        if k.startswith('mcnemar'):
            print(k, v)
        else:
            print(f"{k:40s} {v['mean']:.2f}±{v['std']:.2f} n={v['n']} params={v['params']}")
