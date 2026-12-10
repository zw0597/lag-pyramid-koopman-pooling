"""SGN / SGN+LKP / SGN+MLP: last-epoch accuracy per run, mean+-sd over seeds, exact McNemar per seed."""
import glob, json, os, re, numpy as np
from scipy.stats import binomtest
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs')
runs = {}
for f in glob.glob(f'{R}/sgn*/*/final.json'):
    d = os.path.dirname(f); tag = os.path.basename(os.path.dirname(d))
    m = re.match(r'(ntu\d+)_(\w+?)_j_(\w+)_s(\d+)', os.path.basename(d))
    runs[(tag, m[1], m[2], m[3], int(m[4]))] = d
out = {}
for key in sorted({k[:3] for k in runs}):
    res = {}
    for h in ('max', 'mkp', 'mlp'):
        seeds = sorted(k[4] for k in runs if k[:3] == key and k[3] == h)
        accs = [json.load(open(f'{runs[key + (h, s)]}/final.json'))['final'] * 100 for s in seeds]
        if accs:
            res[h] = dict(seeds=seeds, acc=accs, mean=float(np.mean(accs)), sd=float(np.std(accs, ddof=1)) if len(accs) > 1 else None)
    tests = []
    for a, b in (('max', 'mkp'), ('max', 'mlp'), ('mlp', 'mkp')):
        for s in sorted(set(res.get(a, {}).get('seeds', [])) & set(res.get(b, {}).get('seeds', []))):
            y = np.load(f'{runs[key + (a, s)]}/labels.npy')
            pa = np.load(f'{runs[key + (a, s)]}/logits.npy').argmax(1) == y
            pb = np.load(f'{runs[key + (b, s)]}/logits.npy').argmax(1) == y
            n01, n10 = int((~pa & pb).sum()), int((pa & ~pb).sum())
            tests.append(dict(a=a, b=b, seed=s, b_only=n01, a_only=n10, p=binomtest(n01, n01 + n10).pvalue,
                              diff=100 * (pb.mean() - pa.mean())))
    out['/'.join(key)] = dict(results=res, mcnemar=tests)
    print('/'.join(key))
    for h, r in res.items():
        print(f"  {h:4s} {r['mean']:.2f}" + (f" +- {r['sd']:.2f}" if r['sd'] else '') + f"  {['%.2f' % x for x in r['acc']]}")
    for t in tests:
        print(f"  {t['b']} vs {t['a']} s{t['seed']}: {t['diff']:+.2f}  ({t['b_only']}/{t['a_only']}, p={t['p']:.2g})")
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'analysis', 'sgn_stats.json'), 'w'), indent=1)
