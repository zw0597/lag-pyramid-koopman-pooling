"""Four-stream late fusion (weights j,b,jm,bm = 0.6,0.6,0.4,0.4, logits) and exact McNemar tests on NTU RGB+D 60 X-Sub,
full CTR-GCN (GAP, runs/main) versus CTR-GCN + LKP (residual fusion, runs/mainv5). Needs the logits of the release archive.
python ensemble4.py   -> prints the per-stream and fused results of Table 4 and writes ../analysis/ntu60_ensemble.json"""
import json, os, numpy as np
from scipy.stats import binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
S, W = ['j', 'b', 'jm', 'bm'], dict(j=.6, b=.6, jm=.4, bm=.4)


def load(tag, s, head):
    d = os.path.join(HERE, 'runs', tag, f'ntu60_xsub_{s}_{head}_s1')
    return np.load(os.path.join(d, 'logits.npy')), np.load(os.path.join(d, 'labels.npy'))


G = {s: load('main', s, 'gap') for s in S}
K = {s: load('mainv5', s, 'mkp') for s in S}
y = G['j'][1]
assert all((G[s][1] == y).all() and (K[s][1] == y).all() for s in S)
acc = lambda L: 100 * float((L.argmax(1) == y).mean())


def mcnemar(a, b):                                   # n10: LKP right and GAP wrong
    ca, cb = a.argmax(1) == y, b.argmax(1) == y
    n10, n01 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    return n10, n01, float(binomtest(n10, n10 + n01, 0.5).pvalue)


out = {}
for name, ss in [(s, [s]) for s in S] + [('2s', ['j', 'b']), ('4s', S)]:
    fg = sum(W[s] * G[s][0] for s in ss); fk = sum(W[s] * K[s][0] for s in ss)
    n10, n01, p = mcnemar(fk, fg)
    out[name] = dict(gap=acc(fg), lkp=acc(fk), n10=n10, n01=n01, p=p)
    print(f'{name:3s} GAP {acc(fg):.2f}  LKP {acc(fk):.2f}  McNemar {n10}/{n01} p={p:.2g}')
json.dump(out, open(os.path.join(HERE, '..', 'analysis', 'ntu60_ensemble.json'), 'w'), indent=1)
