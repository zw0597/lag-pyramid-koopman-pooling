"""Five-stream late fusion on NTU RGB+D 60 X-Sub: the four 3D streams of Table 4 (full CTR-GCN, weights j,b,jm,bm =
0.6,0.6,0.4,0.4) plus the frozen per-frame 2D-keypoint stream (CTR-GCN-S on the HRNet keypoints released with PoseConv3D),
weight 0.6 = the joint-stream weight; 0.4 and 1.0 are also reported. GAP models are fused with GAP models, LKP with LKP.
Exact McNemar test LKP vs GAP on the same test set.  python ensemble5.py -> analysis/ntu60_ensemble5.json"""
import json, os, numpy as np
from scipy.stats import binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
S, W = ['j', 'b', 'jm', 'bm'], dict(j=.6, b=.6, jm=.4, bm=.4)
ld = lambda p: (np.load(os.path.join(HERE, p, 'logits.npy')), np.load(os.path.join(HERE, p, 'labels.npy')))
G = {s: ld(f'runs/main/ntu60_xsub_{s}_gap_s1') for s in S}
K = {s: ld(f'runs/mainv5/ntu60_xsub_{s}_mkp_s1') for s in S}
F = {h: ld(f'runs/frozen/ntu60_xsub_hr2d_{h}_s1') for h in ('gap', 'mkp')}
y = G['j'][1]
assert all((v[1] == y).all() for v in list(G.values()) + list(K.values()) + list(F.values()))
acc = lambda L: 100 * float((L.argmax(1) == y).mean())


def mcnemar(a, b):
    ca, cb = a.argmax(1) == y, b.argmax(1) == y
    n10, n01 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    return n10, n01, float(binomtest(n10, n10 + n01, 0.5).pvalue)


g4 = sum(W[s] * G[s][0] for s in S); k4 = sum(W[s] * K[s][0] for s in S)
out = {'4s': dict(gap=acc(g4), lkp=acc(k4))}
for w in (0.4, 0.6, 1.0):
    g5, k5 = g4 + w * F['gap'][0], k4 + w * F['mkp'][0]
    n10, n01, p = mcnemar(k5, g5)
    out[f'5s_w{w}'] = dict(gap=acc(g5), lkp=acc(k5), n10=n10, n01=n01, p=p)
os.makedirs(os.path.join(HERE, 'analysis'), exist_ok=True)
json.dump(out, open(os.path.join(HERE, 'analysis', 'ntu60_ensemble5.json'), 'w'), indent=1)
for k, v in out.items():
    print(k, ' '.join(f'{a}={b:.4g}' for a, b in v.items()))
