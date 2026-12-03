"""Multi-stream late fusion of saved last-epoch logits (CTR-GCN weights j,b,jm,bm = 0.6,0.6,0.4,0.4).
python ensemble.py runs/main ntu60 xsub mkp [seed]"""
import os, sys, glob, numpy as np

W = dict(j=0.6, b=0.6, jm=0.4, bm=0.4)


def softmax(x):
    e = np.exp(x - x.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)


def fuse(root, data, split, head, seed=1, streams=('j', 'b', 'jm', 'bm')):
    acc, S, Y = {}, 0, None
    for s in streams:
        d = os.path.join(root, f'{data}_{split}_{s}_{head}_s{seed}')
        if not os.path.exists(os.path.join(d, 'logits.npy')):
            continue
        L, y = np.load(os.path.join(d, 'logits.npy')), np.load(os.path.join(d, 'labels.npy'))
        Y = y if Y is None else Y; assert (Y == y).all()
        acc[s] = float((L.argmax(1) == y).mean()); S = S + W[s] * L
        n = sum(k in W for k in acc)
        if n > 1:
            acc[f'fused_{n}s'] = float((S.argmax(1) == Y).mean())
    return acc


if __name__ == '__main__':
    root, data, split, head = sys.argv[1:5]; seed = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    for k, v in fuse(root, data, split, head, seed).items():
        print(f'{k:12s} {100 * v:.2f}')
