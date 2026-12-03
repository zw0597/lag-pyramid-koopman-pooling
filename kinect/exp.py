"""python exp.py --data msr --models gcn+gap gcn+lkp [--runs seed0] [--tag main] [--epochs 80] [--kw json]"""
import argparse, json, os, time, numpy as np, torch
import data, lkp

ap = argparse.ArgumentParser()
ap.add_argument('--data'); ap.add_argument('--models', nargs='+'); ap.add_argument('--runs', nargs='*')
ap.add_argument('--tag', default='main'); ap.add_argument('--epochs', type=int, default=80)
ap.add_argument('--sg', type=float, default=0.1); ap.add_argument('--kw', default='{}'); ap.add_argument('--noaug', action='store_true'); ap.add_argument('--dev', action='store_true')
a = ap.parse_args()
X, y, sub, body, names, runs = data.load(a.data, dev=a.dev)
os.makedirs(f'results/{a.tag}', exist_ok=True); os.makedirs(f'results/models/{a.tag}', exist_ok=True)
log = open(f'logs/{a.tag}_{a.data}.log', 'a')
for m in a.models:
    for tag, seed, tr in runs:
        if a.runs and tag not in a.runs:
            continue
        fn = f'results/{a.tag}/{a.data}_{m}_{tag}.npz'
        if os.path.exists(fn):
            continue
        r = lkp.Runner(body, m, epochs=a.epochs, seed=seed, sg=a.sg if m.endswith('lkp') else 0, head_kw=json.loads(a.kw),
                       aug=not a.noaug)
        tri, tei = np.where(tr)[0], np.where(~tr)[0]
        r.fit([X[i] for i in tri], y[tri], len(names), log=log)
        t0 = time.time(); P = r.proba([X[i] for i in tei]); ms = 1000 * (time.time() - t0) / len(tei)
        acc = float((P.argmax(1) == y[tei]).mean())
        np.savez(fn, P=P, y=y[tei], idx=tei, params=r.n_params(), train_s=r.train_s, infer_ms=ms)
        torch.save(dict(state=r.net.state_dict(), mu=r.mu, sd=r.sd), f'results/models/{a.tag}/{a.data}_{m}_{tag}.pt')
        print(f'{a.data} {m} {tag} acc {acc:.4f} params {r.n_params()} train {r.train_s:.0f}s infer {ms:.1f}ms', file=log, flush=True)
        print(f'{a.data} {m} {tag} acc {acc:.4f} train {r.train_s:.0f}s', flush=True)
