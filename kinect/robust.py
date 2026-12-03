"""Robustness of trained models (no retraining): tempo rescaling, non-uniform warping, frame dropping,
joint noise and partial observation.  python robust.py --data msr --models ... [--tag main]"""
import argparse, json, os, numpy as np, torch
import data, lkp
from core import normalize_skeleton, resample

PERT = {'tempo': [0.5, 0.71, 1.0, 1.41, 2.0], 'warp': [0.0, 0.25, 0.5, 0.75], 'drop': [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
        'noise': [0.0, 0.02, 0.05, 0.1], 'partial': [0.4, 0.6, 0.8, 1.0]}


def perturb(s, kind, v, rng):
    T = len(s)
    if kind == 'tempo':                     # performed v times faster
        return resample(s, max(3, int(round(T / v))))
    if kind == 'warp':                      # piecewise speed in [2^-v, 2^v] over 4 segments (v=0: identity)
        if v == 0:
            return s
        sp = 2.0 ** rng.uniform(-v, v, 4)
        kin = np.linspace(0, T - 1, 5); kout = np.concatenate([[0], np.cumsum(np.diff(kin) / sp)])
        L = max(3, int(round(kout[-1])) + 1)
        pos = np.interp(np.linspace(0, kout[-1], L), kout, kin)
        i0 = np.floor(pos).astype(int); i1 = np.minimum(i0 + 1, T - 1); a = (pos - i0)[:, None, None]
        return ((1 - a) * s[i0] + a * s[i1]).astype(np.float32)
    if kind == 'drop':
        keep = np.sort(rng.choice(T, max(3, int(round(T * (1 - v)))), replace=False))
        return s[keep]
    if kind == 'noise':
        return (s + rng.normal(0, v, s.shape)).astype(np.float32)
    if kind == 'partial':
        return s[:max(3, int(round(T * v)))]


def load_runner(dname, model, tag, run, body, ncls, kw=None):
    r = lkp.Runner(body, model, head_kw=kw or {})
    ck = torch.load(f'results/models/{tag}/{dname}_{model}_{run}.pt', weights_only=False)
    st = {k.replace('kp.proj.0.', 'kp.proj.').replace('kp.proj.1.', 'kp.ln.'): v for k, v in ck['state'].items()}  # v1 ckpts
    r.net = r.build(ncls); r.net.load_state_dict(st); r.net.eval(); r.mu, r.sd = ck['mu'], ck['sd']
    return r


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--data'); ap.add_argument('--models', nargs='+')
    ap.add_argument('--tag', default='main'); ap.add_argument('--kw', default='{}'); ap.add_argument('--reps', type=int, default=3); ap.add_argument('--dev', action='store_true')
    a = ap.parse_args()
    X, y, sub, body, names, runs = data.load(a.data, dev=a.dev)
    out_fn = f'results/robust_{a.tag}_{a.data}.json'
    res = json.load(open(out_fn)) if os.path.exists(out_fn) else {}
    for m in a.models:
        for tag, seed, tr in runs:
            key = f'{m}|{tag}'
            if key in res or not os.path.exists(f'results/models/{a.tag}/{a.data}_{m}_{tag}.pt'):
                continue
            r = load_runner(a.data, m, a.tag, tag, body, len(names), json.loads(a.kw) if m.endswith('lkp') else None)
            tei = np.where(~tr)[0]; base = [normalize_skeleton(X[i], body) for i in tei]
            out = {}
            for kind, vals in PERT.items():
                for v in vals:
                    accs = []
                    for rep in range(a.reps if kind in ('warp', 'drop', 'noise') and v > 0 else 1):
                        rng = np.random.default_rng(1000 * rep + 7)
                        P = r.proba([perturb(b, kind, v, rng) for b in base], normalized=True)
                        accs.append(float((P.argmax(1) == y[tei]).mean()))
                    out[f'{kind}|{v}'] = float(np.mean(accs))
            res[key] = out
            json.dump(res, open(out_fn, 'w'), indent=1)
            print(a.data, key, {k: round(v, 3) for k, v in out.items() if k.startswith('tempo')}, flush=True)
