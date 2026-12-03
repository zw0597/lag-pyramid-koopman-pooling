"""Analysis of learned lag-pyramid Koopman operators:
 (1) empirical lag-shift equivariance under tempo rescaling (rho = 2^{m/s}),
 (2) semigroup consistency K_{2tau} vs K_tau o K_tau,
 (3) eigenvalue spectra of the linear part M_tau.
python analysis.py --data msr --tag main [--tag2 abl_nosg]"""
import argparse, json, numpy as np, torch
import data
from robust import load_runner, perturb
from core import normalize_skeleton


@torch.no_grad()
def operators(r, seqs):
    """returns list of (K (L,d,d+1), val (L,)) per sequence."""
    out = []
    kp = r.net.head.kp
    for s in seqs:
        X, M = r.batch([r.prep(s, normalized=True)])
        h = r.net.enc(X, M)
        K, val, z = kp.operators(h, M)              # heads are folded into the batch: (H, L, d, d+1)
        out.append([(K[i].numpy(), val[i].numpy(), z[i].numpy()) for i in range(K.shape[0])])
    return out


def equiv_stats(r, base, per_oct=2):
    res = {}
    O = operators(r, base)
    for m in (-2, -1, 1, 2):                       # rho = 2^{m/s}
        rho = 2 ** (m / per_oct)
        Op = operators(r, [perturb(b, 'tempo', rho, None) for b in base])
        e_shift, e_same, C = [], [], np.zeros((8, 8)); n = np.zeros((8, 8))
        for (K, v, _), (Kp, vp, _) in ((a, b) for oa, ob in zip(O, Op) for a, b in zip(oa, ob)):
            L = len(K)
            for k in range(L):
                j = k + m
                if 0 <= j < L and vp[k] > 0 and v[j] > 0 and v[k] > 0:
                    nr = np.linalg.norm(K[j]) + 1e-8
                    e_shift.append(np.linalg.norm(Kp[k] - K[j]) / nr)
                    e_same.append(np.linalg.norm(Kp[k] - K[k]) / (np.linalg.norm(K[k]) + 1e-8))
            for k in range(L):
                for j in range(L):
                    if vp[k] > 0 and v[j] > 0:
                        a, b = Kp[k].ravel(), K[j].ravel()
                        C[k, j] += a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8); n[k, j] += 1
        res[str(m)] = dict(shift=float(np.median(e_shift)), same=float(np.median(e_same)),
                           shift_mean=float(np.mean(e_shift)), same_mean=float(np.mean(e_same)),
                           cos=(C / np.maximum(n, 1)).tolist())
    # semigroup residual on clean data
    sg = []
    for K, v, _ in (h for o in O for h in o):
        d = K.shape[1]
        for k in range(len(K) - per_oct):
            if v[k] > 0 and v[k + per_oct] > 0:
                A1, b1 = K[k][:, :d], K[k][:, d:]
                comp = np.concatenate([A1 @ A1, A1 @ b1 + b1], 1)
                sg.append(np.linalg.norm(K[k + per_oct] - comp) / (np.linalg.norm(K[k + per_oct]) + 1e-8))
    res['semigroup'] = float(np.median(sg)); res['semigroup_all'] = [float(x) for x in sg]
    return res, O


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--data', default='msr'); ap.add_argument('--tags', nargs='+', default=['main'])
    ap.add_argument('--run', default='seed0'); ap.add_argument('--kw', default='{}'); a = ap.parse_args()
    X, y, sub, body, names, runs = data.load(a.data)
    tr = [t for t in runs if t[0] == a.run][0][2]
    tei = np.where(~tr)[0]; base = [normalize_skeleton(X[i], body) for i in tei]
    out = {}
    for tag in a.tags:
        r = load_runner(a.data, 'pgcn+lkp', tag, a.run, body, len(names), json.loads(a.kw))
        st, O = equiv_stats(r, base)
        out[tag] = st
        # spectra of M_tau for lag index 0 and 2 (tau=1, tau=2)
        spec = {}
        for k in (0, 2, 4):
            spec[str(k)] = [np.linalg.eigvals(K[k][:, :K.shape[1]]).tolist() if v[k] > 0 else None for o in O for K, v, _ in o]
        H = len(O[0])
        np.save(f'results/spec_{a.data}_{tag}_{a.run}.npy', dict(spec=spec, y=np.repeat(y[tei], H), names=names), allow_pickle=True)
        print(tag, {m: (round(v['shift'], 3), round(v['same'], 3)) for m, v in st.items() if not m.startswith('semigroup')}, 'sg', round(st['semigroup'], 3))
    json.dump(out, open(f'results/equiv_{a.data}_{a.run}.json', 'w'))
