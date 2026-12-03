"""Controlled synthetic study of tempo generalisation.
Four classes of planar motions {clockwise, counter-clockwise} x {expanding, contracting} spirals, observed through a
fixed random nonlinear lifting to 24-D 'frame features'.  Time reversal maps class pairs onto each other, so any
order-agnostic pooling (GAP) is at chance on half of the pairs.  Training tempo: angular speed w in [0.3, 0.6] rad/frame;
test: the same motions performed rho times faster/slower (rho in [1/4, 4]).  Frame encoder = per-frame MLP (no temporal
mixing), so the latent observables are instantaneous and Theorem 1 applies exactly up to sampling effects."""
import json, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import lkp
torch.set_num_threads(1)
rng0 = np.random.default_rng(0)
Wlift = rng0.normal(0, 1, (4, 24)).astype(np.float32)


def sample(n, rho=1.0, rng=None, T0=48):
    X, y = [], []
    for i in range(n):
        c = rng.integers(4); cw = 1 if c % 2 == 0 else -1; grow = 1 if c < 2 else -1
        w = rng.uniform(0.3, 0.6) * rho; a = rng.uniform(0.01, 0.02) * rho * grow
        T = int(rng.integers(T0 // 2, T0 + 1)); T = max(6, int(round(T / rho)))
        t = np.arange(T); ph = rng.uniform(0, 2 * np.pi)
        r = np.exp(a * (t - T / 2)); p = np.stack([r * np.cos(cw * w * t + ph), r * np.sin(cw * w * t + ph)], 1)
        f = np.concatenate([p, p ** 2 - 0.5], 1)                       # 4-D state-dependent observables
        x = np.tanh(f @ Wlift) + rng.normal(0, 0.02, (T, 24))
        X.append(x.astype(np.float32)); y.append(c)
    return X, np.array(y)


class FrameNet(nn.Module):
    def __init__(self, head, ncls=4, **kw):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(24, 64), nn.GELU(), nn.Linear(64, 64))
        self.h = lkp.Head(head, 64, ncls, **kw)

    def forward(self, x, m):
        return self.h(self.f(x) * m[..., None], m)


def batch(X):
    T = max(len(x) for x in X); B = np.zeros((len(X), T, 24), np.float32); M = np.zeros((len(X), T), np.float32)
    for i, x in enumerate(X):
        B[i, :len(x)] = x; M[i, :len(x)] = 1
    return torch.from_numpy(B), torch.from_numpy(M)


def run(head, seed, kw=None, sg=0.0, epochs=40):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    Xtr, ytr = sample(800, 1.0, rng)
    net = FrameNet(head, **(kw or {})); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    for ep in range(epochs):
        net.train(); perm = rng.permutation(len(Xtr))
        for i in range(0, len(perm), 32):
            idx = perm[i:i + 32]; x, m = batch([Xtr[j] for j in idx])
            loss = F.cross_entropy(net(x, m), torch.from_numpy(ytr[idx]).long())
            if sg > 0:
                loss = loss + sg * net.h.kp.semigroup_loss()
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval(); out = {}
    out_ext = {}
    for rho in [0.25, 0.35, 0.5, 0.71, 1.0, 1.41, 2.0, 2.83, 4.0]:
        Xte, yte = sample(400, rho, np.random.default_rng(10_000 + seed))
        with torch.no_grad():
            x, m = batch(Xte); out[str(rho)] = float((net(x, m).argmax(1).numpy() == yte).mean())
            if head == 'lkp' and (kw is None or 'agg' not in kw):
                t0 = net.h.kp.taus; net.h.kp.taus = [2 ** (k / 2) for k in range(12)]
                out_ext[str(rho)] = float((net(x, m).argmax(1).numpy() == yte).mean()); net.h.kp.taus = t0
    if out_ext:
        out['ext'] = out_ext
    return out


if __name__ == '__main__':
    CF = {'GAP': ('gap', None, 0), 'Attention': ('attn', None, 0), 'LSTM': ('lstm', None, 0), 'Transformer': ('tf', None, 0),
          'LKP-concat': ('lkp', dict(agg='concat'), 0.1), 'LKP (no $\\mathcal{L}_{sg}$)': ('lkp', None, 0.0),
          'LKP': ('lkp', None, 0.1), 'LKP-v2': ('lkp', dict(heads=4), 0.0)}
    import os
    res = json.load(open('results/synth.json')) if os.path.exists('results/synth.json') else {}
    for name, (h, kw, sg) in CF.items():
        if name in res and name != 'LKP':
            continue
        res[name] = [run(h, s, kw, sg) for s in range(3)]
        print(name, {k: round(np.mean([r[k] for r in res[name]]), 3) for k in res[name][0] if k != 'ext'}, flush=True)
        json.dump(res, open('results/synth.json', 'w'), indent=1)
