"""Lag-pyramid Koopman pooling (LKP) for skeleton-based action recognition.

Components
  * features(): joint / bone / velocity channels from a normalized skeleton
  * Encoder: masked spatial-temporal graph convolution producing frame embeddings h_t and latent z_t
  * Heads: GAP, GAP+GMP, covariance (second order), attention, transformer, LSTM, and LKP (ours)
  * Backbones for comparison: LSTM, pseudo-image CNN, ST-GCN, CTR-GCN-lite, ST-Transformer-lite
All modules accept zero-padded batches together with a frame mask, so sequences are processed at native length.
"""
import math, sys, time, random, os
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import build_tree, normalize_skeleton, augment, resample, norm_adj

import os
torch.set_num_threads(int(os.environ.get('NT', 2)))


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def body_parts(body, parent, order):
    """five parts (torso/head, two arms, two legs) as index lists in DFS order."""
    J = body['n_joints']
    ch = {j: [k for k in range(J) if parent[k] == j] for j in range(J)}
    def sub(r):
        out, st = [], [r]
        while st:
            u = st.pop(); out.append(u); st.extend(ch[u])
        return out
    legs = [sub(body['lhip']), sub(body['rhip'])]
    used = set(legs[0]) | set(legs[1]); arms = []
    for j in range(J):
        if j != body['hip'] and len(ch[j]) >= 2 and j not in used:
            for c in ch[j]:
                st = sub(c)
                if len(st) >= 3 and not (set(st) & used):
                    arms.append(st); used |= set(st)
    torso = [j for j in range(J) if j not in used]
    inv = np.empty(J, dtype=int); inv[order] = np.arange(J)
    return [sorted(inv[p].tolist()) for p in [torso] + arms + legs]


def features(seq, parent, order):
    """seq (T,J,3) normalized -> (C=9,T,J): joint, bone, velocity (joints in DFS order)."""
    p = np.where(parent < 0, np.arange(len(parent)), parent)
    bone = seq - seq[:, p]
    vel = np.diff(seq, axis=0, prepend=seq[:1])
    X = np.concatenate([seq, bone, 10 * vel], -1)[:, order]
    return np.ascontiguousarray(X.transpose(2, 0, 1)).astype(np.float32)


# ------------------------------------------------------------------ encoder
class GCNBlock(nn.Module):
    def __init__(self, cin, cout, A, kt=5, stride=1):
        super().__init__()
        self.register_buffer('A', A)
        self.g = nn.Conv2d(cin, cout, 1)
        self.t = nn.Sequential(nn.BatchNorm2d(cout), nn.ReLU(True),
                               nn.Conv2d(cout, cout, (kt, 1), padding=(kt // 2, 0)), nn.BatchNorm2d(cout))
        self.res = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, m):                     # x B,C,T,J ; m B,1,T,1
        h = torch.einsum('bctj,jk->bctk', self.g(x), self.A) * m
        return F.relu(self.t(h) + self.res(x)) * m


class CTRBlock(nn.Module):
    """Channel-wise topology refinement (lite version of CTR-GCN)."""
    def __init__(self, cin, cout, A, kt=5, groups=4, r=8):
        super().__init__()
        self.register_buffer('A', A); self.G = groups
        self.q, self.k = nn.Conv2d(cin, cout // r, 1), nn.Conv2d(cin, cout // r, 1)
        self.ref = nn.Conv2d(cout // r, groups, 1)
        self.alpha = nn.Parameter(torch.zeros(1))
        self.v = nn.Conv2d(cin, cout, 1)
        self.t = nn.Sequential(nn.BatchNorm2d(cout), nn.ReLU(True),
                               nn.Conv2d(cout, cout, (kt, 1), padding=(kt // 2, 0)), nn.BatchNorm2d(cout))
        self.res = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, m):
        B, C, T, J = x.shape
        den = m.sum(2, keepdim=True).clamp_min(1)
        q = (self.q(x) * m).sum(2, keepdim=True) / den; k = (self.k(x) * m).sum(2, keepdim=True) / den
        D = torch.tanh(q.unsqueeze(-1) - k.unsqueeze(-2)).squeeze(2)          # B,c',J,J
        Ag = self.A + self.alpha * self.ref(D)                                  # B,G,J,J
        v = self.v(x); Bc = v.shape[1]
        v = v.view(B, self.G, Bc // self.G, T, J)
        h = torch.einsum('bgctj,bgjk->bgctk', v, Ag).reshape(B, Bc, T, J) * m
        return F.relu(self.t(h) + self.res(x)) * m


class Encoder(nn.Module):
    def __init__(self, cin, A, chs=(64, 64, 96), block='gcn', kt=5, parts=None):
        super().__init__()
        self.parts = parts
        J = A.shape[0]
        self.bn0 = nn.BatchNorm1d(cin * J)
        Blk = GCNBlock if block == 'gcn' else CTRBlock
        self.blocks = nn.ModuleList()
        c = cin
        for co in chs:
            self.blocks.append(Blk(c, co, A, kt)); c = co
        self.out = c * (len(parts) if parts else 1)

    def forward(self, x, mask):                  # x B,C,T,J ; mask B,T
        B, C, T, J = x.shape
        x = self.bn0(x.permute(0, 1, 3, 2).reshape(B, C * J, T)).reshape(B, C, J, T).permute(0, 1, 3, 2)
        m = mask[:, None, :, None]
        x = x * m
        for b in self.blocks:
            x = b(x, m)
        if self.parts:                           # part-wise joint pooling -> B,T,P*C
            return torch.cat([x[..., p].mean(3) for p in self.parts], 1).transpose(1, 2)
        return x.mean(3).transpose(1, 2)        # B,T,C  (joint-averaged frame embedding)


# ------------------------------------------------------------------ pooling heads
def masked_mean(h, mask):
    return (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)


def masked_max(h, mask):
    return h.masked_fill(mask[..., None] < 0.5, -1e4).max(1).values


class KoopmanPyramid(nn.Module):
    """Lag-pyramid Koopman pooling.
    z_t = W h_t (LayerNorm);  for each lag tau_k = 2^{k/s}:  K_k = C_tau (C_0 + lam I)^{-1}  on augmented z~=[z;1].
    Lag-axis shared conv + masked max over lags -> tempo-shift invariant descriptor.
    """
    def __init__(self, cin, d=16, n_lags=8, per_oct=2, lam=1.0, out=128, agg='convmax', min_pairs=6, pdrop=0.0,
                 heads=1, sg_detach=False):
        super().__init__()
        self.H, self.sg_detach = heads, sg_detach
        self.drop = nn.Dropout(pdrop)
        self.d, self.lam, self.per_oct, self.agg, self.min_pairs = d, lam, per_oct, agg, min_pairs
        self.taus = [2 ** (k / per_oct) for k in range(n_lags)]
        self.proj = nn.Linear(cin, heads * d); self.ln = nn.LayerNorm(d)
        D = heads * d * (d + 1)
        if agg == 'convmax':
            self.lagconv = nn.Sequential(nn.Conv1d(D, out, 3, padding=1, groups=heads), nn.GELU(),
                                         nn.Conv1d(out, out, 3, padding=1))
            self.outdim = out
        elif agg == 'concat':
            self.lagconv = nn.Linear(D * n_lags, out); self.outdim = out
        else:                                   # 'mean' over lags of a shared MLP
            self.lagconv = nn.Sequential(nn.Linear(D, out), nn.GELU(), nn.Linear(out, out)); self.outdim = out

    @staticmethod
    def shift(z, tau):
        """z(t+tau) with linear interpolation; returns B,T,d (zeros beyond end)."""
        B, T, d = z.shape
        i0 = int(math.floor(tau)); f = tau - i0
        a = torch.zeros_like(z); b = torch.zeros_like(z)
        if i0 < T:
            a[:, :T - i0] = z[:, i0:]
        if i0 + 1 < T:
            b[:, :T - i0 - 1] = z[:, i0 + 1:]
        return (1 - f) * a + f * b if f > 0 else a

    def operators(self, h, mask):
        """returns K (B*H,L,d,d+1), lag validity (B*H,L), latent z (multi-head: heads are folded into the batch)."""
        B0, T0, _ = h.shape
        z = self.ln(self.proj(h).view(B0, T0, self.H, self.d)).permute(0, 2, 1, 3).reshape(B0 * self.H, T0, self.d)
        mask = mask.repeat_interleave(self.H, 0)
        z = z * mask[..., None]
        B, T, d = z.shape
        lens = mask.sum(1)
        zt = torch.cat([z, mask[..., None]], -1)                        # augmented [z;1]
        Ks, val = [], []
        I = torch.eye(d + 1, device=z.device)
        for tau in self.taus:
            zn = self.shift(z, tau)
            t = torch.arange(T, device=z.device)[None].float()
            pm = ((t + tau) <= (lens[:, None] - 1)).float() * mask   # valid pair mask
            n = pm.sum(1).clamp_min(1)[:, None, None]
            C0 = torch.einsum('bti,btj,bt->bij', zt, zt, pm) / n
            Ct = torch.einsum('bti,btj,bt->bij', zn, zt, pm) / n
            reg = self.lam * (torch.diagonal(C0, dim1=1, dim2=2).sum(-1) / (d + 1))[:, None, None] + 1e-4
            K = torch.linalg.solve(C0 + reg * I, Ct.transpose(1, 2)).transpose(1, 2)   # Ct (C0+reg)^-1
            v = (pm.sum(1) >= self.min_pairs).float()
            if not val:                                   # the smallest lag is always kept (needs >= 1 pair)
                v = torch.maximum(v, (pm.sum(1) >= 1).float())
            Ks.append(K); val.append(v)
        return torch.stack(Ks, 1), torch.stack(val, 1), z

    def forward(self, h, mask):
        K, val, z = self.operators(h, mask)
        BH, L = K.shape[:2]; B = BH // self.H
        if self.training and self.sg_detach:
            self._Ksg, self._valsg = self.operators(h.detach(), mask)[:2]
        else:
            self._Ksg, self._valsg = K, val
        Fv = self.drop(K.view(B, self.H, L, -1).permute(0, 2, 1, 3).reshape(B, L, -1))
        val = val.view(B, self.H, L)[:, 0]
        if self.agg == 'convmax':
            G = self.lagconv(Fv.transpose(1, 2)).transpose(1, 2)        # B,L,out
            G = G.masked_fill(val[..., None] < 0.5, -1e4)
            out = G.max(1).values
        elif self.agg == 'concat':
            out = self.lagconv((Fv * val[..., None]).reshape(B, -1))
        else:
            G = self.lagconv(Fv)
            out = (G * val[..., None]).sum(1) / val.sum(1, keepdim=True).clamp_min(1)
        self._K, self._val = K, val
        return out

    def semigroup_loss(self):
        """|| K_{2tau} - K_tau o K_tau ||^2 (affine composition), averaged over valid lag pairs."""
        K, val = self._Ksg, self._valsg
        s = self.per_oct; d = K.shape[2]
        if K.shape[1] <= s:
            return K.new_zeros(())
        A1, b1 = K[:, :-s, :, :d], K[:, :-s, :, d:]
        A2, b2 = K[:, s:, :, :d], K[:, s:, :, d:]
        cA = A1 @ A1; cb = A1 @ b1 + b1
        err = ((A2 - cA) ** 2).sum((-1, -2)) + ((b2 - cb) ** 2).sum((-1, -2))
        nrm = (A2 ** 2).sum((-1, -2)) + (b2 ** 2).sum((-1, -2)) + 1e-3
        w = val[:, :-s] * val[:, s:]
        return (err / nrm * w).sum() / w.sum().clamp_min(1)


class Head(nn.Module):
    def __init__(self, kind, cin, ncls, **kw):
        super().__init__()
        self.kind = kind
        if kind == 'gap':
            dim = cin
        elif kind == 'gapgmp':
            dim = 2 * cin
        elif kind == 'cov':
            self.p = nn.Linear(cin, 32); dim = cin + 32 * 33 // 2
        elif kind == 'gapmlp':
            self.m = nn.Sequential(nn.Linear(cin, 256), nn.GELU(), nn.Linear(256, 128)); dim = cin + 128
        elif kind == 'attn':
            self.a = nn.Sequential(nn.Linear(cin, 64), nn.Tanh(), nn.Linear(64, 1)); dim = cin
        elif kind == 'tf':
            self.pe = nn.Parameter(torch.zeros(1, 512, cin))
            self.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(cin, 4, 2 * cin, 0.1, batch_first=True), 1)
            dim = cin
        elif kind == 'lstm':
            self.rnn = nn.LSTM(cin, cin, 1, batch_first=True); dim = cin
        elif kind.startswith('lkp'):
            kw = dict(kw); self.fuse = kw.pop('fuse', 0.0)   # >0: late fusion with branch dropout probability
            self.res = kw.pop('res', False); kdrop = kw.pop('kdrop', 0.5)   # zero-init residual fusion (as on NTU)
            self.kp = KoopmanPyramid(cin, **kw); dim = cin + self.kp.outdim
            if self.res:
                dim = cin
                self.fc_r = nn.Sequential(nn.Dropout(kdrop), nn.Linear(self.kp.outdim, ncls))
                nn.init.zeros_(self.fc_r[1].weight); nn.init.zeros_(self.fc_r[1].bias)
            if self.fuse:
                dim = cin
                self.fc_r = nn.Sequential(nn.Dropout(0.5), nn.Linear(self.kp.outdim, ncls))
        self.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(dim, ncls))

    def forward(self, h, mask):
        k = self.kind
        if k == 'gap':
            f = masked_mean(h, mask)
        elif k == 'gapgmp':
            f = torch.cat([masked_mean(h, mask), masked_max(h, mask)], 1)
        elif k == 'cov':
            z = self.p(h); mu = masked_mean(z, mask); zc = (z - mu[:, None]) * mask[..., None]
            C = zc.transpose(1, 2) @ zc / mask.sum(1).clamp_min(1)[:, None, None]
            iu = torch.triu_indices(32, 32)
            c = C[:, iu[0], iu[1]]; c = torch.sign(c) * torch.sqrt(c.abs() + 1e-8)
            f = torch.cat([masked_mean(h, mask), F.normalize(c, dim=1)], 1)
        elif k == 'gapmlp':
            g = masked_mean(h, mask); f = torch.cat([g, self.m(g)], 1)
        elif k == 'attn':
            w = self.a(h).squeeze(-1).masked_fill(mask < 0.5, -1e4).softmax(1)
            f = (w[..., None] * h).sum(1)
        elif k == 'tf':
            T = h.shape[1]
            f = masked_mean(self.tf(h + self.pe[:, :T], src_key_padding_mask=mask < 0.5), mask)
        elif k == 'lstm':
            lens = mask.sum(1).long().cpu()
            out, _ = self.rnn(nn.utils.rnn.pack_padded_sequence(h, lens, batch_first=True, enforce_sorted=False))
            out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=h.shape[1])
            f = masked_mean(out, mask)
        else:
            g, r = masked_mean(h, mask), self.kp(h, mask)
            if getattr(self, 'res', False):
                return self.fc(g) + self.fc_r(r)
            if getattr(self, 'fuse', 0):
                lr = self.fc_r(r)
                if self.training:
                    keep = (torch.rand(lr.shape[0], 1) > self.fuse).float()
                    lr = lr * keep
                return self.fc(g) + lr
            f = torch.cat([g, r], 1)
        return self.fc(f)


class Net(nn.Module):
    def __init__(self, cin, ncls, A, head='lkp', block='gcn', parts=None, kt=5, **kw):
        super().__init__()
        self.enc = Encoder(cin, A, block=block, parts=parts, kt=kt)
        self.head = Head(head, self.enc.out, ncls, **kw)

    def forward(self, x, mask):
        return self.head(self.enc(x, mask), mask)


class LSTMNet(nn.Module):
    def __init__(self, cin, ncls, J, hid=128):
        super().__init__()
        self.lstm = nn.LSTM(cin * J, hid, 2, batch_first=True, dropout=0.3)
        self.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(hid, ncls))

    def forward(self, x, mask):
        B, C, T, J = x.shape
        lens = mask.sum(1).long().cpu()
        out, _ = self.lstm(nn.utils.rnn.pack_padded_sequence(x.permute(0, 2, 1, 3).reshape(B, T, C * J), lens,
                                                             batch_first=True, enforce_sorted=False))
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=T)
        return self.fc(masked_mean(out, mask))


class STTransformer(nn.Module):
    """Spatial transformer over joints per frame, then temporal transformer (lite ST-TR style)."""
    def __init__(self, cin, ncls, J, dm=64):
        super().__init__()
        self.emb = nn.Linear(cin, dm); self.jpe = nn.Parameter(torch.zeros(1, 1, J, dm))
        self.sp = nn.TransformerEncoder(nn.TransformerEncoderLayer(dm, 4, 2 * dm, 0.1, batch_first=True), 1)
        self.tpe = nn.Parameter(torch.zeros(1, 512, dm))
        self.tp = nn.TransformerEncoder(nn.TransformerEncoderLayer(dm, 4, 2 * dm, 0.1, batch_first=True), 2)
        self.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(dm, ncls))

    def forward(self, x, mask):
        B, C, T, J = x.shape
        e = self.emb(x.permute(0, 2, 3, 1)) + self.jpe                     # B,T,J,dm
        e = self.sp(e.reshape(B * T, J, -1)).reshape(B, T, J, -1).mean(2)
        e = self.tp(e + self.tpe[:, :T], src_key_padding_mask=mask < 0.5)
        return self.fc(masked_mean(e, mask))


class PseudoImageCNN(nn.Module):
    """Fixed-length pseudo-image CNN (Du et al. 2015 style): resample to 32 frames, conv over (T,J), flatten."""
    def __init__(self, cin, ncls, J, T=32):
        super().__init__()
        self.T = T
        c = [cin, 32, 64, 64]
        self.f = nn.Sequential(*[m for i in range(3) for m in (nn.Conv2d(c[i], c[i + 1], 3, padding=1),
                                                                 nn.BatchNorm2d(c[i + 1]), nn.ReLU(True))],
                               nn.MaxPool2d((2, 1)))
        self.fc = nn.Sequential(nn.Flatten(), nn.Dropout(0.5), nn.Linear(64 * (T // 2) * J, 256), nn.ReLU(True),
                                nn.Dropout(0.5), nn.Linear(256, ncls))

    def forward(self, x, mask):
        out = []
        for b in range(x.shape[0]):
            L = int(mask[b].sum())
            out.append(F.interpolate(x[b:b + 1, :, :L], size=(self.T, x.shape[3]), mode='bilinear', align_corners=True))
        return self.fc(self.f(torch.cat(out)))


# ------------------------------------------------------------------ pipeline
MODELS = ['lstm', 'cnn', 'stgcn', 'ctrgcn', 'sttr',
          'gcn+gap', 'gcn+gapgmp', 'gcn+cov', 'gcn+attn', 'gcn+tf', 'gcn+lstm', 'gcn+lkp',
          'ctr+gap', 'ctr+lkp']


class Runner:
    def __init__(self, body, model='gcn+lkp', epochs=80, lr=1e-3, bs=32, seed=0, aug=True, sg=0.1,
                 head_kw=None, min_T=4, bucket=False):
        self.body, self.model, self.epochs, self.lr, self.bs, self.seed = body, model, epochs, lr, bs, seed
        self.aug = dict(height=1, rotate=1, speed=1, jitter=1) if aug else {}
        self.sg, self.head_kw, self.min_T, self.bucket = sg, head_kw or {}, min_T, bucket
        self.parent, self.order = build_tree(body)
        self.J = body['n_joints']

    def build(self, ncls):
        A = norm_adj(self.body, self.order); m = self.model
        if m == 'lstm':
            return LSTMNet(9, ncls, self.J)
        if m == 'cnn':
            return PseudoImageCNN(9, ncls, self.J)
        if m == 'stgcn':
            return Net(9, ncls, A, head='gap', block='gcn')
        if m == 'ctrgcn':
            return Net(9, ncls, A, head='gap', block='ctr')
        if m == 'sttr':
            return STTransformer(9, ncls, self.J)
        blk, hd = m.split('+')
        parts = body_parts(self.body, self.parent, self.order) if blk.startswith('p') else None
        return Net(9, ncls, A, head=hd, block='ctr' if 'ctr' in blk else 'gcn', parts=parts, kt=1 if 'sgcn' in blk else 5,
                   **(self.head_kw if hd == 'lkp' else {}))

    def feat(self, s):
        return (features(s, self.parent, self.order) - self.mu) / self.sd

    def batch(self, seqs):
        T = max(len(s) for s in seqs)
        X = np.zeros((len(seqs), 9, T, self.J), np.float32); M = np.zeros((len(seqs), T), np.float32)
        for i, s in enumerate(seqs):
            X[i, :, :len(s)] = self.feat(s); M[i, :len(s)] = 1
        return torch.from_numpy(X), torch.from_numpy(M)

    def prep(self, s, normalized=False):
        b = s if normalized else normalize_skeleton(s, self.body)
        if len(b) < self.min_T:
            b = resample(b, self.min_T)
        return b

    def fit(self, seqs, y, ncls, log=None):
        set_seed(self.seed); rng = np.random.default_rng(self.seed)
        base = [self.prep(s) for s in seqs]
        P = np.concatenate([features(b, self.parent, self.order).reshape(9, -1) for b in base], 1)
        self.mu = P.mean(1)[:, None, None].astype(np.float32); self.sd = (P.std(1)[:, None, None] + 1e-4).astype(np.float32)
        self.net = self.build(ncls)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=5e-4)
        steps = self.epochs * math.ceil(len(base) / self.bs)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, self.lr, total_steps=steps, pct_start=0.15)
        y = np.asarray(y); t0 = time.time(); lens = np.array([len(b) for b in base], float)
        for ep in range(self.epochs):
            self.net.train(); tot = 0
            # length-bucketed mini-batches (less zero padding): sort by jittered length, chunk, shuffle chunk order
            if self.bucket:
                order = np.argsort(lens * rng.uniform(0.8, 1.25, len(base)))
            else:
                order = rng.permutation(len(base))
            chunks = [order[i:i + self.bs] for i in range(0, len(base), self.bs)]
            for ci in (rng.permutation(len(chunks)) if self.bucket else range(len(chunks))):
                idx = chunks[ci]
                sb = [augment(base[k], self.body, self.parent, self.order, self.aug, rng) if self.aug else base[k] for k in idx]
                sb = [s if len(s) >= self.min_T else resample(s, self.min_T) for s in sb]
                X, M = self.batch(sb)
                logits = self.net(X, M)
                loss = F.cross_entropy(logits, torch.from_numpy(y[idx]).long(), label_smoothing=0.1)
                if self.sg > 0 and hasattr(self.net, 'head') and hasattr(self.net.head, 'kp'):
                    loss = loss + self.sg * self.net.head.kp.semigroup_loss()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
                opt.step(); sch.step(); tot += loss.item() * len(idx)
            if log and (ep % 20 == 0 or ep == self.epochs - 1):
                print(f'   ep{ep} loss {tot / len(base):.3f} {time.time() - t0:.0f}s', file=log, flush=True)
        self.train_s = time.time() - t0
        self.net.eval(); return self

    @torch.no_grad()
    def proba(self, seqs, normalized=False, bs=64):
        self.net.eval(); out = []
        b = [self.prep(s, normalized) for s in seqs]
        for i in range(0, len(b), bs):
            X, M = self.batch(b[i:i + bs])
            out.append(F.softmax(self.net(X, M), 1).numpy())
        return np.concatenate(out)

    def n_params(self):
        return sum(p.numel() for p in self.net.parameters())
