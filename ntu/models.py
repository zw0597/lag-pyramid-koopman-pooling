"""CTR-GCN backbone (faithful re-implementation of Chen et al., ICCV 2021) + Koopman aggregation heads.

Heads (applied to the backbone feature map x: (N*M, C, T, V)):
  gap   : global average pooling over (T, V, M)  -- the original CTR-GCN head
  lkp   : Lag-pyramid Koopman pooling (v1 of the paper): single latent, max over lags, + GAP
  mkp   : multi-head, part-aware, multi-stage Koopman pooling (v2), see KoopmanPool
"""
import math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F


class Conv2d(nn.Conv2d):
    """Conv2d that runs in channels_last: on Apple MPS the NCHW weight-gradient kernel is ~15x slower."""
    def forward(self, x):
        return super().forward(x.contiguous(memory_format=torch.channels_last))


# ----------------------------------------------------------------------------- graph
def edge2mat(link, V):
    A = np.zeros((V, V))
    for i, j in link:
        A[j, i] = 1
    return A


def normalize_digraph(A):
    Dl = A.sum(0); Dn = np.zeros_like(A)
    for i in range(A.shape[0]):
        if Dl[i] > 0:
            Dn[i, i] = Dl[i] ** -1
    return A @ Dn


def spatial_graph(inward_1based, V):
    inward = [(i - 1, j - 1) for i, j in inward_1based]
    outward = [(j, i) for i, j in inward]
    I = edge2mat([(i, i) for i in range(V)], V)
    return np.stack([I, normalize_digraph(edge2mat(inward, V)), normalize_digraph(edge2mat(outward, V))]).astype(np.float32)


# ----------------------------------------------------------------------------- CTR-GCN
def conv_init(c):
    if getattr(c, 'weight', None) is not None:
        nn.init.kaiming_normal_(c.weight, mode='fan_out')
    if getattr(c, 'bias', None) is not None:
        nn.init.constant_(c.bias, 0)


def bn_init(bn, s):
    nn.init.constant_(bn.weight, s); nn.init.constant_(bn.bias, 0)


class TemporalConv(nn.Module):
    def __init__(self, cin, cout, k, stride=1, dil=1):
        super().__init__()
        pad = (k + (k - 1) * (dil - 1) - 1) // 2
        self.conv = Conv2d(cin, cout, (k, 1), padding=(pad, 0), stride=(stride, 1), dilation=(dil, 1))
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x):
        return self.bn(self.conv(x))


class MSTCN(nn.Module):
    def __init__(self, cin, cout, k=5, stride=1, dilations=(1, 2)):
        super().__init__()
        nb = len(dilations) + 2; bc = cout // nb
        self.branches = nn.ModuleList([nn.Sequential(Conv2d(cin, bc, 1), nn.BatchNorm2d(bc), nn.ReLU(True),
                                                     TemporalConv(bc, bc, k, stride, d)) for d in dilations])
        self.branches.append(nn.Sequential(Conv2d(cin, bc, 1), nn.BatchNorm2d(bc), nn.ReLU(True),
                                           nn.MaxPool2d((3, 1), (stride, 1), (1, 0)), nn.BatchNorm2d(bc)))
        self.branches.append(nn.Sequential(Conv2d(cin, bc, 1, stride=(stride, 1)), nn.BatchNorm2d(bc)))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                conv_init(m)
            elif isinstance(m, nn.BatchNorm2d):
                bn_init(m, 1)

    def forward(self, x):
        return torch.cat([b(x) for b in self.branches], 1)


class CTRGC(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        rel, mid = (8, 16) if cin in (3, 9) else (cin // 8, cin)
        self.c1, self.c2 = Conv2d(cin, rel, 1), Conv2d(cin, rel, 1)
        self.c3, self.c4 = Conv2d(cin, cout, 1), Conv2d(rel, cout, 1)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                conv_init(m)

    def forward(self, x, A, alpha):
        x1, x2, x3 = self.c1(x).mean(-2), self.c2(x).mean(-2), self.c3(x)
        x1 = self.c4(torch.tanh(x1.unsqueeze(-1) - x2.unsqueeze(-2))) * alpha + A[None, None]
        return torch.einsum('ncuv,nctv->nctu', x1, x3)


class UnitGCN(nn.Module):
    def __init__(self, cin, cout, A, residual=True):
        super().__init__()
        self.convs = nn.ModuleList([CTRGC(cin, cout) for _ in range(A.shape[0])])
        self.PA = nn.Parameter(torch.from_numpy(A.copy()))
        self.alpha = nn.Parameter(torch.zeros(1))
        self.down = (nn.Sequential(Conv2d(cin, cout, 1), nn.BatchNorm2d(cout)) if cin != cout else nn.Identity()) \
            if residual else None
        self.bn = nn.BatchNorm2d(cout)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                conv_init(m)
            elif isinstance(m, nn.BatchNorm2d):
                bn_init(m, 1)
        bn_init(self.bn, 1e-6)

    def forward(self, x):
        y = sum(c(x, self.PA[i], self.alpha) for i, c in enumerate(self.convs))
        y = self.bn(y)
        if self.down is not None:
            y = y + self.down(x)
        return F.relu(y)


class TCNGCN(nn.Module):
    def __init__(self, cin, cout, A, stride=1, residual=True):
        super().__init__()
        self.gcn = UnitGCN(cin, cout, A)
        self.tcn = MSTCN(cout, cout, 5, stride, (1, 2))
        if not residual:
            self.res = None
        elif cin == cout and stride == 1:
            self.res = nn.Identity()
        else:
            self.res = TemporalConv(cin, cout, 1, stride)
            conv_init(self.res.conv); bn_init(self.res.bn, 1)

    def forward(self, x):
        y = self.tcn(self.gcn(x))
        return F.relu(y + (self.res(x) if self.res is not None else 0))


def _kaiming_chunks(w, chunks):
    """kaiming_normal(fan_out) as if each of `chunks` output groups were a separate conv (matches unfused init)."""
    fan_out = w.shape[0] // chunks * w[0, 0].numel()
    with torch.no_grad():
        w.normal_(0, math.sqrt(2.0 / fan_out))


class FusedUnitGCN(nn.Module):
    """Same function as UnitGCN (three CTR-GC subsets summed), computed with batched kernels."""
    def __init__(self, cin, cout, A, residual=True):
        super().__init__()
        S = A.shape[0]; self.S, self.cout = S, cout
        self.rel = 8 if cin in (3, 9) else cin // 8
        self.c12 = Conv2d(cin, 2 * S * self.rel, 1)
        self.c3 = Conv2d(cin, S * cout, 1)
        self.c4 = Conv2d(S * self.rel, S * cout, 1, groups=S)
        for c, k in ((self.c12, 2 * S), (self.c3, S), (self.c4, S)):
            _kaiming_chunks(c.weight, k); nn.init.zeros_(c.bias)
        self.PA = nn.Parameter(torch.from_numpy(A.copy()))
        self.alpha = nn.Parameter(torch.zeros(1))
        self.down = (nn.Sequential(Conv2d(cin, cout, 1), nn.BatchNorm2d(cout)) if cin != cout else nn.Identity()) \
            if residual else None
        if isinstance(self.down, nn.Sequential):
            conv_init(self.down[0]); bn_init(self.down[1], 1)
        self.bn = nn.BatchNorm2d(cout); bn_init(self.bn, 1e-6)

    def forward(self, x):
        N, C, T, V = x.shape; S, R, Co = self.S, self.rel, self.cout
        q = self.c12(x).mean(-2).view(N, 2, S, R, V)
        rel = torch.tanh(q[:, 0].unsqueeze(-1) - q[:, 1].unsqueeze(-2)).reshape(N, S * R, V, V)
        Ag = self.c4(rel).view(N, S, Co, V, V) * self.alpha + self.PA[None, :, None]      # N,S,Co,V(u),V(v)
        x3 = self.c3(x).view(N, S, Co, T, V)
        # y[n,c,t,u] = sum_s sum_v Ag[n,s,c,u,v] x3[n,s,c,t,v]
        y = torch.matmul(x3.permute(0, 2, 3, 1, 4).reshape(N, Co, T, S * V),
                         Ag.permute(0, 2, 1, 4, 3).reshape(N, Co, S * V, V))
        y = self.bn(y)
        if self.down is not None:
            y = y + self.down(x)
        return F.relu(y)


class FusedMSTCN(nn.Module):
    """Same function as MSTCN(k=5, dilations=(1,2)): the three ReLU branches share one 1x1 conv + BN."""
    def __init__(self, cin, cout, k=5, stride=1, dilations=(1, 2)):
        super().__init__()
        nb = len(dilations) + 2; bc = cout // nb; self.bc, self.nd = bc, len(dilations)
        self.pre = nn.Sequential(Conv2d(cin, (nb - 1) * bc, 1), nn.BatchNorm2d((nb - 1) * bc), nn.ReLU(True))
        self.tconv = nn.ModuleList([TemporalConv(bc, bc, k, stride, d) for d in dilations])
        pk = 3 if k > 1 else 1                     # k=1: no temporal mixing at all (spatial-only variant)
        self.pool = nn.Sequential(nn.MaxPool2d((pk, 1), (stride, 1), (pk // 2, 0)), nn.BatchNorm2d(bc))
        self.last = nn.Sequential(Conv2d(cin, bc, 1, stride=(stride, 1)), nn.BatchNorm2d(bc))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                conv_init(m)
            elif isinstance(m, nn.BatchNorm2d):
                bn_init(m, 1)
        _kaiming_chunks(self.pre[0].weight, nb - 1)

    def forward(self, x):
        h = self.pre(x).split(self.bc, 1)
        outs = [tc(h[i]) for i, tc in enumerate(self.tconv)] + [self.pool(h[self.nd]), self.last(x)]
        return torch.cat(outs, 1)


class FusedTCNGCN(TCNGCN):
    def __init__(self, cin, cout, A, stride=1, residual=True, tk=5):
        super().__init__(cin, cout, A, stride, residual)
        self.gcn = FusedUnitGCN(cin, cout, A)
        self.tcn = FusedMSTCN(cout, cout, tk, stride, (1, 2))


# ----------------------------------------------------------------------------- Koopman pooling
def frac_shift(z, tau):
    """z (B,T,d) -> z(t+tau) by linear interpolation (zeros past the end)."""
    T = z.shape[1]; i0 = int(math.floor(tau)); f = tau - i0
    a = torch.zeros_like(z)
    if i0 < T:
        a[:, :T - i0] = z[:, i0:]
    if f == 0:
        return a
    b = torch.zeros_like(z)
    if i0 + 1 < T:
        b[:, :T - i0 - 1] = z[:, i0 + 1:]
    return (1 - f) * a + f * b


_LAGMATS = {}


def lag_matrices(T, taus, device, dtype=torch.float32):
    """W (L,T): 1/n_tau on valid start indices;  Q (L,T,T): Q[k,s,t] = W[k,t] * S_k[t,s], where S_k linearly
    interpolates z(t+tau_k) = sum_s S_k[t,s] z_s.  Cached per (T, taus, device)."""
    key = (T, tuple(taus), str(device))
    if key not in _LAGMATS:
        L = len(taus); W = torch.zeros(L, T); Q = torch.zeros(L, T, T)
        for k, tau in enumerate(taus):
            n = max(int(math.floor(T - 1 - tau)) + 1, 0); i0 = int(math.floor(tau)); f = tau - i0
            if n:                                    # n_tau = 0 (lag longer than the clip): G = A = 0, K = 0
                W[k, :n] = 1.0 / n
            for t in range(n):
                Q[k, t + i0, t] += (1 - f) / n
                if f > 0:
                    Q[k, t + i0 + 1, t] += f / n
        _LAGMATS[key] = (W.to(device), Q.to(device))
    W, Q = _LAGMATS[key]
    return W.to(dtype), Q.to(dtype)


def koopman_operators(z, taus, lam=1.0, eps=1e-4):
    """z (B,T,d) (full-length, no padding) -> affine operators K (B,L,d,d+1) by trace-relative ridge regression.
    All lags at once:  G_k = sum_t W[k,t] psi_t psi_t^T,  A_k = sum_{s,t} Q[k,s,t] z_s psi_t^T,
    K_k = A_k (G_k + lam_k I)^{-1},  lam_k = lam * tr(G_k)/(d+1) + eps."""
    B, T, d = z.shape
    W, Q = lag_matrices(T, taus, z.device, z.dtype)
    psi = torch.cat([z, torch.ones_like(z[..., :1])], -1)                  # B,T,d+1
    G = (W @ (psi.unsqueeze(-1) * psi.unsqueeze(-2)).view(B, T, -1)).view(B, -1, d + 1, d + 1)   # B,L,d+1,d+1
    A = z.transpose(1, 2).unsqueeze(1) @ (Q.unsqueeze(0) @ psi.unsqueeze(1))                       # B,L,d,d+1
    reg = lam * torch.diagonal(G, dim1=-2, dim2=-1).sum(-1) / (d + 1) + eps
    I = torch.eye(d + 1, device=z.device, dtype=z.dtype)
    K = torch.linalg.solve(G + reg[..., None, None] * I, A.transpose(-1, -2)).transpose(-1, -2)
    return K


def koopman_operators_loop(z, taus, lam=1.0, eps=1e-4):
    """reference implementation (one lag at a time), used in tests."""
    B, T, d = z.shape
    psi = torch.cat([z, torch.ones_like(z[..., :1])], -1)
    I = torch.eye(d + 1, device=z.device, dtype=z.dtype)
    Ks = []
    for tau in taus:
        n = max(int(math.floor(T - 1 - tau)) + 1, 0)
        p, zn = psi[:, :n], frac_shift(z, tau)[:, :n]
        G = p.transpose(1, 2) @ p / max(n, 1)
        A = zn.transpose(1, 2) @ p / max(n, 1)
        reg = lam * torch.diagonal(G, dim1=1, dim2=2).sum(-1) / (d + 1) + eps
        Ks.append(torch.linalg.solve(G + reg[:, None, None] * I, A.transpose(1, 2)).transpose(1, 2))
    return torch.stack(Ks, 1)


def semigroup_loss(K, s):
    """relative violation of K_{2tau} = K_tau o K_tau (affine composition)."""
    if K.shape[1] <= s:
        return K.new_zeros(())
    d = K.shape[2]
    M1, b1, M2, b2 = K[:, :-s, :, :d], K[:, :-s, :, d:], K[:, s:, :, :d], K[:, s:, :, d:]
    err = ((M2 - M1 @ M1) ** 2).sum((-1, -2)) + ((b2 - (M1 @ b1 + b1)) ** 2).sum((-1, -2))
    nrm = (M2 ** 2).sum((-1, -2)) + (b2 ** 2).sum((-1, -2)) + 1e-3
    return (err / nrm).mean()


class KoopmanPool(nn.Module):
    """Multi-head (part-aware) lag-pyramid Koopman pooling on one feature map.

    x (NM, C, T, V) -> part pooling (NM, T, P*C) -> H latent heads of size d (LayerNorm per head)
    -> affine operators on lags tau_k = 2^{k/s} * stride  (in input frames; stage-local lags tau_k^loc = 2^{k/s})
    -> shared lag-axis conv (width 3) -> max over lags (tempo-shift invariant) -> (NM, q)
    """
    def __init__(self, C, parts, heads=4, d=16, n_lags=6, per_oct=2, lam=1.0, q=256, agg='max', grouped=True,
                 sg_detach=True):
        super().__init__()
        self.parts, self.H, self.d, self.lam, self.s, self.agg = parts, heads, d, lam, per_oct, agg
        self.sg_detach = sg_detach
        self.taus = [2 ** (k / per_oct) for k in range(n_lags)]
        Cin = C * (len(parts) if parts else 1)
        self.proj = nn.Linear(Cin, heads * d)
        self.ln = nn.LayerNorm(d)
        D = heads * d * (d + 1)
        g = heads if grouped else 1               # per-head first lag-axis layer keeps the head light
        self.phi = nn.Sequential(nn.Conv1d(D, q, 3, padding=1, groups=g), nn.GELU(), nn.Conv1d(q, q, 3, padding=1))
        self.outdim = q
        self.temp = nn.Parameter(torch.tensor(1.0)) if agg == 'lse' else None

    def latent(self, x):
        if self.parts:
            h = torch.cat([x[..., p].mean(-1) for p in self.parts], 1)        # NM, P*C, T
        else:
            h = x.mean(-1)
        h = h.transpose(1, 2)                                                 # NM,T,Cin
        B, T, _ = h.shape
        z = self.ln(self.proj(h).view(B, T, self.H, self.d))                  # NM,T,H,d
        return z.permute(0, 2, 1, 3).reshape(B * self.H, T, self.d)

    def forward(self, x):
        B = x.shape[0]
        with torch.autocast(x.device.type, enabled=False):
            z = self.latent(x.float())
            T = z.shape[1]
            taus = [t for t in self.taus if T - 1 - t >= 2]                   # >= 3 pairs per lag
            K = koopman_operators(z, taus, self.lam)                          # BH,L,d,d+1
            if self.training and self.sg_detach:
                # semigroup prior shapes the observables (projection) only, not the encoder features
                self._K = koopman_operators(self.latent(x.detach().float()), taus, self.lam)
            else:
                self._K = K
            L = K.shape[1]
            e = K.view(B, self.H, L, -1).permute(0, 1, 3, 2).reshape(B, -1, L)    # B, H*d*(d+1), L
            g = self.phi(e)                                                   # B,q,L
            if self.agg == 'max':
                r = g.max(-1).values
            elif self.agg == 'lse':
                t = self.temp.abs() + 0.05
                r = t * torch.logsumexp(g / t, -1) - t * math.log(L)
            else:
                r = g.mean(-1)
        return r

    def sg_loss(self):
        return semigroup_loss(self._K, self.s)


class SeqPool(nn.Module):
    """Order-aware baseline aggregators on the same input as KoopmanPool (part-pooled frame embeddings of one stage),
    parameter-matched to it and fused in the same way (concatenation with GAP).
    kind='tf' : linear projection -> learned positional embeddings -> 1-layer transformer encoder (4 heads,
                feed-forward 2*dm) -> mean over frames -> linear to q   (the transformer aggregator of the Kinect study)
    kind='tpp': linear projection + GELU -> temporal pyramid pooling (means over 1, 2 and 4 equal segments) -> linear to q
    """
    def __init__(self, C, parts, kind='tf', dm=168, dp=160, q=256, max_t=64):
        super().__init__()
        self.parts, self.kind = parts, kind
        Cin = C * (len(parts) if parts else 1)
        if kind == 'tf':
            self.proj = nn.Linear(Cin, dm)
            self.pe = nn.Parameter(torch.zeros(1, max_t, dm)); nn.init.trunc_normal_(self.pe, std=0.02)
            self.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(dm, 4, 2 * dm, 0.1, batch_first=True), 1)
            self.out = nn.Linear(dm, q)
        else:
            self.proj = nn.Sequential(nn.Linear(Cin, dp), nn.GELU())
            self.levels = (1, 2, 4)
            self.out = nn.Linear(dp * sum(self.levels), q)
        self.outdim = q

    def forward(self, x):
        if self.parts:
            h = torch.cat([x[..., p].mean(-1) for p in self.parts], 1)        # NM, P*C, T
        else:
            h = x.mean(-1)
        h = h.transpose(1, 2)                                                 # NM, T, Cin
        T = h.shape[1]
        if self.kind == 'tf':
            u = self.tf(self.proj(h) + self.pe[:, :T])
            return self.out(u.mean(1))
        u = self.proj(h)
        segs = []
        for n in self.levels:
            b = [round(i * T / n) for i in range(n + 1)]
            segs += [u[:, b[i]:max(b[i + 1], b[i] + 1)].mean(1) for i in range(n)]
        return self.out(torch.cat(segs, 1))


class CTRGCN(nn.Module):
    def __init__(self, num_class=60, num_point=25, num_person=2, in_channels=3, A=None, parts=None, head='gap',
                 head_kw=None, drop=0.0, fused=True, tk=5):
        super().__init__()
        self.data_bn = nn.BatchNorm1d(num_person * in_channels * num_point)
        bc = 64
        cfg = [(in_channels, bc, 1, False), (bc, bc, 1, True), (bc, bc, 1, True), (bc, bc, 1, True),
               (bc, 2 * bc, 2, True), (2 * bc, 2 * bc, 1, True), (2 * bc, 2 * bc, 1, True),
               (2 * bc, 4 * bc, 2, True), (4 * bc, 4 * bc, 1, True), (4 * bc, 4 * bc, 1, True)]
        assert fused or tk == 5
        self.layers = nn.ModuleList([FusedTCNGCN(a, b, A, s, r, tk) if fused else TCNGCN(a, b, A, s, r) for a, b, s, r in cfg])
        self.head, self.M = head, num_person
        hk = dict(head_kw or {})
        self.stages = hk.pop('stages', [9])        # layer indices whose outputs feed Koopman pooling
        self.sg_w = hk.pop('sg', 0.0)
        self.fuse = hk.pop('fuse', 'cat')          # 'cat': fc([gap; r]) ; 'res': fc(gap) + fc_k(drop(r)), fc_k zero-init
        kdrop = hk.pop('kdrop', 0.0)
        dim = 4 * bc
        if head in ('lkp', 'mkp'):
            if head == 'lkp':
                hk = dict(dict(heads=1, d=16, q=128, n_lags=6), **hk); parts_ = parts
            else:
                parts_ = parts
            chans = {i: cfg[i][1] for i in range(10)}
            self.kp = nn.ModuleList([KoopmanPool(chans[i], parts_, **hk) for i in self.stages])
            kdim = sum(k.outdim for k in self.kp)
            if self.fuse == 'res':
                self.kdrop = nn.Dropout(kdrop)
                self.fc_k = nn.Linear(kdim, num_class); nn.init.zeros_(self.fc_k.weight); nn.init.zeros_(self.fc_k.bias)
            else:
                dim += kdim
        if head in ('tf', 'tpp'):   # order-aware baseline aggregators, parameter-matched to LKP, concatenated with GAP
            chans = {i: cfg[i][1] for i in range(10)}
            self.kp = nn.ModuleList([SeqPool(chans[i], parts, kind=head, **hk) for i in self.stages])
            dim += sum(k.outdim for k in self.kp)
        if head == 'gapmlp':      # parameter-matched control for LKP: GAP -> 2-layer MLP, concatenated with GAP
            hid = hk.get('hid', 960)
            self.mlp = nn.Sequential(nn.Linear(dim, hid), nn.GELU(), nn.Linear(hid, dim)); dim *= 2
        self.drop = nn.Dropout(drop) if drop else nn.Identity()
        self.fc = nn.Linear(dim, num_class)
        nn.init.normal_(self.fc.weight, 0, math.sqrt(2. / num_class))
        bn_init(self.data_bn, 1)

    def backbone(self, x):
        N, C, T, V, M = x.shape
        x = x.permute(0, 4, 3, 1, 2).reshape(N, M * V * C, T)
        x = self.data_bn(x).view(N, M, V, C, T).permute(0, 1, 3, 4, 2).reshape(N * M, C, T, V)
        feats = []
        for i, l in enumerate(self.layers):
            x = l(x)
            if self.head in ('lkp', 'mkp', 'tf', 'tpp') and i in self.stages:
                feats.append(x)
        return x, feats

    def forward(self, x):
        N, M = x.shape[0], x.shape[-1]
        x, feats = self.backbone(x)
        f = x.view(N, M, x.shape[1], -1).mean(3).mean(1)
        if self.head == 'gapmlp':
            return self.fc(self.drop(torch.cat([f, self.mlp(f)], 1)))
        if self.head != 'gap':
            rs = [kp(fx).view(N, M, -1).mean(1) for kp, fx in zip(self.kp, feats)]
            if self.fuse == 'res':
                return self.fc(self.drop(f)) + self.fc_k(self.kdrop(torch.cat(rs, 1)))
            f = torch.cat([f] + rs, 1)
        return self.fc(self.drop(f))

    def aux_loss(self):
        if self.head not in ('lkp', 'mkp') or not self.sg_w:
            return None
        return self.sg_w * sum(k.sg_loss() for k in self.kp) / len(self.kp)
