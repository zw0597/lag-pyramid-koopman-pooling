"""
核心模块：
  1) 骨架规范化与 DJMM（Dense Joint Motion Matrix，紧凑型关节运动信息矩阵）构建
  2) 符合人体生理结构的“可信”样本增广（骨长/身高、速度、朝向）
  3) 插值拟合式时间尺度归一化
  4) GMS 层（Global Multi-Scale：GAP + GMP + SPP 并联）与 GMS-Net
  5) 对比模型：LSTM、ST-GCN（轻量版）、定长 CNN
  6) 统一的训练/推理接口
"""
import math, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------------
# 1. 骨架拓扑工具
# ----------------------------------------------------------------------------

def build_tree(body):
    """由骨骼列表得到 parent 数组与以髋心为根的 DFS 关节顺序（部位链序）。"""
    J, root = body['n_joints'], body['hip']
    adj = {j: [] for j in range(J)}
    for a, b in body['bones']:
        adj[int(a)].append(int(b)); adj[int(b)].append(int(a))
    parent = -np.ones(J, dtype=int)
    order, stack, seen = [], [root], {root}
    while stack:
        u = stack.pop()
        order.append(u)
        # 子结点数少的（躯干/头部）后入栈 -> 先访问肢体链之外的躯干
        ch = [v for v in adj[u] if v not in seen]
        for v in ch:
            parent[v] = u; seen.add(v)
        ch = sorted(ch, key=lambda v: -len(adj[v]))
        stack.extend(ch)
    return parent, np.array(order)


def limb_parts(body, parent, order):
    """把关节划分为 躯干/头(0)、上肢(1)、下肢(2)，用于左右对称的肢段比例扰动。"""
    J = body['n_joints']
    children = {j: [k for k in range(J) if parent[k] == j] for j in range(J)}
    def subtree(r):
        out, st = [], [r]
        while st:
            u = st.pop(); out.append(u); st.extend(children[u])
        return out
    part = np.zeros(J, dtype=int)
    for h in (body['lhip'], body['rhip']):
        part[subtree(h)] = 2
    for j in range(J):
        if j != body['hip'] and len(children[j]) >= 2 and part[j] == 0:   # 肩中心
            for c in children[j]:
                if len(subtree(c)) >= 3:
                    part[subtree(c)] = 1
    return part


def normalize_skeleton(seq, body):
    """平移到首帧髋心、绕竖直轴旋转使首帧髋线平行于 x 轴、按躯干长度做尺度归一。"""
    seq = seq.astype(np.float32).copy()
    hip, lh, rh = body['hip'], body['lhip'], body['rhip']
    seq = seq - seq[0:1, hip:hip + 1, :]
    v = seq[0, rh] - seq[0, lh]
    ang = math.atan2(v[2], v[0])
    c, s = math.cos(ang), math.sin(ang)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)
    seq = seq @ R.T
    # 尺度：各帧髋心到最远上身关节距离的中位数
    d = np.linalg.norm(seq - seq[:, hip:hip + 1], axis=-1).max(1)
    scale = np.median(d) + 1e-6
    return seq / scale

# ----------------------------------------------------------------------------
# 2. 时间尺度归一化（插值拟合 + 等间隔抛弃）
# ----------------------------------------------------------------------------

def resample(seq, L, mode='linear'):
    """把 T 帧序列归一化为 L 帧。linear/cubic：在分数帧位置插值拟合；nearest：直接隔帧抛弃/复制。"""
    T = len(seq)
    if T == L:
        return seq.copy()
    pos = np.linspace(0, T - 1, L)
    if mode == 'nearest' or T < 2:
        return seq[np.clip(np.round(pos).astype(int), 0, T - 1)].copy()
    if mode == 'cubic' and T >= 4:
        from scipy.interpolate import CubicSpline
        cs = CubicSpline(np.arange(T), seq.reshape(T, -1), axis=0)
        return cs(pos).reshape((L,) + seq.shape[1:]).astype(np.float32)
    i0 = np.floor(pos).astype(int); i1 = np.minimum(i0 + 1, T - 1)
    w = (pos - i0)[:, None, None].astype(np.float32)
    return (1 - w) * seq[i0] + w * seq[i1]

# ----------------------------------------------------------------------------
# 3. “可信”样本增广
# ----------------------------------------------------------------------------

def augment(seq, body, parent, order, cfg, rng):
    """seq: 规范化后的 (T,J,3)。cfg 中的开关：height / speed / rotate / jitter。"""
    out = seq
    if cfg.get('height', False):
        # 身高（全局骨长）缩放 + 左右对称的肢段比例微调，沿运动链重建关节位置
        s_glob = rng.uniform(0.85, 1.15)
        J = out.shape[1]
        part = limb_parts(body, parent, order)        # 0 躯干/头, 1 上肢, 2 下肢（左右共享）
        f = {0: rng.uniform(0.95, 1.05), 1: rng.uniform(0.92, 1.08), 2: rng.uniform(0.92, 1.08)}
        seg_scale = np.array([s_glob * f[part[j]] for j in range(J)], dtype=np.float32)
        root = body['hip']
        new = np.zeros_like(out)
        new[:, root] = out[:, root] * s_glob          # 根轨迹随身高等比例变化（步幅）
        for j in order[1:]:
            p = parent[j]
            new[:, j] = new[:, p] + (out[:, j] - out[:, p]) * seg_scale[j]
        out = new
    if cfg.get('rotate', False):
        a = math.radians(rng.uniform(-30, 30))
        c, s = math.cos(a), math.sin(a)
        R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)
        out = out @ R.T
    if cfg.get('speed', False):
        # 非匀速时间扭曲：把序列分为 3 段，各段执行速度在 [0.7, 1.4] 内独立变化，
        # 再以插值拟合在新的时间轴上取样（总体时长亦随机缩放 0.75~1.33 倍）
        T = len(out)
        w = rng.uniform(0.7, 1.4, 3)
        knots_in = np.linspace(0, T - 1, 4)
        dur = (np.diff(knots_in) / w)
        knots_out = np.concatenate([[0], np.cumsum(dur)])
        L = max(4, int(round(T * rng.uniform(0.75, 1.33))))
        grid = np.linspace(0, knots_out[-1], L)
        pos = np.interp(grid, knots_out, knots_in)
        i0 = np.floor(pos).astype(int); i1 = np.minimum(i0 + 1, T - 1)
        a = (pos - i0)[:, None, None].astype(np.float32)
        out = (1 - a) * out[i0] + a * out[i1]
    if cfg.get('jitter', False):
        out = out + rng.normal(0, 0.005, out.shape).astype(np.float32)
    return out

# ----------------------------------------------------------------------------
# 4. DJMM 特征
# ----------------------------------------------------------------------------
FEAT_GROUPS = {          # 通道组：名称 -> 通道数
    'pos': 3,            # 相对髋心的姿态坐标（静态构型）
    'cum': 6,            # 相对首帧的累计位移，正/负方向分离存储
    'vel': 3,            # 瞬时速度（瞬时运动量）
    'acc': 3,            # 加速度
    'dir': 4,            # 瞬时运动方向（单位向量）+ 速率
}


def smooth(seq, k=3):
    if len(seq) < k:
        return seq
    pad = np.concatenate([seq[:1].repeat(k // 2, 0), seq, seq[-1:].repeat(k // 2, 0)], 0)
    ker = np.ones(k, dtype=np.float32) / k
    return np.apply_along_axis(lambda m: np.convolve(m, ker, mode='valid'), 0, pad).astype(np.float32)


def djmm(seq, body, order, groups=('pos', 'cum', 'vel', 'acc', 'dir')):
    """输入规范化骨架 (T,J,3) -> DJMM 张量 (C,T,J)，关节按部位链序排列。"""
    seq = seq[:, order]
    hip = int(np.where(order == body['hip'])[0][0])
    sm = smooth(seq, 3)
    feats = []
    if 'pos' in groups:
        feats.append(seq - seq[:, hip:hip + 1])
    if 'cum' in groups:
        d = seq - seq[0:1]
        feats.append(np.maximum(d, 0)); feats.append(np.maximum(-d, 0))
    v = np.diff(sm, axis=0, prepend=sm[:1])
    if 'vel' in groups:
        feats.append(v * 10)
    if 'acc' in groups:
        a = np.diff(v, axis=0, prepend=v[:1])
        feats.append(a * 30)
    if 'dir' in groups:
        sp = np.linalg.norm(v, axis=-1, keepdims=True)
        feats.append(v / (sp + 1e-3)); feats.append(sp * 10)
    M = np.concatenate(feats, -1)                      # T x J x C
    return np.ascontiguousarray(M.transpose(2, 0, 1)).astype(np.float32)


def coords_tensor(seq, order):
    """对比用：仅规范化坐标 (3,T,J)。"""
    return np.ascontiguousarray(seq[:, order].transpose(2, 0, 1)).astype(np.float32)

# ----------------------------------------------------------------------------
# 5. 网络
# ----------------------------------------------------------------------------

class GMS(nn.Module):
    """Global Multi-Scale 层：GAP ∥ GMP ∥ SPP(2x2,4x4)，任意 (T,J) 输入 -> 定长向量。"""
    def __init__(self, cin, spp_ch=64, levels=(2, 4), use=('gap', 'gmp', 'spp'), J=None, jt_ch=32, jt_levels=(1, 2, 4)):
        super().__init__()
        self.use, self.levels, self.jt_levels = use, levels, jt_levels
        self.reduce = nn.Sequential(nn.Conv2d(cin, spp_ch, 1), nn.BatchNorm2d(spp_ch), nn.ReLU(True)) \
            if 'spp' in use else None
        # 关节保持的时间金字塔池化（JTPP）：只沿时间维分箱，关节维完整保留
        self.reduce_jt = nn.Sequential(nn.Conv2d(cin, jt_ch, 1), nn.BatchNorm2d(jt_ch), nn.ReLU(True)) \
            if 'jtpp' in use else None
        self.out_dim = (cin if 'gap' in use else 0) + (cin if 'gmp' in use else 0) + \
            (spp_ch * sum(l * l for l in levels) if 'spp' in use else 0) + \
            (jt_ch * J * sum(jt_levels) if 'jtpp' in use else 0)

    def forward(self, x):
        o = []
        if 'gap' in self.use:
            o.append(x.mean((2, 3)))
        if 'gmp' in self.use:
            o.append(x.amax((2, 3)))
        if 'spp' in self.use:
            r = self.reduce(x)
            if r.shape[2] < max(self.levels):          # 极短输入：先沿时间轴补齐到最大分箱数
                r = F.interpolate(r, size=(max(self.levels), r.shape[3]), mode='nearest')
            for l in self.levels:
                o.append(F.adaptive_max_pool2d(r, (l, l)).flatten(1))
        if 'jtpp' in self.use:
            r = self.reduce_jt(x)
            if r.shape[2] < max(self.jt_levels):
                r = F.interpolate(r, size=(max(self.jt_levels), r.shape[3]), mode='nearest')
            for l in self.jt_levels:
                o.append(F.adaptive_max_pool2d(r, (l, r.shape[3])).flatten(1))
        return torch.cat(o, 1)


def conv_bn(cin, cout, k=(3, 3)):
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=(k[0] // 2, k[1] // 2), bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(True))


class GMSNet(nn.Module):
    """以 DJMM 为输入的多尺度卷积网络。head ∈ {gms, gap, gmp, spp, flatten}。"""
    def __init__(self, cin, ncls, J, head='gms', fixed_T=32, width=64, drop=0.5):
        super().__init__()
        w = width
        self.body = nn.Sequential(
            conv_bn(cin, w), conv_bn(w, w), nn.MaxPool2d((2, 1)),
            conv_bn(w, 2 * w), conv_bn(2 * w, 2 * w), nn.MaxPool2d((2, 1)),
            conv_bn(2 * w, 4 * w))
        self.head_type = head
        if head == 'flatten':
            self.pool = None; dim = 4 * w * (fixed_T // 4) * J
        else:
            use = {'gms': ('gap', 'gmp', 'spp'), 'gap': ('gap',), 'gmp': ('gmp',),
                   'spp': ('spp',), 'gmsj': ('gap', 'gmp', 'spp', 'jtpp'), 'jtpp': ('jtpp',)}[head]
            levels = (1, 2, 4) if head == 'spp' else (2, 4)
            self.pool = GMS(4 * w, levels=levels, use=use, J=J); dim = self.pool.out_dim
        self.fc = nn.Sequential(nn.Dropout(drop), nn.Linear(dim, 256), nn.ReLU(True),
                                nn.Dropout(drop), nn.Linear(256, ncls))

    def forward(self, x):
        h = self.body(x)
        h = h.flatten(1) if self.pool is None else self.pool(h)
        return self.fc(h)


class LSTMNet(nn.Module):
    def __init__(self, cin, ncls, J, hid=128):
        super().__init__()
        self.lstm = nn.LSTM(cin * J, hid, 2, batch_first=True, dropout=0.3)
        self.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(hid, ncls))

    def forward(self, x):                        # x: B,C,T,J
        B, C, T, J = x.shape
        h, _ = self.lstm(x.permute(0, 2, 1, 3).reshape(B, T, C * J))
        return self.fc(h.mean(1))


class STGCNLite(nn.Module):
    """3 个时空图卷积块（空间：归一化邻接；时间：9x1 卷积），全局平均池化分类。"""
    def __init__(self, cin, ncls, A, chs=(64, 64, 128)):
        super().__init__()
        self.register_buffer('A', A)
        self.bn0 = nn.BatchNorm1d(cin * A.shape[0])
        layers, c = [], cin
        for co in chs:
            layers.append(nn.ModuleDict(dict(
                g=nn.Conv2d(c, co, 1), t=nn.Sequential(nn.BatchNorm2d(co), nn.ReLU(True),
                                                       nn.Conv2d(co, co, (9, 1), padding=(4, 0)),
                                                       nn.BatchNorm2d(co)),
                res=nn.Conv2d(c, co, 1) if c != co else nn.Identity())))
            c = co
        self.layers = nn.ModuleList(layers)
        self.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(c, ncls))

    def forward(self, x):                        # B,C,T,J
        B, C, T, J = x.shape
        x = self.bn0(x.permute(0, 1, 3, 2).reshape(B, C * J, T)).reshape(B, C, J, T).permute(0, 1, 3, 2)
        for L in self.layers:
            h = torch.einsum('bctj,jk->bctk', L['g'](x), self.A)
            x = F.relu(L['t'](h) + L['res'](x))
        return self.fc(x.mean((2, 3)))


def norm_adj(body, order):
    J = body['n_joints']
    inv = np.empty(J, dtype=int); inv[order] = np.arange(J)
    A = np.eye(J, dtype=np.float32)
    for a, b in body['bones']:
        A[inv[a], inv[b]] = A[inv[b], inv[a]] = 1
    d = A.sum(1)
    return torch.tensor(A / np.sqrt(np.outer(d, d)), dtype=torch.float32)

# ----------------------------------------------------------------------------
# 6. 训练 / 推理
# ----------------------------------------------------------------------------

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


class Pipeline:
    """封装：规范化 -> (增广) -> 尺度归一 -> 特征 -> 网络。"""
    def __init__(self, body, rep='djmm', groups=('pos', 'cum', 'vel', 'acc', 'dir'),
                 model='gms', aug=None, scales=(24, 32, 48, 64), fixed_T=32,
                 epochs=80, lr=1e-3, bs=32, seed=0, interp='linear', scr=0.0):
        self.body, self.rep, self.groups, self.model_type = body, rep, groups, model
        self.aug = aug or {}
        self.scales, self.fixed_T, self.epochs, self.lr, self.bs, self.seed = scales, fixed_T, epochs, lr, bs, seed
        self.interp = interp
        self.scr = scr          # 尺度一致性正则权重（0 表示不使用）
        self.parent, self.order = build_tree(body)
        self.cin = sum(FEAT_GROUPS[g] for g in groups) if rep == 'djmm' else 3
        self.J = body['n_joints']
        self.variable = model in ('gms', 'gap', 'gmp', 'spp', 'lstm', 'stgcn', 'gmsj', 'jtpp')

    def feat(self, seq):
        return djmm(seq, self.body, self.order, self.groups) if self.rep == 'djmm' else coords_tensor(seq, self.order)

    def build(self, ncls):
        if self.model_type in ('gms', 'gap', 'gmp', 'spp', 'flatten', 'gmsj', 'jtpp'):
            return GMSNet(self.cin, ncls, self.J, head=self.model_type, fixed_T=self.fixed_T)
        if self.model_type == 'lstm':
            return LSTMNet(self.cin, ncls, self.J)
        if self.model_type == 'stgcn':
            return STGCNLite(self.cin, ncls, norm_adj(self.body, self.order))
        raise ValueError(self.model_type)

    def fit(self, seqs, y, ncls, verbose=False):
        set_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.ncls = ncls
        base = [normalize_skeleton(s, self.body) for s in seqs]
        # 特征标准化统计量（训练集）
        F0 = np.concatenate([self.feat(resample(b, 32)).reshape(self.cin, -1) for b in base], 1)
        self.mu = F0.mean(1)[:, None, None].astype(np.float32)
        self.sd = (F0.std(1)[:, None, None] + 1e-4).astype(np.float32)
        self.net = self.build(ncls)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=5e-4)
        steps = self.epochs * math.ceil(len(base) / self.bs)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, self.lr, total_steps=steps, pct_start=0.15)
        y = np.asarray(y)
        for ep in range(self.epochs):
            self.net.train()
            perm = rng.permutation(len(base)); tot = 0
            for i in range(0, len(base), self.bs):
                idx = perm[i:i + self.bs]
                L = int(rng.choice(self.scales)) if self.variable else self.fixed_T
                xb, xb2 = [], []
                use_scr = self.scr > 0 and self.variable
                if use_scr:
                    L2 = int(rng.choice([l for l in self.scales if l != L]))
                for k in idx:
                    s = augment(base[k], self.body, self.parent, self.order, self.aug, rng) if self.aug else base[k]
                    xb.append((self.feat(resample(s, L, self.interp)) - self.mu) / self.sd)
                    if use_scr:
                        xb2.append((self.feat(resample(s, L2, self.interp)) - self.mu) / self.sd)
                xb = torch.from_numpy(np.stack(xb)); yb = torch.from_numpy(y[idx]).long()
                if use_scr:
                    # 尺度一致性正则：同一样本两种时长的预测分布以 JS 散度约束一致
                    l1, l2 = self.net(xb), self.net(torch.from_numpy(np.stack(xb2)))
                    p1, p2 = F.log_softmax(l1, 1), F.log_softmax(l2, 1)
                    m = (0.5 * (p1.exp() + p2.exp())).clamp_min(1e-8).log()
                    js = 0.5 * (F.kl_div(m, p1, log_target=True, reduction='batchmean') +
                                F.kl_div(m, p2, log_target=True, reduction='batchmean'))
                    loss = 0.5 * (F.cross_entropy(l1, yb, label_smoothing=0.1) +
                                  F.cross_entropy(l2, yb, label_smoothing=0.1)) + self.scr * js
                else:
                    loss = F.cross_entropy(self.net(xb), yb, label_smoothing=0.1)
                opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tot += loss.item() * len(idx)
            if verbose and (ep % 20 == 0 or ep == self.epochs - 1):
                print(f'  ep {ep} loss {tot / len(base):.3f}')
        self.net.eval()
        return self

    @torch.no_grad()
    def predict_proba(self, seqs, length=None, normalized=False, min_T=8):
        """length=None：可变尺度模型直接按原始帧长推理；定长模型重采样到 fixed_T。"""
        self.net.eval(); out = []
        for s in seqs:
            b = s if normalized else normalize_skeleton(s, self.body)
            if not self.variable:
                L = self.fixed_T
            else:
                L = length if length is not None else max(len(b), min_T)
            x = (self.feat(resample(b, L, self.interp)) - self.mu) / self.sd
            out.append(F.softmax(self.net(torch.from_numpy(x)[None]), 1)[0].numpy())
        return np.stack(out)

    @torch.no_grad()
    def predict_proba_tta(self, seqs, rots=(-15, 0, 15), lengths='scales'):
        """可信增广测试时集成：在若干朝向（绕竖直轴）与若干时长上推理，概率取平均。"""
        self.net.eval(); out = []
        for s in seqs:
            b0 = normalize_skeleton(s, self.body)
            Ls = ([None] + list(self.scales)) if (self.variable and lengths == 'scales') else [None]
            ps = []
            for r in rots:
                a = math.radians(r); c, si = math.cos(a), math.sin(a)
                R = np.array([[c, 0, si], [0, 1, 0], [-si, 0, c]], dtype=np.float32)
                b = b0 @ R.T
                for L in Ls:
                    ps.append(self.predict_proba([b], length=L, normalized=True)[0])
            out.append(np.mean(ps, 0))
        return np.stack(out)

    def n_params(self):
        return sum(p.numel() for p in self.net.parameters())
