"""NTU RGB+D 60/120 (PYSKL 3D annotations) -> normalized, cached arrays + CTR-GCN style sampling.

prepare(name): PreNormalize3D (PYSKL): center on spine-middle of first frame, rotate spine -> z, shoulders -> x.
Cached as one float16 memmap (sum_T, 2, 25, 3) + index table, so DataLoader workers share memory.
"""
import os, pickle, math, numpy as np, torch
from torch.utils.data import Dataset

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'ntu')
# 1-based (child, parent) pairs, CTR-GCN convention (21 = spine shoulder is the bone root)
NTU_PAIRS = ((1, 2), (2, 21), (3, 21), (4, 3), (5, 21), (6, 5), (7, 6), (8, 7), (9, 21), (10, 9), (11, 10),
             (12, 11), (13, 1), (14, 13), (15, 14), (16, 15), (17, 1), (18, 17), (19, 18), (20, 19), (22, 23),
             (21, 21), (23, 8), (24, 25), (25, 12))
INWARD = [(1, 2), (2, 21), (3, 21), (4, 3), (5, 21), (6, 5), (7, 6), (8, 7), (9, 21), (10, 9), (11, 10), (12, 11),
          (13, 1), (14, 13), (15, 14), (16, 15), (17, 1), (18, 17), (19, 18), (20, 19), (22, 23), (23, 8),
          (24, 25), (25, 12)]
# body parts (0-based): torso+head, left arm, right arm, left leg, right leg
PARTS = [[0, 1, 2, 3, 20], [4, 5, 6, 7, 21, 22], [8, 9, 10, 11, 23, 24], [12, 13, 14, 15], [16, 17, 18, 19]]


def _rot(a, b):
    """rotation matrix taking unit vector a onto b"""
    a = a / (np.linalg.norm(a) + 1e-8); b = b / (np.linalg.norm(b) + 1e-8)
    v = np.cross(a, b); c = float(np.dot(a, b)); s = np.linalg.norm(v)
    if s < 1e-8:
        return np.eye(3) if c > 0 else -np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / s ** 2)


def prenorm(kp):
    """kp (M,T,V,3) float -> normalized float32 (2,T,V,3), PYSKL PreNormalize3D(zaxis=[0,1], xaxis=[8,4])."""
    kp = kp.astype(np.float32)
    M, T, V, _ = kp.shape
    # drop frames where all persons are zero
    valid = np.abs(kp).sum((0, 2, 3)) > 0
    kp = kp[:, valid] if valid.any() else kp
    T = kp.shape[1]
    nz = np.abs(kp).sum((2, 3), keepdims=True) > 0           # M,T,1,1 person present
    c = kp[0, 0, 1].copy()
    kp = (kp - c) * nz
    R1 = _rot(kp[0, 0, 1] - kp[0, 0, 0], np.array([0., 0., 1.]))
    kp = kp @ R1.T.astype(np.float32)
    R2 = _rot(kp[0, 0, 8] - kp[0, 0, 4], np.array([1., 0., 0.]))
    kp = (kp @ R2.T.astype(np.float32)) * nz
    out = np.zeros((2, T, V, 3), np.float32); out[:min(M, 2)] = kp[:2]
    return out


def prepare(name='ntu60'):
    base = os.path.join(ROOT, name)
    if os.path.exists(base + '_idx.npz'):
        return
    d = pickle.load(open(os.path.join(ROOT, f'{name}_3danno.pkl'), 'rb'))
    ann = d['annotations']
    lens, labels, names, chunks = [], [], [], []
    for a in ann:
        x = prenorm(a['keypoint'])
        chunks.append(x.transpose(1, 0, 2, 3).astype(np.float16))   # T,2,V,3
        lens.append(x.shape[1]); labels.append(a['label']); names.append(a['frame_dir'])
    off = np.concatenate([[0], np.cumsum(lens)])
    mm = np.lib.format.open_memmap(base + '_kp.npy', 'w+', np.float16, (int(off[-1]), 2, 25, 3))
    for i, ch in enumerate(chunks):
        mm[off[i]:off[i + 1]] = ch
    mm.flush()
    pos = {n: i for i, n in enumerate(names)}
    splits = {k: np.array([pos[n] for n in v if n in pos]) for k, v in d["split"].items() if all(n in pos for n in v)}
    np.savez(base + '_idx.npz', off=off, labels=np.array(labels), names=np.array(names), **splits)


def crop_resize(x, T, p_interval, rng):
    """CTR-GCN valid_crop_resize: x (L,2,V,3) -> (T,2,V,3)."""
    L = x.shape[0]
    if len(p_interval) == 1:
        p = p_interval[0]; cl = max(int(L * p), 1); b = (L - cl) // 2
    else:
        p = rng.uniform(*p_interval)
        cl = int(min(max(int(np.floor(L * p)), 64), L)); b = rng.integers(0, L - cl + 1)
    seg = x[b:b + cl]
    pos = np.linspace(0, cl - 1, T)
    i0 = np.floor(pos).astype(int); i1 = np.minimum(i0 + 1, cl - 1); f = (pos - i0)[:, None, None, None]
    return (1 - f) * seg[i0] + f * seg[i1]


def random_rot(x, theta, rng):
    a = rng.uniform(-theta, theta, 3)
    cx, cy, cz = np.cos(a); sx, sy, sz = np.sin(a)
    Rx = np.array([[1, 0, 0], [0, cx, sx], [0, -sx, cx]]); Ry = np.array([[cy, 0, -sy], [0, 1, 0], [sy, 0, cy]])
    Rz = np.array([[cz, sz, 0], [-sz, cz, 0], [0, 0, 1]])
    return x @ (Rz @ Ry @ Rx).T.astype(np.float32)


def to_stream(x, stream):
    """x (T,2,V,3) joint coords -> stream array (3,T,V,2)."""
    if 'b' in stream:
        b = np.zeros_like(x)
        for v1, v2 in NTU_PAIRS:
            b[:, :, v1 - 1] = x[:, :, v1 - 1] - x[:, :, v2 - 1]
        x = b
    if 'm' in stream:
        m = np.zeros_like(x); m[:-1] = x[1:] - x[:-1]; x = m
    return np.ascontiguousarray(x.transpose(3, 0, 2, 1)).astype(np.float32)


class NTU(Dataset):
    def __init__(self, name, split, train, stream='j', T=64, rot=0.3, tempo=None):
        prepare(name)
        base = os.path.join(ROOT, name)
        meta = np.load(base + '_idx.npz')
        self.off, self.labels = meta['off'], meta['labels']
        self.idx = meta[f'{split}_{"train" if train else "val"}']
        self.kp_path = base + '_kp.npy'; self.kp = None
        self.train, self.stream, self.T, self.rot = train, stream, T, rot
        self.tempo = tempo            # test-time tempo factor (robustness study): resample the valid sequence
        self.epoch = 0

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        if self.kp is None:
            self.kp = np.load(self.kp_path, mmap_mode='r')
        j = self.idx[i]
        x = np.asarray(self.kp[self.off[j]:self.off[j + 1]], dtype=np.float32)
        # train: draw from the worker torch RNG, which advances across epochs (persistent workers never see
        # attribute updates made in the main process); test: deterministic per sample
        rng = np.random.default_rng(int(torch.randint(0, 2 ** 62, (1,)).item()) if self.train else i)
        if self.tempo is not None and self.tempo != 1:
            L = x.shape[0]; L2 = max(int(round(L / self.tempo)), 2)
            pos = np.linspace(0, L - 1, L2); i0 = np.floor(pos).astype(int); i1 = np.minimum(i0 + 1, L - 1)
            f = (pos - i0)[:, None, None, None]; x = (1 - f) * x[i0] + f * x[i1]
        if self.train:
            x = crop_resize(x, self.T, (0.5, 1.0), rng)
            if self.rot:
                x = random_rot(x, self.rot, rng)
        else:
            x = crop_resize(x, self.T, (0.95,), rng)
        return torch.from_numpy(to_stream(x.astype(np.float32), self.stream)), int(self.labels[j])


# ----------------------------------------------------------------------------- NW-UCLA (CTR-GCN feeder)
UCLA_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'ucla', 'all_sqe')
UCLA_INWARD = [(1, 2), (2, 3), (4, 3), (5, 3), (6, 5), (7, 6), (8, 7), (9, 3), (10, 9), (11, 10), (12, 11), (13, 1),
               (14, 13), (15, 14), (16, 15), (17, 1), (18, 17), (19, 18), (20, 19)]
UCLA_PAIRS = ((1, 2), (2, 3), (3, 3), (4, 3), (5, 3), (6, 5), (7, 6), (8, 7), (9, 3), (10, 9), (11, 10), (12, 11),
              (13, 1), (14, 13), (15, 14), (16, 15), (17, 1), (18, 17), (19, 18), (20, 19))
UCLA_PARTS = [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15], [16, 17, 18, 19]]


class UCLA(Dataset):
    """views 1,2 train / view 3 test; CTR-GCN augmentation (random view rotation +-60 deg, scale 0.5-1.5,
    min-max normalisation, random sorted frame sampling to 52 frames)."""
    def __init__(self, train, stream='j', T=52, tempo=None, repeat=1):
        import json
        self.repeat = repeat if train else 1   # CTR-GCN: train_feeder_args.repeat = 5
        fs = sorted(f for f in os.listdir(UCLA_ROOT) if f.endswith('.json'))
        fs = [f for f in fs if (f.split('_')[3][:3] != 'v03') == train]
        self.data, self.labels = [], []
        for f in fs:
            j = json.load(open(os.path.join(UCLA_ROOT, f)))
            self.data.append(np.array(j['skeletons'], np.float32)); self.labels.append(int(j['label']) - 1)
        self.train, self.stream, self.T, self.tempo, self.epoch = train, stream, T, tempo, 0
        self.idx = np.arange(len(fs))

    def __len__(self):
        return len(self.idx) * self.repeat

    @staticmethod
    def view_transform(v, agx, agy, s):
        agx, agy = math.radians(agx), math.radians(agy)
        Rx = np.array([[1, 0, 0], [0, math.cos(agx), math.sin(agx)], [0, -math.sin(agx), math.cos(agx)]])
        Ry = np.array([[math.cos(agy), 0, -math.sin(agy)], [0, 1, 0], [math.sin(agy), 0, math.cos(agy)]])
        Ss = np.diag([s, s, s])
        return (v.reshape(-1, 3) @ (Rx @ Ry @ Ss).T).reshape(v.shape)

    def __getitem__(self, i):
        i = self.idx[i % len(self.idx)]
        v = self.data[i].copy()
        # train: draw from the worker torch RNG, which advances across epochs (persistent workers never see
        # attribute updates made in the main process); test: deterministic per sample
        rng = np.random.default_rng(int(torch.randint(0, 2 ** 62, (1,)).item()) if self.train else i)
        if self.tempo is not None and self.tempo != 1:
            L = v.shape[0]; L2 = max(int(round(L / self.tempo)), 2)
            pos = np.linspace(0, L - 1, L2); i0 = np.floor(pos).astype(int); i1 = np.minimum(i0 + 1, L - 1)
            f = (pos - i0)[:, None, None]; v = (1 - f) * v[i0] + f * v[i1]
        v = v - v[0, 1]
        if self.train:
            v = self.view_transform(v, rng.integers(-60, 61), rng.integers(-60, 61), rng.uniform(0.5, 1.5))
        flat = v.reshape(-1, 3); mn, mx = flat.min(0), flat.max(0)
        v = ((v - mn) / (mx - mn + 1e-8)) * 2 - 1
        L = v.shape[0]
        if self.train:
            idx = np.sort(rng.choice(np.tile(np.arange(L), 100), self.T, replace=False))
        else:
            idx = np.linspace(0, L - 1, self.T).astype(int)
        x = v[idx][:, None]                                               # T,1,V,3
        if 'b' in self.stream:
            b = np.zeros_like(x)
            for v1, v2 in UCLA_PAIRS:
                b[:, :, v1 - 1] = x[:, :, v1 - 1] - x[:, :, v2 - 1]
            x = b
        if 'm' in self.stream:
            m = np.zeros_like(x); m[:-1] = x[1:] - x[:-1]; x = m
        return torch.from_numpy(np.ascontiguousarray(x.transpose(3, 0, 2, 1)).astype(np.float32)), self.labels[i]
