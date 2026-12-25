"""NTU RGB+D 60 with frozen per-frame features: the 2D keypoints of a pretrained per-frame pose estimator
(HRNet, COCO-17, PYSKL ntu60_hrnet.pkl), used exactly as cached by build_frozen2d.py.

One frame at a time: the cache holds per-frame, bbox-normalised 2D joints and no temporal information.
COCO-17 layout (0-based): 0 nose, 1 l_eye, 2 r_eye, 3 l_ear, 4 r_ear, 5 l_shoulder, 6 r_shoulder, 7 l_elbow,
8 r_elbow, 9 l_wrist, 10 r_wrist, 11 l_hip, 12 r_hip, 13 l_knee, 14 r_knee, 15 l_ankle, 16 r_ankle.
"""
import os, numpy as np, torch
from torch.utils.data import Dataset
import ntu_data

ROOT = ntu_data.ROOT
# 1-based (child, parent) pairs, same convention as ntu_data.INWARD
COCO_INWARD = [(2, 1), (3, 1), (4, 2), (5, 3), (6, 1), (7, 1), (7, 6), (8, 6), (10, 8), (9, 7), (11, 9), (12, 6),
               (13, 7), (13, 12), (14, 12), (16, 14), (15, 13), (17, 15)]
# body parts (0-based): torso+head, left arm, right arm, left leg, right leg  (same five parts as the 3D pipeline)
COCO_PARTS = [[0, 1, 2, 3, 4, 5, 6, 11, 12], [7, 9], [8, 10], [13, 15], [14, 16]]


class NTU2D(Dataset):
    """(2, T, 17, 2) per sample: 2 persons x 17 joints x (x, y); same crop/resample protocol as ntu_data.NTU."""

    def __init__(self, split='xsub', train=True, T=64):
        base = os.path.join(ROOT, 'ntu60_hr2d')
        meta = np.load(base + '_idx.npz')
        self.off, self.labels = meta['off'], meta['labels']
        self.idx = meta[f'{split}_{"train" if train else "val"}']
        self.kp_path = base + '.npy'; self.kp = None
        self.train, self.T = train, T

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        if self.kp is None:
            self.kp = np.load(self.kp_path, mmap_mode='r')
        j = self.idx[i]
        x = np.asarray(self.kp[self.off[j]:self.off[j + 1]], dtype=np.float32).reshape(-1, 2, 17, 2)
        rng = np.random.default_rng(int(torch.randint(0, 2 ** 62, (1,)).item()) if self.train else i)
        x = ntu_data.crop_resize(x, self.T, (0.5, 1.0) if self.train else (0.95,), rng)
        x = np.ascontiguousarray(x.transpose(3, 0, 2, 1), dtype=np.float32)      # crop_resize interpolates in float64
        return torch.from_numpy(x), int(self.labels[j])
