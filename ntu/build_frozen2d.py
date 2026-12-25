"""Frozen per-frame features for NTU RGB+D 60: the 2D keypoints of a pretrained per-frame pose estimator (HRNet,
COCO-17, PYSKL ntu60_hrnet.pkl), used as they are. One frame at a time: no temporal modelling.
Feature per frame: bbox-normalised 2D joints (x - cx)/s, (y - cy)/s per person (cx,cy = keypoint bbox centre,
s = max(w,h)), 2 persons x 17 joints x 2 coords = 68 values; absent person = zeros.
Output: ../data/ntu/ntu60_hr2d.npy  (sum_T, 68) float16 + ntu60_hr2d_idx.npz (off, labels, names, splits).
   python build_frozen2d.py
"""
import os, pickle, time, numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'ntu')


def main():
    d = pickle.load(open(os.path.join(ROOT, 'ntu60_hrnet.pkl'), 'rb'))
    ann = d['annotations']; n = len(ann)
    lens = np.array([a['keypoint'].shape[1] for a in ann]); off = np.concatenate([[0], np.cumsum(lens)])
    mm = np.lib.format.open_memmap(os.path.join(ROOT, 'ntu60_hr2d.npy'), 'w+', np.float16, (int(off[-1]), 68))
    names = np.array([a['frame_dir'] for a in ann]); labels = np.array([a['label'] for a in ann])
    t0 = time.time(); bad = 0
    for i, a in enumerate(ann):
        kp = a['keypoint'].astype(np.float32)                 # (P, T, 17, 2)
        P, T = kp.shape[:2]
        lo, hi = kp.min(2), kp.max(2)                         # P,T,2
        c = (lo + hi) / 2; s = (hi - lo).max(-1, keepdims=True).clip(1e-3)   # P,T,2 and P,T,1
        k = (kp - c[:, :, None]) / s[:, :, :, None]           # P,T,17,2
        out = np.zeros((T, 68), np.float32)
        for p in range(min(P, 2)):
            out[:, p * 34:(p + 1) * 34] = k[p].reshape(T, 34)
        if not np.isfinite(out).all():
            bad += 1; out = np.nan_to_num(out)
        mm[off[i]:off[i + 1]] = out.astype(np.float16)
        if i % 10000 == 0:
            print(f'{i}/{n}  {time.time() - t0:.0f}s', flush=True)
    mm.flush()
    pos = {nm: i for i, nm in enumerate(names)}
    splits = {k: np.array([pos[nm] for nm in v if nm in pos]) for k, v in d['split'].items()}
    np.savez(os.path.join(ROOT, 'ntu60_hr2d_idx.npz'), off=off, labels=labels, names=names, **splits)
    print(f'wrote ntu60_hr2d.npy: {n} seqs, {int(off[-1])} frames, dim 68, bad {bad}, {time.time() - t0:.0f}s')
    print('range of normalised coords:', float(mm[:200000].min()), float(mm[:200000].max()))


if __name__ == '__main__':
    main()
