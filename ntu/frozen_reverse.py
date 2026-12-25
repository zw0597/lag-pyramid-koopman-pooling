"""Time-reversal probe for the frozen per-frame feature runs (no retraining), same protocol as reverse_eval.py.
With a frame-wise encoder (tk=1) and frozen per-frame features, GAP is exactly order-blind, so the probe measures
what each aggregator alone does with temporal order.
python frozen_reverse.py runs/frozen/ntu60_xsub_hr2d_gap_s1 [...]   ->  <run>/reverse.npz
"""
import json, os, sys, numpy as np, torch
from torch.utils.data import DataLoader, Dataset
import frozen2d, ntu_data, models


class Reversed(Dataset):
    def __init__(self, base):
        self.b = base

    def __len__(self):
        return len(self.b)

    def __getitem__(self, i):
        b = self.b
        if b.kp is None:
            b.kp = np.load(b.kp_path, mmap_mode='r')
        j = b.idx[i]
        x = np.asarray(b.kp[b.off[j]:b.off[j + 1]], dtype=np.float32).reshape(-1, 2, 17, 2)[::-1].copy()
        x = ntu_data.crop_resize(x, b.T, (0.95,), None)
        x = np.ascontiguousarray(x.transpose(3, 0, 2, 1), dtype=np.float32)
        return torch.from_numpy(x), int(b.labels[j])


@torch.no_grad()
def logits(net, ds, dev):
    out, ys = [], []
    for x, y in DataLoader(ds, 128, num_workers=0):
        out.append(net(x.to(dev)).float().cpu()); ys.append(y)
    return torch.cat(out).numpy(), torch.cat(ys).numpy()


if __name__ == '__main__':
    dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    for run in sys.argv[1:]:
        dst = os.path.join(run, 'reverse.npz')
        if os.path.exists(dst) or not os.path.exists(os.path.join(run, 'model.pt')):
            print('skip', run, flush=True); continue
        cfg = json.load(open(os.path.join(run, 'final.json')))['args']
        net = models.CTRGCN(60, 17, 2, 2, models.spatial_graph(frozen2d.COCO_INWARD, 17), parts=frozen2d.COCO_PARTS,
                            head=cfg['head'], head_kw=json.loads(cfg['kw']), tk=1).to(dev)
        net.load_state_dict(torch.load(os.path.join(run, 'model.pt'), map_location=dev)); net.eval()
        base = frozen2d.NTU2D(cfg['split'], False, cfg['T'])
        y_ref = np.load(os.path.join(run, 'labels.npy'))
        L, y = logits(net, Reversed(base), dev)
        assert (y == y_ref).all()
        np.savez_compressed(dst, logits=L, labels=y)
        fwd = np.load(os.path.join(run, 'logits.npy')).argmax(1)
        print(run, f'agreement {np.mean(L.argmax(1) == fwd) * 100:.2f}%', flush=True)
