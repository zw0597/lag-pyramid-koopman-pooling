"""Time-reversal probe of trained CTR-GCN models (no retraining) -- a large-scale check of Proposition 2.

Protocol (fixed before any result was seen, 2026-12-14): every NTU RGB+D 60 X-Sub test sequence is played backwards
and passed through the standard test pipeline (central 0.95 crop, resampling to T frames). We store the logits; the
statistics (early_stats-like) are computed by reverse_stats.py:
  * agreement  : fraction of test sequences whose predicted class is the same for the sequence and its reversal
                 (an order-blind aggregator on a frame-wise encoder gives ~100 %),
  * partner    : for the 14 classes that form 7 time-reversal pairs, fraction of reversed sequences that are assigned
                 to the partner class of the pair (e.g. reversed "wear glasses" -> "take off glasses").
python reverse_eval.py runs/spatial/ntu60_xsub_j_gap_tk1_s1 [...]   ->  <run>/reverse.npz
"""
import json, os, sys, numpy as np, torch
from torch.utils.data import DataLoader, Dataset
import ntu_data, models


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
        x = np.asarray(b.kp[b.off[j]:b.off[j + 1]], dtype=np.float32)[::-1].copy()
        x = ntu_data.crop_resize(x, b.T, (0.95,), None)
        return torch.from_numpy(ntu_data.to_stream(x.astype(np.float32), b.stream)), int(b.labels[j])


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
        ncls = 60 if cfg['data'] == 'ntu60' else 120
        net = models.CTRGCN(ncls, 25, 2, 3, models.spatial_graph(ntu_data.INWARD, 25), parts=ntu_data.PARTS,
                            head=cfg['head'], head_kw=json.loads(cfg['kw']), tk=cfg.get('tk', 5)).to(dev)
        net.load_state_dict(torch.load(os.path.join(run, 'model.pt'), map_location=dev)); net.eval()
        base = ntu_data.NTU(cfg['data'], cfg['split'], False, cfg['stream'], cfg['T'])
        y_ref = np.load(os.path.join(run, 'labels.npy'))
        L, y = logits(net, Reversed(base), dev)
        assert (y == y_ref).all()
        np.savez_compressed(dst, logits=L, labels=y)
        fwd = np.load(os.path.join(run, 'logits.npy')).argmax(1)
        print(run, f'agreement {np.mean(L.argmax(1) == fwd) * 100:.2f}%', flush=True)
