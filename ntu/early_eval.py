"""Early action recognition (online / partial observation) with trained CTR-GCN models -- no retraining.

Protocol (fixed before any result was seen, 2026-12-13): for an observation ratio p in {0.1, ..., 0.9}, only the
first round(p * L) valid frames of each test sequence are available (at least 2); they go through the standard test
pipeline of training (central 0.95 crop, linear resampling to T frames). p = 1 is the ordinary test set, whose
logits are stored by train.py (logits.npy); the first model is re-evaluated at p = 1 as a consistency check.

python early_eval.py runs/spatial/ntu60_xsub_j_gap_tk1_s1 [...]   ->  <run>/early.npz  (logits[p], labels)
"""
import json, os, sys, time, numpy as np, torch
from torch.utils.data import DataLoader, Dataset
import ntu_data, models

RATIOS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


class Early(Dataset):
    def __init__(self, base, p):
        self.b, self.p = base, p

    def __len__(self):
        return len(self.b)

    def __getitem__(self, i):
        b = self.b
        if b.kp is None:
            b.kp = np.load(b.kp_path, mmap_mode='r')
        j = b.idx[i]; L = int(b.off[j + 1] - b.off[j])
        n = L if self.p >= 1 else max(2, int(round(L * self.p)))
        x = np.asarray(b.kp[b.off[j]:b.off[j] + n], dtype=np.float32)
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
    checked = False
    for run in sys.argv[1:]:
        dst = os.path.join(run, 'early.npz')
        if os.path.exists(dst):
            print('done already', run, flush=True); continue
        cfg = json.load(open(os.path.join(run, 'final.json')))['args']
        ncls = 60 if cfg['data'] == 'ntu60' else 120
        net = models.CTRGCN(ncls, 25, 2, 3, models.spatial_graph(ntu_data.INWARD, 25), parts=ntu_data.PARTS,
                            head=cfg['head'], head_kw=json.loads(cfg['kw']), tk=cfg.get('tk', 5)).to(dev)
        net.load_state_dict(torch.load(os.path.join(run, 'model.pt'), map_location=dev)); net.eval()
        base = ntu_data.NTU(cfg['data'], cfg['split'], False, cfg['stream'], cfg['T'])
        ref = np.load(os.path.join(run, 'logits.npy')); y_ref = np.load(os.path.join(run, 'labels.npy'))
        res, t0 = {}, time.time()
        if not checked and not os.path.exists(os.path.join(run, 'early_partial')):   # p = 1 reproduces stored logits
            L1, y1 = logits(net, Early(base, 1.0), dev)
            assert (y1 == y_ref).all()
            agree = float((L1.argmax(1) == ref.argmax(1)).mean())
            print(f'check p=1: acc {np.mean(L1.argmax(1) == y1) * 100:.2f} vs stored {np.mean(ref.argmax(1) == y_ref) * 100:.2f}'
                  f', prediction agreement {agree * 100:.2f}%', flush=True)
            checked = True
        part = os.path.join(run, 'early_partial'); os.makedirs(part, exist_ok=True)   # survives reboots
        for p in RATIOS:
            fp = os.path.join(part, f'p{p}.npy')
            if os.path.exists(fp):
                res[f'p{p}'] = np.load(fp); continue
            Lp, yp = logits(net, Early(base, p), dev)
            assert (yp == y_ref).all()
            np.save(fp + '.tmp.npy', Lp); os.replace(fp + '.tmp.npy', fp)
            res[f'p{p}'] = Lp
            print(f'  {run} p{p}: {np.mean(Lp.argmax(1) == y_ref) * 100:.2f}', flush=True)
        res['p1.0'] = ref
        np.savez_compressed(dst, labels=y_ref, **res)
        print(run, ' '.join(f"{k}:{np.mean(v.argmax(1) == y_ref) * 100:.2f}" for k, v in res.items()),
              f'{(time.time() - t0) / 60:.1f} min', flush=True)
