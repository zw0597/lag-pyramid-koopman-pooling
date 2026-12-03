"""Test-time perturbations for trained CTR-GCN(+Koopman) models (no retraining).
python robust_eval.py runs/ucla/ucla_v3_j_gap_s1 [...]
  tempo   : the raw sequence is resampled by factor rho before the standard test pipeline
  partial : only the first p fraction of each raw sequence is observed (early recognition)
Writes robust.json next to the model.
"""
import json, os, sys, numpy as np, torch
from torch.utils.data import DataLoader
import ntu_data, models

TEMPOS = [0.5, 0.71, 1.41, 2.0]
PARTIAL = [0.4, 0.6, 0.8]


class Partial(torch.utils.data.Dataset):
    def __init__(self, base, p):
        self.b, self.p = base, p

    def __len__(self):
        return len(self.b)

    def __getitem__(self, i):
        b = self.b
        if isinstance(b, ntu_data.UCLA):
            j = b.idx[i % len(b.idx)]; full = b.data[j]; b.data[j] = full[:max(2, int(round(len(full) * self.p)))]
            try:
                return b[i]
            finally:
                b.data[j] = full
        if b.kp is None:
            b.kp = np.load(b.kp_path, mmap_mode='r')
        j = b.idx[i]; L = b.off[j + 1] - b.off[j]
        x = np.asarray(b.kp[b.off[j]:b.off[j] + max(2, int(round(L * self.p)))], dtype=np.float32)
        x = ntu_data.crop_resize(x, b.T, (0.95,), None)
        return torch.from_numpy(ntu_data.to_stream(x, b.stream)), int(b.labels[j])


@torch.no_grad()
def acc(net, ds, dev):
    c = n = 0
    for x, y in DataLoader(ds, 128, num_workers=0):
        c += (net(x.to(dev)).argmax(1).cpu() == y).sum().item(); n += len(y)
    return c / n


if __name__ == '__main__':
    dev = torch.device('mps')
    for run in sys.argv[1:]:
        cfg = json.load(open(os.path.join(run, 'final.json')))['args']
        if os.path.exists(os.path.join(run, 'robust.json')):
            continue
        if cfg['data'] == 'ucla':
            ncls, V, M, inward, parts = 10, 20, 1, ntu_data.UCLA_INWARD, ntu_data.UCLA_PARTS
            mk = lambda tempo=None: ntu_data.UCLA(False, cfg['stream'], cfg['T'], tempo=tempo)
        else:
            ncls, V, M, inward, parts = (60 if cfg['data'] == 'ntu60' else 120), 25, 2, ntu_data.INWARD, ntu_data.PARTS
            mk = lambda tempo=None: ntu_data.NTU(cfg['data'], cfg['split'], False, cfg['stream'], cfg['T'], tempo=tempo)
        net = models.CTRGCN(ncls, V, M, 3, models.spatial_graph(inward, V), parts=parts, head=cfg['head'],
                            head_kw=json.loads(cfg['kw'])).to(dev)
        net.load_state_dict(torch.load(os.path.join(run, 'model.pt'), map_location=dev)); net.eval()
        res = dict(clean=acc(net, mk(), dev))
        for r in TEMPOS:
            res[f'tempo_{r}'] = acc(net, mk(r), dev)
        for p in PARTIAL:
            res[f'partial_{p}'] = acc(net, Partial(mk(), p), dev)
        json.dump(res, open(os.path.join(run, 'robust.json'), 'w'))
        print(run, json.dumps({k: round(v * 100, 2) for k, v in res.items()}), flush=True)
