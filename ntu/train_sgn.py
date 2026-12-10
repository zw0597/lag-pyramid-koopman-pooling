"""Train SGN / SGN+LKP / SGN+MLP on NTU RGB+D with the official SGN recipe (github.com/microsoft/SGN):
seq_translation (origin = joint 2 of actor 1 in its first valid frame), all-zero frames removed, two-person frames
split into consecutive single-person frames (turn_two_to_one), 20 segments with one random frame each, random 3-axis
rotation (theta 0.3 cross-subject / 0.5 cross-view), Adam lr 1e-3 wd 1e-4, batch 64, 120 epochs, decay x0.1 at
60/90/110, label smoothing 0.1; test = mean logits over 5 random samplings (fixed sampling seed, identical for all
models so that predictions are paired).  We report the LAST epoch (the official main.py merges train+val, monitors
test accuracy and reports the best test epoch).  Known deviations, identical for all heads: skeletons come from the
PYSKL 3D annotations rather than SGN's own denoising scripts, and label smoothing spreads eps uniformly over all C
classes (target 1-eps+eps/C) instead of eps/(C-1) over the non-target classes.

python train_sgn.py --data ntu60 --split xsub --head max|mkp|mlp --seed 1
-> runs/sgn/<data>_<split>_j_<head>_s<seed>/{log.txt, ckpt.pt, final.json, logits.npy, labels.npy, model.pt}
"""
import argparse, json, os, pickle, time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import sgn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..', 'data', 'ntu')
ap = argparse.ArgumentParser()
ap.add_argument('--data', default='ntu60'); ap.add_argument('--split', default='xsub')
ap.add_argument('--head', default='max'); ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--epochs', type=int, default=120); ap.add_argument('--bs', type=int, default=64)
ap.add_argument('--seg', type=int, default=20); ap.add_argument('--eval_every', type=int, default=5)
ap.add_argument('--notem', action='store_true');
ap.add_argument('--stream', default='j'); ap.add_argument('--tag', default='sgn')       # naming compatible with watchdog
a = ap.parse_args()
dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
out = os.path.join(HERE, 'runs', a.tag, f'{a.data}_{a.split}_j_{a.head}_s{a.seed}')
os.makedirs(out, exist_ok=True)
LOG = open(os.path.join(out, 'log.txt'), 'a')


def log(s):
    print(s, flush=True); LOG.write(s + '\n'); LOG.flush()


# ---------------------------------------------------------------- data (cached once per dataset)
def build_cache(name):
    base = os.path.join(ROOT, f'{name}_sgn')
    if os.path.exists(base + '_idx.npz'):
        return
    d = pickle.load(open(os.path.join(ROOT, f'{name}_3danno.pkl'), 'rb'))
    seqs, labels, names = [], [], []
    for ann in d['annotations']:
        kp = ann['keypoint'].astype(np.float32)                  # M,T,25,3 (camera coordinates)
        M, T = kp.shape[:2]
        ske = np.zeros((T, 150), np.float32)
        ske[:, :75] = kp[0].reshape(T, 75)
        if M > 1:
            ske[:, 75:] = kp[1].reshape(T, 75)
        two = M > 1
        miss1 = np.where(ske[:, :75].sum(1) == 0)[0]; miss2 = np.where(ske[:, 75:].sum(1) == 0)[0]
        nz = np.where(np.any(ske[:, :75] != 0, 1))[0]
        i = nz[0] if len(nz) else 0
        origin = ske[i, 3:6].copy()                              # joint 2 of actor 1
        if two:
            ske -= np.tile(origin, 50)
            ske[miss1, :75] = 0; ske[miss2, 75:] = 0
        else:
            ske[:, :75] -= np.tile(origin, 25)
        ske = ske[~np.all(ske == 0, 1)]                          # data.py: drop all-zero frames
        rows = []                                                # data.py: turn_two_to_one
        for f in ske:
            if np.all(f[:75] == 0):
                rows.append(f[75:])
            elif np.all(f[75:] == 0):
                rows.append(f[:75])
            else:
                rows.append(f[:75]); rows.append(f[75:])
        seqs.append(np.asarray(rows, np.float32)); labels.append(ann['label']); names.append(ann['frame_dir'])
    off = np.concatenate([[0], np.cumsum([len(s) for s in seqs])])
    mm = np.lib.format.open_memmap(base + '_kp.npy', 'w+', np.float32, (int(off[-1]), 75))
    for k, s in enumerate(seqs):
        mm[off[k]:off[k + 1]] = s
    mm.flush()
    pos = {n: k for k, n in enumerate(names)}
    splits = {k: np.array([pos[n] for n in v]) for k, v in d['split'].items() if all(n in pos for n in v)}
    np.savez(base + '_idx.npz', off=off, labels=np.array(labels), **splits)


build_cache(a.data)
meta = np.load(os.path.join(ROOT, f'{a.data}_sgn_idx.npz'))
KP = np.load(os.path.join(ROOT, f'{a.data}_sgn_kp.npy'), mmap_mode='r')
OFF, LAB = meta['off'], meta['labels']
tr_idx, te_idx = meta[f'{a.split}_train'], meta[f'{a.split}_val']
ncls = int(LAB.max()) + 1
theta = 0.5 if a.split == 'xview' else 0.3


def sample(j, rng):
    """data.py sub_seq: pad to seg, split into seg groups, one random frame per group."""
    s = np.asarray(KP[OFF[j]:OFF[j + 1]])
    if len(s) < a.seg:
        s = np.concatenate([s, np.zeros((a.seg - len(s), 75), np.float32)])
    dur = len(s) // a.seg
    o = np.arange(a.seg) * dur + rng.integers(0, dur, a.seg)
    return s[o]


def rot_batch(x, rng):
    """data.py _transform: one random 3-axis rotation per sequence, uniform in [-theta, theta]."""
    B = x.shape[0]
    r = rng.uniform(-theta, theta, (B, 3)); c, s = np.cos(r), np.sin(r)
    o, z = np.ones(B), np.zeros(B)
    Rx = np.stack([np.stack([o, z, z], -1), np.stack([z, c[:, 0], s[:, 0]], -1), np.stack([z, -s[:, 0], c[:, 0]], -1)], 1)
    Ry = np.stack([np.stack([c[:, 1], z, -s[:, 1]], -1), np.stack([z, o, z], -1), np.stack([s[:, 1], z, c[:, 1]], -1)], 1)
    Rz = np.stack([np.stack([c[:, 2], s[:, 2], z], -1), np.stack([-s[:, 2], c[:, 2], z], -1), np.stack([z, z, o], -1)], 1)
    R = (Rz @ Ry @ Rx).astype(np.float32)                           # B,3,3 (rz.matmul(ry).matmul(rx))
    v = x.reshape(B, -1, 3)                                         # B, seg*25, 3
    return np.einsum('bij,bnj->bni', R, v).reshape(x.shape)


def smooth_ce(logits, y, eps=0.1):
    lp = F.log_softmax(logits, -1)
    return -(lp.gather(1, y[:, None]).squeeze(1) * (1 - eps) + lp.mean(-1) * eps).mean()


def evaluate(model, n_crops=5):
    model.eval(); rng = np.random.default_rng(12345)              # same sampling for every model -> paired tests
    outs = []
    with torch.no_grad():
        for b in range(0, len(te_idx), 64):
            js = te_idx[b:b + 64]
            xs = np.stack([sample(j, rng) for j in js for _ in range(n_crops)])
            L = model(torch.from_numpy(xs).to(dev)).float().view(len(js), n_crops, -1).mean(1)
            outs.append(L.cpu().numpy())
    model.train()
    L = np.concatenate(outs)
    return L, float((L.argmax(1) == LAB[te_idx]).mean())


# ---------------------------------------------------------------- model / optimiser (resumable)
torch.manual_seed(a.seed); np.random.seed(a.seed)
model = sgn.SGN(ncls, seg=a.seg, head=a.head, use_tem=not a.notem).to(dev)
nparams = sum(p.numel() for p in model.parameters())
opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[60, 90, 110], gamma=0.1)
start, hist, t0, hours0 = 0, [], time.time(), 0.0
ck = os.path.join(out, 'ckpt.pt')
if os.path.exists(ck):
    s = torch.load(ck, map_location='cpu', weights_only=False)
    model.load_state_dict(s['model']); opt.load_state_dict(s['opt']); sched.load_state_dict(s['sched'])
    start, hist, hours0 = s['epoch'] + 1, s['hist'], s.get('hours', 0.0)
    log(f'RESUME from epoch {start}')
else:
    log(json.dumps(vars(a)) + f' params {nparams}')
rng = np.random.default_rng(a.seed * 1000 + start)

for ep in range(start, a.epochs):
    te = time.time(); perm = rng.permutation(tr_idx); tl, tc, n = 0.0, 0, 0
    for b in range(0, len(perm) - a.bs + 1, a.bs):               # full batches (official drop_last-like behaviour)
        js = perm[b:b + a.bs]
        x = rot_batch(np.stack([sample(j, rng) for j in js]), rng)
        y = torch.from_numpy(LAB[js]).long().to(dev)
        out_ = model(torch.from_numpy(x).to(dev))
        loss = smooth_ce(out_, y)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        tl += loss.item() * len(js); tc += int((out_.argmax(1) == y).sum()); n += len(js)
    sched.step()
    msg = f'ep {ep} loss {tl / n:.4f} train_acc {tc / n:.4f} lr {opt.param_groups[0]["lr"]:.6g} {time.time() - te:.0f}s'
    if (ep + 1) % a.eval_every == 0 or ep >= a.epochs - 10:
        _, acc = evaluate(model); hist.append([ep, acc]); msg += f' test {acc:.4f}'
    log(msg)
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=ep, hist=hist,
                    hours=hours0 + (time.time() - t0) / 3600), ck)

L, acc = evaluate(model)
np.save(os.path.join(out, 'logits.npy'), L); np.save(os.path.join(out, 'labels.npy'), LAB[te_idx])
torch.save(model.state_dict(), os.path.join(out, 'model.pt'))
hours = hours0 + (time.time() - t0) / 3600
json.dump(dict(final=acc, hist=hist, params=nparams, hours=hours, args=vars(a)), open(os.path.join(out, 'final.json'), 'w'))
log(f'FINAL test (5 samplings, last epoch) {acc:.4f}  params {nparams}  {hours:.2f} h')
