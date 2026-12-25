"""Train the aggregators on FROZEN per-frame features (NTU RGB+D 60 X-Sub, HRNet 2D keypoints, see frozen2d.py).

The features come from a pretrained per-frame pose estimator and are never fine-tuned. The encoder on top is
CTR-GCN-S (--tk 1: no temporal mixing at all, each frame is processed on its own), so the ONLY operation that
looks across frames is the aggregator (GAP / GAP-MLP / TPP / Transformer / LKP).
Recipe identical to train.py (SGD 0.1, wd 4e-4, bs 64, 65 epochs, x0.1 at 35/55); no rotation augmentation
(the features are image-plane 2D coordinates). Last-epoch accuracy is reported.
"""
import argparse, json, os, time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
import frozen2d, models

ap = argparse.ArgumentParser()
ap.add_argument('--data', default='ntu60', choices=['ntu60'])   # also lets the GPU idle gate and the watchdog find the job
ap.add_argument('--split', default='xsub'); ap.add_argument('--head', default='gap'); ap.add_argument('--kw', default='{}')
ap.add_argument('--tag', default='frozen'); ap.add_argument('--epochs', type=int, default=65); ap.add_argument('--bs', type=int, default=64)
ap.add_argument('--lr', type=float, default=0.1); ap.add_argument('--wd', type=float, default=4e-4)
ap.add_argument('--opt', default='sgd', choices=['sgd', 'adamw'])
ap.add_argument('--opt_scope', default='all', choices=['all', 'head'])
ap.add_argument('--steps', default='35,55'); ap.add_argument('--warm', type=int, default=5)
ap.add_argument('--T', type=int, default=64); ap.add_argument('--ls', type=float, default=0.0)
ap.add_argument('--seed', type=int, default=1); ap.add_argument('--workers', type=int, default=0)
ap.add_argument('--amp', default='none'); ap.add_argument('--compile', type=int, default=1); ap.add_argument('--bench', type=int, default=0)
ap.add_argument('--subset', type=float, default=1.0); ap.add_argument('--eval_every', type=int, default=5)
ap.add_argument('--name', default='')
ap.add_argument('--val_holdout', type=int, default=0)
ap.add_argument('--select', default='last', choices=['last', 'val'])
a = ap.parse_args()

if __name__ == '__main__':
    import resource
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(65536, hard), hard))
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs', a.tag,
                       f'{a.data}_{a.split}_hr2d_{a.head}_s{a.seed}' + (f'_{a.opt}' if a.opt != 'sgd' else '') + (f'_{a.name}' if a.name else ''))
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, 'final.json')) and not a.bench:
        print('done already', out); raise SystemExit
    ncls, V, M, C = 60, 17, 2, 2
    tr = frozen2d.NTU2D(a.split, True, a.T); te = frozen2d.NTU2D(a.split, False, a.T)
    val_ds = None
    if a.val_holdout:
        names = np.load(os.path.join(frozen2d.ROOT, 'ntu60_hr2d_idx.npz'))['names']
        subj = sorted({str(names[j])[9:12] for j in tr.idx})
        hold = set(np.random.default_rng(0).permutation(subj)[:a.val_holdout].tolist())
        is_hold = np.array([str(names[j])[9:12] in hold for j in tr.idx])
        va = frozen2d.NTU2D(a.split, True, a.T); va.idx = tr.idx[is_hold]; va.train = False
        tr.idx = tr.idx[~is_hold]
        val_ds = va
        print(f'validation holdout: subjects {sorted(hold)} -> {int(is_hold.sum())} of {len(is_hold)} training sequences', flush=True)
    if a.subset < 1:
        tr.idx = np.random.default_rng(0).permutation(tr.idx)[:int(len(tr.idx) * a.subset)]
    A = models.spatial_graph(frozen2d.COCO_INWARD, V)
    kw = json.loads(a.kw)
    net = models.CTRGCN(ncls, V, M, C, A, parts=frozen2d.COCO_PARTS, head=a.head, head_kw=kw, tk=1).to(dev)
    nparam = sum(p.numel() for p in net.parameters())
    if a.compile:
        net.backbone = torch.compile(net.backbone)
    fwd = net
    steps = [int(s) for s in a.steps.split(',')]
    if a.opt == 'sgd':
        opts = [torch.optim.SGD(net.parameters(), lr=a.lr, momentum=0.9, nesterov=True, weight_decay=a.wd)]
    else:
        is_agg = lambda n_: n_.startswith('kp') or n_.startswith('fc')
        head = [p for n_, p in net.named_parameters() if is_agg(n_)]
        body = [p for n_, p in net.named_parameters() if not is_agg(n_)]
        opts = [torch.optim.AdamW(head, lr=a.lr, weight_decay=a.wd)]
        opts.append(torch.optim.SGD(body, lr=0.1, momentum=0.9, nesterov=True, weight_decay=4e-4) if a.opt_scope == 'head'
                    else torch.optim.AdamW(body, lr=a.lr, weight_decay=a.wd))
    class Opts:
        def __init__(self, os_, a, steps):
            self.os, self.a, self.steps = os_, a, steps
            self.base = [g['lr'] for o in os_ for g in o.param_groups]
        def zero_grad(self, *x, **k):
            for o in self.os: o.zero_grad(*x, **k)
        def step(self):
            for o in self.os: o.step()
        def state_dict(self): return [o.state_dict() for o in self.os]
        def load_state_dict(self, d):
            for o, x in zip(self.os, d): o.load_state_dict(x)
        def lr(self, ep, it, nit):
            e = ep + it / nit
            f = (e + 1e-3) / self.a.warm if e < self.a.warm else 0.1 ** sum(ep >= s for s in self.steps)
            out = []
            for o in self.os:
                for g, b in zip(o.param_groups, self.base): out.append(b * f)
            return out
    opt = Opts(opts, a, steps)
    lw = dict(num_workers=a.workers, persistent_workers=True, prefetch_factor=4) if a.workers > 0 else dict(num_workers=0)
    dl = DataLoader(tr, a.bs, shuffle=True, drop_last=True, pin_memory=False, **lw)
    dlt = DataLoader(te, 128, shuffle=False, **lw)
    dlv = DataLoader(val_ds, 128, shuffle=False, **lw) if val_ds is not None else None
    amp = dict(device_type='mps', dtype=torch.bfloat16 if a.amp == 'bf16' else torch.float16, enabled=a.amp != 'none')
    log = open(os.path.join(out, 'log.txt'), 'a')
    def P(*s):
        msg = ' '.join(str(x) for x in s); print(msg, flush=True); print(msg, file=log, flush=True)
    P(json.dumps(vars(a)), 'params', nparam)

    @torch.no_grad()
    def evaluate(loader=None):
        net.eval(); logits, ys = [], []
        for x, y in (loader or dlt):
            with torch.autocast(**amp):
                o = fwd(x.to(dev))
            logits.append(o.float().cpu()); ys.append(y)
        L, Y = torch.cat(logits), torch.cat(ys)
        return float((L.argmax(1) == Y).float().mean()), L.numpy(), Y.numpy()

    best = 0; t0 = time.time(); hist = []; start = 0; prev_h = 0.0; vhist = []; best_v = (0, -1)
    ck = os.path.join(out, 'ckpt.pt')
    if os.path.exists(ck) and not a.bench:
        c = torch.load(ck, map_location=dev, weights_only=False)
        net.load_state_dict(c['net']); opt.load_state_dict(c['opt'])
        start, best, hist, prev_h = c['ep'] + 1, c['best'], c['hist'], c['hours']; vhist = c.get('vhist', []); best_v = tuple(c.get('best_v', (0, -1)))
        torch.manual_seed(a.seed * 1000 + start)
        P(f'RESUME from epoch {start}')
    for ep in range(start, a.epochs):
        net.train(); tot = n = cor = 0; nit = len(dl); te0 = time.time()
        for it, (x, y) in enumerate(dl):
            for o_, lr_ in zip(opts, opt.lr(ep, it, nit)):
                for g in o_.param_groups: g['lr'] = lr_
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(**amp):
                o = fwd(x)
                loss = F.cross_entropy(o.float(), y, label_smoothing=a.ls)
                aux = net.aux_loss()
                if aux is not None:
                    loss = loss + aux
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += loss.item() * len(y); n += len(y); cor += (o.argmax(1) == y).sum().item()
            if a.bench and it + 1 == a.bench:
                torch.mps.synchronize(); dt = time.time() - te0
                P(f'bench {a.bench} it {dt:.1f}s -> {dt / a.bench * nit / 60:.1f} min/epoch ({nit} it)'); raise SystemExit
        msg = f'ep {ep} loss {tot / n:.4f} train_acc {cor / n:.4f} lr {opt.lr(ep, nit - 1, nit)[0]:.4g} {time.time() - te0:.0f}s'
        if dlv is not None and ((ep + 1) % a.eval_every == 0 or ep >= a.epochs - 10):
            v, _, _ = evaluate(dlv); vhist.append((ep, v)); msg += f' val {v:.4f}'
            if (v, ep) > tuple(best_v):
                best_v = (v, ep); torch.save(net.state_dict(), os.path.join(out, 'bestval.pt'))
        P(msg)
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), ep=ep, best=best, hist=hist, vhist=vhist,
                        best_v=best_v, hours=prev_h + (time.time() - t0) / 3600), ck + '.tmp')
        os.replace(ck + '.tmp', ck)
    if a.select == 'val' and vhist:
        ep_v, v = max(vhist, key=lambda t: t[1])       # vhist entries are (epoch, val_acc)
        net.load_state_dict(torch.load(os.path.join(out, 'bestval.pt'), map_location=dev, weights_only=False))
        P(f'selected epoch {ep_v} (validation {v:.4f})')
    acc, L, Y = evaluate()
    np.save(os.path.join(out, 'logits.npy'), L.astype(np.float32)); np.save(os.path.join(out, 'labels.npy'), Y)
    torch.save(net.state_dict(), os.path.join(out, 'model.pt'))
    hours = prev_h + (time.time() - t0) / 3600
    json.dump(dict(final=acc, best=best, hist=hist, vhist=vhist, params=nparam, hours=hours, args=vars(a)),
              open(os.path.join(out, 'final.json'), 'w'))
    if os.path.exists(ck):
        os.remove(ck)
    P(f'FINAL {acc:.4f} best {best:.4f} {hours:.2f}h')
