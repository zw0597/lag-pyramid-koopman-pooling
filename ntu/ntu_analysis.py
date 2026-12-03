"""Per-class, reversal-pair and sequence-length analysis of NTU-60 X-Sub predictions (saved last-epoch logits)."""
import json, numpy as np, os
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs')
NAMES = ["drink water","eat meal","brush teeth","brush hair","drop","pick up","throw","sit down","stand up","clapping","reading","writing",
 "tear up paper","wear jacket","take off jacket","wear a shoe","take off a shoe","wear glasses","take off glasses","put on a hat","take off a hat",
 "cheer up","hand waving","kicking something","reach into pocket","hopping","jump up","phone call","play with phone","typing","pointing","selfie",
 "check time","rub hands","nod head/bow","shake head","wipe face","salute","palms together","cross hands","sneeze/cough","staggering","falling",
 "touch head","touch chest","touch back","touch neck","nausea","use a fan","punch/slap","kick person","push person","pat on back","point at person",
 "hugging","giving object","touch pocket","handshaking","walk towards","walk apart"]
PAIRS = [(4, 5), (7, 8), (13, 14), (15, 16), (17, 18), (19, 20), (58, 59)]
RUNS = {'CTR-GCN': ['main/ntu60_xsub_j_gap_s1'], 'CTR-GCN+LKP': ['mainv5/ntu60_xsub_j_mkp_s1'],
        'S-GAP': ['spatial/ntu60_xsub_j_gap_tk1_s1', 'spatial/ntu60_xsub_j_gap_tk1_s2'], 'S-GAP-MLP': ['spatial/ntu60_xsub_j_gapmlp_tk1_s1'],
        'S-LKP': ['spatial/ntu60_xsub_j_mkp_tk1_s1', 'spatial/ntu60_xsub_j_mkp_tk1_s2']}
meta = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'ntu', 'ntu60_idx.npz'))
idx = meta['xsub_val']; lens = (meta['off'][idx + 1] - meta['off'][idx]).astype(int)
out = {'names': NAMES, 'pairs': PAIRS}
for name, rs in RUNS.items():
    pc, conf, acc, lenacc = [], [], [], []
    for r in rs:
        L = np.load(f'{R}/{r}/logits.npy'); y = np.load(f'{R}/{r}/labels.npy'); p = L.argmax(1); assert len(y) == len(idx)
        acc.append((p == y).mean())
        pc.append([float((p[y == c] == c).mean()) for c in range(60)])
        conf.append([float(((p[y == a] == b).sum() + (p[y == b] == a).sum()) / ((y == a).sum() + (y == b).sum())) for a, b in PAIRS])
        q = np.quantile(lens, [.25, .5, .75]); b = np.digitize(lens, q)            # half-open bins [q_i, q_{i+1})
        lenacc.append([float((p[b == i] == y[b == i]).mean()) for i in range(4)])
    out[name] = dict(acc=float(np.mean(acc)), per_class=np.mean(pc, 0).tolist(), pair_conf=np.mean(conf, 0).tolist(), len_acc=np.mean(lenacc, 0).tolist())
q = np.quantile(lens, [.25, .5, .75]); b = np.digitize(lens, q)
out['len_bins'] = [[int(lens[b == i].min()), int(lens[b == i].max()), int((b == i).sum())] for i in range(4)]
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'analysis', 'ntu_analysis.json'), 'w'), indent=1)
d = np.array(out['S-LKP']['per_class']) - np.array(out['S-GAP']['per_class'])
o = np.argsort(-d)
print('acc', {k: round(100 * out[k]['acc'], 2) for k in RUNS})
print('top gains', [(NAMES[i], round(100 * d[i], 1)) for i in o[:10]])
print('top losses', [(NAMES[i], round(100 * d[i], 1)) for i in o[-6:]])
print('classes improved', int((d > 0).sum()), 'worse', int((d < 0).sum()))
for k in RUNS: print(k, 'pair confusion %', [round(100 * x, 1) for x in out[k]['pair_conf']], 'mean', round(100 * np.mean(out[k]['pair_conf']), 2))
print('len bins', out['len_bins']); [print(k, [round(100 * x, 1) for x in out[k]['len_acc']]) for k in RUNS]
