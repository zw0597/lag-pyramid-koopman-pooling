"""Statistics of the time-reversal probe (reverse_eval.py) -> analysis/reverse_stats.json"""
import json, os, numpy as np

H = os.path.dirname(os.path.abspath(__file__))
PAIRS = [(4, 5), (7, 8), (13, 14), (15, 16), (17, 18), (19, 20), (58, 59)]   # NTU-60 time-reversal pairs (0-based)
PARTNER = {a: b for a, b in PAIRS} | {b: a for a, b in PAIRS}
MODELS = {'CTR-GCN-S + GAP': ['spatial/ntu60_xsub_j_gap_tk1_s1', 'spatial/ntu60_xsub_j_gap_tk1_s2'],
          'CTR-GCN-S + GAP-MLP': ['spatial/ntu60_xsub_j_gapmlp_tk1_s1'],
          'CTR-GCN-S + Transformer': ['spatial/ntu60_xsub_j_tf_tk1_s1'],
          'CTR-GCN-S + TPP': ['spatial/ntu60_xsub_j_tpp_tk1_s1'],
          'CTR-GCN-S + LKP': ['spatial/ntu60_xsub_j_mkp_tk1_s1', 'spatial/ntu60_xsub_j_mkp_tk1_s2'],
          'CTR-GCN (GAP)': ['main/ntu60_xsub_j_gap_s1'], 'CTR-GCN + LKP': ['mainv5/ntu60_xsub_j_mkp_s1']}
import glob as _glob, os as _os
# tuned runs (tune_tf.sh): every finished *_adamw_<name> run is appended, labelled by its directory suffix
for _d in sorted(_glob.glob(os.path.join(H, 'runs', 'spatial', 'ntu60_xsub_j_*_tk1_s1_adamw_*'))):
    if os.path.exists(os.path.join(_d, 'reverse.npz')):
        _b = os.path.basename(_d); _h, _n = _b.split('_j_')[1].split('_tk1_s1_adamw_')
        MODELS[f'CTR-GCN-S + {_h} (AdamW {_n})'] = ['spatial/' + _b]
# frozen per-frame feature runs (frozen_reverse.py): runs/frozen/ntu60_xsub_hr2d_<head>_s<seed>
for _d in sorted(_glob.glob(os.path.join(H, 'runs', 'frozen', 'ntu60_xsub_hr2d_*_s1')) + _glob.glob(os.path.join(H, 'runs', 'frozen', 'ntu60_xsub_hr2d_*_s1_adamw_*'))):
    if os.path.exists(os.path.join(_d, 'reverse.npz')):
        _b = os.path.basename(_d); _h = _b.split('_hr2d_')[1].split('_s1')[0]
        _n = {'gap': 'GAP', 'gapmlp': 'GAP-MLP', 'tf': 'Transformer', 'tpp': 'TPP', 'mkp': 'LKP'}.get(_h, _h)
        if '_adamw_' in _b: _n += ' (AdamW head 1e-3)'
        MODELS[f'frozen + {_n}'] = ['frozen/' + _b]
out = {}
for name, runs in MODELS.items():
    rs = []
    for r in runs:
        d = os.path.join(H, 'runs', r)
        if not os.path.exists(os.path.join(d, 'reverse.npz')):
            continue
        z = np.load(os.path.join(d, 'reverse.npz')); y = z['labels']; pr = z['logits'].argmax(1)
        pf = np.load(os.path.join(d, 'logits.npy')).argmax(1)
        inpair = np.isin(y, list(PARTNER))
        partner = np.array([PARTNER.get(int(c), -1) for c in y])
        rs.append(dict(agreement=float(np.mean(pr == pf) * 100),
                       partner=float(np.mean(pr[inpair] == partner[inpair]) * 100),      # reversed -> partner class
                       same=float(np.mean(pr[inpair] == y[inpair]) * 100),               # reversed -> original class
                       fwd_acc_pairs=float(np.mean(pf[inpair] == y[inpair]) * 100), n_pairs=int(inpair.sum())))
    if rs:
        out[name] = {k: float(np.mean([x[k] for x in rs])) for k in rs[0]} | dict(runs=len(rs), per_run=rs)
        o = out[name]
        print(f"{name:26s} runs {len(rs)}  agreement {o['agreement']:.1f}%  reversed->partner {o['partner']:.1f}%  "
              f"reversed->same {o['same']:.1f}%  (forward acc on pair classes {o['fwd_acc_pairs']:.1f}%)")
json.dump(out, open(os.path.join(H, 'analysis', 'reverse_stats.json'), 'w'), indent=1)
