import json, os, numpy as np, matplotlib.pyplot as plt
from figstyle import *
A = json.load(open('../analysis/ntu_analysis.json')); N = A['names']; PAIRS = A['pairs']
fig = plt.figure(figsize=(TW, 5.6))
# (a) per-class change, spatial-only CTR-GCN: LKP - GAP, sorted, two columns of 30 classes
d = 100 * (np.array(A['S-LKP']['per_class']) - np.array(A['S-GAP']['per_class'])); o = np.argsort(-d)
inpair = {c for p in PAIRS for c in p}
from matplotlib.patches import Patch
lo, hi = np.floor(d.min() / 5) * 5, np.ceil(d.max() / 5) * 5 + 5
for col in range(2):
    ax = fig.add_axes([0.27 + 0.5 * col, 0.45, 0.22, 0.46])
    oc = o[30 * col:30 * (col + 1)]; yy = np.arange(len(oc))
    ax.barh(yy, d[oc], color=[C['ours'] if c in inpair else '#9AA5B1' for c in oc], height=0.75)
    ax.axvline(0, color=INK, lw=0.5)
    ax.set_yticks(yy); ax.set_yticklabels([N[c] for c in oc], fontsize=6.3); ax.invert_yaxis()
    ax.tick_params(axis='y', length=0, pad=2); ax.set_ylim(29.6, -0.6); ax.set_xlim(lo, hi)
    ax.set_xlabel('accuracy change (points)', labelpad=1)
fig.text(0.0, 0.985, '(a)', fontsize=8, fontweight='bold', va='top'); fig.text(0.53, 0.985, f'{int((d > 0).sum())} classes improved, {int((d < 0).sum())} worse; mean +{np.mean(d):.2f} points', ha='center', va='top', fontsize=6.8)
fig.legend(handles=[Patch(fc=C['ours']), Patch(fc='#9AA5B1')], labels=['member of a time-reversal pair', 'other class'], loc='upper center', ncol=2, fontsize=6.8, bbox_to_anchor=(0.53, 0.965))
# (b) reversal-pair confusion
ax = fig.add_axes([0.1, 0.06, 0.5, 0.22])
models = [('S-GAP', 'CTR-GCN-S + GAP', '#9AA5B1'), ('S-GAP-MLP', 'CTR-GCN-S + GAP-MLP', '#5B6B7B'), ('S-LKP', 'CTR-GCN-S + LKP', C['ours']), ('CTR-GCN', 'CTR-GCN (full)', '#0072B2')]
lab = [f'{N[a].replace("take off ", "")}' for a, b in PAIRS]
lab = ['drop/pick up', 'sit/stand', 'jacket', 'shoe', 'glasses', 'hat', 'walk to/apart']
w = 0.2; x = np.arange(len(PAIRS))
for i, (k, nm, c) in enumerate(models):
    v = 100 * np.array(A[k]['pair_conf']); ax.bar(x + (i - 1.5) * w, v, w, color=c, label=f'{nm} (mean {v.mean():.1f}%)')
ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=6.5, rotation=35, ha='right', rotation_mode='anchor'); ax.set_ylabel('within-pair confusion (%)', labelpad=1)
fig.legend(*ax.get_legend_handles_labels(), fontsize=6.5, loc='lower center', bbox_to_anchor=(0.53, 0.285), ncol=2, columnspacing=1.0, handlelength=1.2)
ax.text(0.07, 0.98, '(b)', transform=ax.transAxes, fontsize=8, fontweight='bold', va='top')
# (c) accuracy vs sequence length quartile
ax = fig.add_axes([0.74, 0.06, 0.25, 0.22])
xl = [f'{lo}-{hi}' for lo, hi, n in A['len_bins']]
for k, nm, c in models:
    ax.plot(range(4), 100 * np.array(A[k]['len_acc']), '-o', color=c, ms=2.8, lw=1.1 if k == 'S-LKP' else 0.8)
ax.set_xticks(range(4)); ax.set_xticklabels(xl, fontsize=6.3, rotation=35, ha='right', rotation_mode='anchor'); ax.set_xlabel('length quartile (frames)', labelpad=1); ax.set_ylabel('accuracy (%)', labelpad=1)
ax.text(0.97, 0.98, '(c)', transform=ax.transAxes, fontsize=8, fontweight='bold', va='top', ha='right')
save(fig, 'fig5_ntu')

# training curves
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'ntu', 'runs')
runs = [('main/ntu60_xsub_j_gap_s1', 'CTR-GCN (full)', '#0072B2', '-'), ('mainv5/ntu60_xsub_j_mkp_s1', 'CTR-GCN + LKP', C['ours'], '--'),
        ('spatial/ntu60_xsub_j_gap_tk1_s1', 'CTR-GCN-S + GAP', '#9AA5B1', '-'), ('spatial/ntu60_xsub_j_gapmlp_tk1_s1', 'CTR-GCN-S + GAP-MLP', '#5B6B7B', ':'),
        ('spatial/ntu60_xsub_j_mkp_tk1_s1', 'CTR-GCN-S + LKP', C['ours'], '-')]
fig, axs = plt.subplots(1, 2, figsize=(TW, 2.2), gridspec_kw=dict(wspace=0.3))
for r, nm, c, ls in runs:
    h = np.array(json.load(open(f'{R}/{r}/final.json'))['hist'])
    for ax in axs:
        ax.plot(h[:, 0] + 1, 100 * h[:, 1], ls=ls, color=c, marker='o', ms=2, lw=1.0, label=nm)
for e in (35, 55):
    for ax in axs: ax.axvline(e, color=GRAY, lw=0.5, ls=':')
axs[0].set_xlabel('epoch'); axs[0].set_ylabel('test accuracy (%)'); axs[0].set_ylim(55, 92)
axs[1].set_xlim(54, 66); axs[1].set_xticks([55, 58, 61, 64]); axs[1].set_ylim(82.5, 90); axs[1].set_xlabel('epoch (after last decay)')
h_, l_ = axs[0].get_legend_handles_labels(); fig.legend(h_, l_, fontsize=6.5, loc='lower center', bbox_to_anchor=(0.5, 0.97), ncol=3, columnspacing=0.8, handlelength=2.0); panel(axs[0], '(a)', x=-0.22); panel(axs[1], '(b)', x=-0.22)
save(fig, 'fig6_curves')
