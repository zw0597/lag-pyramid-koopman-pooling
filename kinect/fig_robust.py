import json, numpy as np, matplotlib.pyplot as plt
from figstyle import *
DS = ['msr', 'florence', 'utk']
MODELS = [('pgcn+lkp', 'PGCN + LKP (ours)', C['ours'], '-', 'o'), ('pgcn+gap', 'PGCN + GAP', C['gap'], '-', 's'),
          ('pgcn+tf', 'PGCN + Transformer', C['tf'], '-', '^'), ('pgcn+attn', 'PGCN + Attention', C['attn'], '-', 'v'),
          ('stgcn', 'ST-GCN', '#999933', '--', 'h'), ('ctrgcn', 'CTR-GCN', C['cov'], '--', 'D'), ('lstm', 'LSTM', C['lstm'], '--', 'x'), ('sttr', 'ST-Transformer', C['sttr'], '--', 'P'),
          ('psgcn+lkp', 'PSGCN + LKP (ours)', C['ours'], ':', 'o'), ('psgcn+gap', 'PSGCN + GAP', C['gap'], ':', 's')]
PERT = [('tempo', [0.5, 0.71, 1.0, 1.41, 2.0], 'tempo factor $\\rho$', True), ('warp', [0.0, 0.25, 0.5, 0.75], 'warp strength $\\omega$', False),
        ('drop', [0.0, 0.1, 0.2, 0.3, 0.4, 0.5], 'frame-drop rate', False), ('noise', [0.0, 0.02, 0.05, 0.1], 'joint noise $\\sigma_n$', False),
        ('partial', [0.4, 0.6, 0.8, 1.0], 'observed fraction', False)]


RB = {}
for tag in ('repro', 'v2'):
    for ds in DS:
        RB[(tag, ds)] = json.load(open(f'results/robust_{tag}_{ds}.json'))


def curve(m, kind, vals):
    """mean over datasets of the mean over runs; LKP models are the v2 configuration (H=4, concat, beta=0)."""
    tag = 'v2' if m.endswith('lkp') else 'repro'
    out = []
    for v in vals:
        per = []
        for ds in DS:
            R = RB[(tag, ds)]
            rs = [R[k][f'{kind}|{v}'] for k in R if k.split('|')[0] == m]
            if rs:
                per.append(100 * np.mean(rs))
        out.append(np.mean(per) if len(per) == len(DS) else np.nan)
    return np.array(out)


fig, axs = plt.subplots(2, 3, figsize=(TW, 3.55), gridspec_kw=dict(wspace=0.42, hspace=0.55))
axs = axs.ravel()
for j, (ax, (kind, vals, xl, logx)) in enumerate(zip(axs, PERT)):
    for m, lab, c, ls, mk in MODELS:
        y = curve(m, kind, vals)
        ax.plot(vals, y, ls=ls, marker=mk, color=c, ms=2.6, lw=1.3 if 'lkp' in m else 0.8, label=lab, zorder=5 if 'lkp' in m else 3,
                mfc='white' if m.startswith('psgcn') else c, mew=0.7)
    if logx:
        ax.set_xscale('log', base=2); ax.set_xticks(vals); ax.set_xticklabels(['1/2', '', '1', '', '2']); ax.minorticks_off()
    else:
        ax.set_xticks(vals); ax.set_xticklabels([f'{v:g}' for v in vals])
        if kind == 'drop':
            ax.set_xticklabels(['0', '', '0.2', '', '0.4', ''])
    ax.set_xlabel(xl, labelpad=1)
    if j % 3 == 0:
        ax.set_ylabel('mean accuracy (%)')
    panel(ax, '(' + 'abcde'[j] + ')', x=-0.34, y=1.02)
axs[5].axis('off')
h, l = axs[0].get_legend_handles_labels()
axs[5].legend(h, l, loc='center', ncol=1, fontsize=6.5, handlelength=2.6, labelspacing=0.35, borderaxespad=0)
save(fig, 'fig3_robust')
