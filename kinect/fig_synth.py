import json, numpy as np, matplotlib.pyplot as plt
from figstyle import *
R = json.load(open('results/synth.json'))
rhos = [0.25, 0.35, 0.5, 0.71, 1.0, 1.41, 2.0, 2.83, 4.0]
sty = {'GAP': (C['gap'], 'o', '-'), 'Attention': (C['attn'], 'v', '-'), 'LSTM': (C['lstm'], 'D', '-'),
       'Transformer': (C['tf'], '^', '-'), 'LKP-concat': (C['cov'], 's', '--'),
       'LKP (no $\\mathcal{L}_{sg}$)': ('#56B4E9', 'P', ':'), 'LKP': ('#7F7F7F', 'x', ':'), 'LKP-v2': (C['ours'], 'o', '-')}
lab = {'LKP (no $\\mathcal{L}_{sg}$)': 'LKP, 1 head', 'LKP': 'LKP, 1 head, $\\beta$=0.1', 'LKP-concat': 'LKP, 1 head, concat over lags',
       'LKP-v2': 'LKP (ours, $H$=4)'}
fig = plt.figure(figsize=(TW, 3.35)); ax = [fig.add_axes([0.1, 0.57, 0.5, 0.40]), fig.add_axes([0.37, 0.07, 0.45, 0.35])]
a = ax[0]
a.axvspan(0.88, 1.13, color=LIGHT, alpha=0.6, lw=0)
a.text(1.0, 87, 'training\ntempo', ha='center', va='top', fontsize=6.5, color=GRAY, zorder=10, bbox=dict(fc='white', ec='none', pad=0.5))
for k, (c, mk, ls) in sty.items():
    M = np.array([[r[str(x)] for x in rhos] for r in R[k]]); m, s = 100 * M.mean(0), 100 * M.std(0)
    a.plot(rhos, m, ls=ls, marker=mk, color=c, ms=3, lw=1.3 if k == 'LKP-v2' else 0.9, label=lab.get(k, k), zorder=5 if k == 'LKP-v2' else 3)
    a.fill_between(rhos, m - s, m + s, color=c, alpha=0.12, lw=0)
E = np.array([[r['ext'][str(x)] for x in rhos] for r in R['LKP-v2']]) * 100
a.plot(rhos, E.mean(0) + 0.0, ls=(0, (1, 1)), marker='*', color='#7A1F00', ms=5, lw=1.1, mfc='white', mew=0.7, label='LKP (ours), $L$=12 lags at test only', zorder=8)
a.set_xscale('log', base=2); a.set_xticks(rhos); a.set_xticklabels(['1/4', '', '1/2', '', '1', '', '2', '', '4'])
a.set_xlabel('test tempo factor $\\rho$ (log scale)'); a.set_ylabel('accuracy (%)'); a.set_ylim(25, 103)
a.axhline(25, color=GRAY, lw=0.5, ls=':'); a.text(4.1, 26, 'chance', fontsize=6.5, color=GRAY, ha='right', va='bottom')
a.legend(loc='center left', bbox_to_anchor=(1.03, 0.5), ncol=1, fontsize=6.5, handlelength=2.3, labelspacing=0.4)
panel(a, '(a)', x=-0.17)
# (b) robustness summary: mean accuracy over rho<1 / rho>1
b = ax[1]
names = ['GAP', 'Attention', 'Transformer', 'LSTM', 'LKP-concat', 'LKP', 'LKP (no $\\mathcal{L}_{sg}$)', 'LKP-v2', 'ext']
sty['ext'] = ('#7A1F00', '*', ':'); lab['ext'] = 'LKP, $L$=12 at test'
G = lambda k: [r['ext'] for r in R['LKP-v2']] if k == 'ext' else R[k]
slow = [100 * np.mean([np.mean([r[str(x)] for x in rhos[:4]]) for r in G(k)]) for k in names]
fast = [100 * np.mean([np.mean([r[str(x)] for x in rhos[5:]]) for r in G(k)]) for k in names]
y = np.arange(len(names))
b.barh(y + 0.2, fast, 0.38, color=[sty[k][0] for k in names], alpha=0.95, label='faster ($\\rho>1$)')
b.barh(y - 0.2, slow, 0.38, color=[sty[k][0] for k in names], alpha=0.4, label='slower ($\\rho<1$)')
for yi, f_, s_ in zip(y, fast, slow):
    b.text(max(f_, s_) + 1.5, yi, f'{f_:.0f} / {s_:.0f}', va='center', fontsize=6.3)
b.set_yticks(y); b.set_yticklabels([lab.get(k, k).replace(', concat over lags', '-concat') for k in names], fontsize=6.8)
b.set_xlim(0, 128); b.set_xticks([0, 25, 50, 75, 100]); b.set_xlabel('mean accuracy (%)'); b.invert_yaxis()
from matplotlib.patches import Patch
b.legend(handles=[Patch(fc=GRAY, alpha=0.95), Patch(fc=GRAY, alpha=0.4)], labels=['faster, $\\rho>1$ (left number)', 'slower, $\\rho<1$ (right number)'], loc='lower center', bbox_to_anchor=(0.4, 1.0), ncol=2, fontsize=6.5, handlelength=1.2, columnspacing=0.8)
panel(b, '(b)', x=-0.72, y=1.08)
save(fig, 'fig2_synth')
