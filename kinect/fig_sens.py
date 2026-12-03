import glob, numpy as np, matplotlib.pyplot as plt
from figstyle import *
def acc(t, m='pgcn+lkp'):
    out = {}
    for d in ('msr', 'florence', 'utk'):
        v = [100 * (np.load(f)['P'].argmax(1) == np.load(f)['y']).mean() for f in sorted(glob.glob(f'results/{t}/{d}_{m}_*.npz'))]
        out[d] = (np.mean(v), np.std(v))
    return out
GAP = acc('dev_gap', 'pgcn+gap')
groups = [('ridge $\\lambda$', [('0.01', 'dab_lam001'), ('0.1', 'dab_lam01'), ('1', 'dev_h4sg0')]),
          ('lags $L$', [('1', 'dab_lag1'), ('4', 'dab_lag4'), ('8', 'dev_h4sg0')]),
          ('heads $H$ / dim. $d$', [('$H$=1', 'dab_h1'), ('$d$=8', 'dab_d8'), ('$H$=4,\n$d$=16', 'dev_h4sg0')]),
          ('pooling / fusion / $\\beta$', [('concat\nlags', 'dab_lagcat'), ('residual', 'dev_h4res'), ('$\\beta$=0.1', 'dev_h4det'), ('default', 'dev_h4sg0')])]
DS = [('msr', 'MSR Action3D', '#0072B2', 'o'), ('florence', 'Florence3D', '#009E73', 's'), ('utk', 'UTKinect', '#CC79A7', '^')]
fig, axs = plt.subplots(2, 2, figsize=(TW, 3.9), gridspec_kw=dict(wspace=0.3, hspace=0.55)); axs = axs.ravel()
for ax, (title, items) in zip(axs, groups):
    x = np.arange(len(items))
    for j, (d, nm, c, mk) in enumerate(DS):
        v = [acc(t)[d] for _, t in items]
        ax.errorbar(x + (j - 1) * 0.15, [a for a, s in v], yerr=[s for a, s in v], fmt=mk, color=c, ms=3, lw=0.7, capsize=1.5, label=nm)
        ax.axhline(GAP[d][0], color=c, lw=0.6, ls=':')
    mean = [np.mean([acc(t)[d][0] for d, *_ in DS]) for _, t in items]
    ax.plot(x, mean, 'k_', ms=10, mew=1.4, label='mean of 3 datasets')
    ax.set_xticks(x); ax.set_xticklabels([l for l, _ in items]); ax.set_title(title, fontsize=7.5); ax.set_xlim(-0.5, len(items) - 0.5)
    ax.set_ylim(80, 97)
axs[0].set_ylabel('validation accuracy (%)'); axs[2].set_ylabel('validation accuracy (%)')
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, 0.985), ncol=4, fontsize=6.8, columnspacing=1.0, handletextpad=0.3)
fig.text(0.5, -0.02, 'dotted lines: PGCN + GAP on the same validation splits', ha='center', fontsize=6.8, color=GRAY)
save(fig, 'fig7_sensitivity')
