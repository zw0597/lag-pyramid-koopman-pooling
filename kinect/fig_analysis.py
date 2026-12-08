import json, numpy as np, matplotlib.pyplot as plt
from figstyle import *
E = json.load(open('results/equiv_msr_seed0.json'))
SP = np.load('results/spec_msr_v2_seed0.npy', allow_pickle=True).item()
fig, axs = plt.subplots(2, 2, figsize=(TW, 4.0), gridspec_kw=dict(wspace=0.45, hspace=0.62)); axs = axs.ravel()
# (a) cosine similarity between operators of the 2x faster sequence (rows) and of the original (cols)
ax = axs[0]; Cm = np.array(E['v2']['2']['cos'])
im = ax.imshow(Cm, cmap='viridis', vmin=Cm.min(), vmax=Cm.max(), origin='upper')
ax.plot(np.arange(2, 8), np.arange(6), color='white', lw=0.8, ls='--')
am = Cm.argmax(1); ax.scatter(am, np.arange(8), s=7, marker='o', facecolor='none', edgecolor='red', lw=0.7, zorder=5)
ax.set_xlabel('lag index $k^{\\prime}$ (original)', labelpad=1); ax.set_ylabel('lag index $k$ ($\\rho=2$)', labelpad=1)
ax.set_xticks(range(8)); ax.set_yticks(range(8)); 
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=6.5); cb.outline.set_linewidth(0.4)
ax.text(3.7, 1.55, '$k^{\\prime}=k+2$', color='white', fontsize=6.8, rotation=-38)
panel(ax, '(a)', x=-0.35)
# (b) relative operator error: matched shifted lag vs same lag
ax = axs[1]; ms = ['-2', '-1', '1', '2']; x = np.arange(4); w = 0.2
for i, (tag, nm, c) in enumerate([('v2', 'LKP', C['ours']), ('v2sg', '$+\\mathcal{L}_{\\mathrm{sg}}$', '#E69F00')]):
    if tag not in E:
        continue
    ax.bar(x + (2 * i - 1.5) * w, [E[tag][m]['shift'] for m in ms], w, color=c, label=f'{nm}, shifted $k^{{\\prime}}=k+\\ell$')
    ax.bar(x + (2 * i - 0.5) * w, [E[tag][m]['same'] for m in ms], w, color=c, alpha=0.35, label=f'{nm}, same $k^{{\\prime}}=k$')
ax.set_xticks(x); ax.set_xticklabels(['$2^{-1}$', '$2^{-1/2}$', '$2^{1/2}$', '$2$']); ax.set_xlabel('tempo factor $\\rho=2^{\\ell/2}$', labelpad=1)
ax.set_ylabel('median rel. error', labelpad=1)
ax.set_ylim(0, 1.05); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8]); ax.legend(fontsize=6.3, loc='upper left', bbox_to_anchor=(0.0, 1.04), ncol=2, columnspacing=0.6, handlelength=1.2, handletextpad=0.3)
panel(ax, '(b)', x=-0.3, y=1.04)
# (c) eigenvalues of M_tau
ax = axs[2]; th = np.linspace(0, 2 * np.pi, 200); ax.plot(np.cos(th), np.sin(th), color=GRAY, lw=0.5, ls=':')
for k, c, lab in [('0', '#0072B2', '$\\tau=1$'), ('2', '#009E73', '$\\tau=2$'), ('4', C['ours'], '$\\tau=4$')]:
    ev = np.concatenate([np.array(v) for v in SP['spec'][k] if v is not None])
    ax.scatter(ev.real, ev.imag, s=0.6, color=c, alpha=0.25, lw=0, rasterized=True)
    ax.scatter([], [], s=6, color=c, label=lab)
ax.set_aspect('equal'); ax.set_xlim(-1.25, 1.35); ax.set_ylim(-1.25, 1.25)
ax.set_xlabel('Re $\\nu(\\widehat{\\mathbf{M}}_\\tau)$', labelpad=1); ax.set_ylabel('Im $\\nu$', labelpad=1)
ax.legend(fontsize=6.5, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, handletextpad=0.05, columnspacing=0.5)
panel(ax, '(c)', x=-0.35)
# (d) semigroup residuals
ax = axs[3]
data = [E[t]['semigroup_all'] for t in ['v2', 'v2sg'] if t in E]
bp = ax.boxplot(data, widths=0.5, showfliers=False, patch_artist=True, medianprops=dict(color=INK, lw=0.8))
for p_, c in zip(bp['boxes'], [C['ours'], '#E69F00']):
    p_.set_facecolor(c); p_.set_alpha(0.6); p_.set_linewidth(0.5)
for el in ['whiskers', 'caps']:
    for l_ in bp[el]:
        l_.set_linewidth(0.5)
ax.set_xticks([1, 2][:len(data)]); ax.set_xticklabels(['LKP', 'with $\\mathcal{L}_{\\mathrm{sg}}$'][:len(data)])
ax.set_ylabel('$\\|\\widehat{\\mathbf{K}}_{2\\tau}-\\widehat{\\mathbf{K}}_{\\tau}\\circ\\widehat{\\mathbf{K}}_{\\tau}\\|_F/\\|\\widehat{\\mathbf{K}}_{2\\tau}\\|_F$', fontsize=7, labelpad=1)
panel(ax, '(d)', x=-0.4)
save(fig, 'fig4_analysis')
