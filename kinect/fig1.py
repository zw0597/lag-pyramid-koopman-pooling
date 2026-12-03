import numpy as np, torch, matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from figstyle import *
import data
from robust import load_runner, perturb
from core import normalize_skeleton

X, y, sub, body, names, runs = data.load('msr')
r = load_runner('msr', 'pgcn+lkp', 'v2', 'seed0', body, len(names), {'heads': 4})
tei = np.where(~runs[0][2])[0]
cls = list(names).index([n for n in names if 'circle' in n.lower()][0]) if any('circle' in n.lower() for n in names) else 0
i = [k for k in tei if y[k] == cls][0]
s = normalize_skeleton(X[i], body)


@torch.no_grad()
def get(seq):
    Xb, M = r.batch([r.prep(seq, normalized=True)])
    h = r.net.enc(Xb, M); kp = r.net.head.kp
    K, val, z = kp.operators(h, M)                       # heads folded into batch: (H, L, d, d+1)
    H, L = K.shape[:2]
    e = K.view(1, H, L, -1).permute(0, 2, 1, 3).reshape(1, L, -1)
    G = kp.lagconv(e.transpose(1, 2)).transpose(1, 2)[0].numpy()
    return z.numpy(), K.numpy(), val[0].numpy(), G


Z, KK, val, G = get(s)
Z2, KK2, val2, G2 = get(perturb(s, 'tempo', 2.0, None))
H = KK.shape[0]; K = KK[0]; d = K.shape[1]
z = np.concatenate([Z[m] for m in range(H)], 1)        # T, H*d
fig = plt.figure(figsize=(TW, 4.15))
FS = 6.8
# ---------------- (a) skeleton -> encoder -> latent   [top-left]
axs = fig.add_axes([0.0, 0.80, 0.47, 0.17]); axs.axis('off')
bones = body['bones']; T = len(s)
for n_, t in enumerate(np.linspace(0, T - 1, 5).astype(int)):
    P = s[t]; off = n_ * 1.25
    for a_, b_ in bones:
        axs.plot([P[a_, 0] + off, P[b_, 0] + off], [P[a_, 1], P[b_, 1]], color=INK, lw=0.7)
    axs.scatter(P[:, 0] + off, P[:, 1], s=1.5, color=C['ours'], zorder=3, lw=0)
    axs.text(off, -1.4, f'$t={t}$', ha='center', fontsize=6.3, color=GRAY)
axs.set_xlim(-0.8, 5.8); axs.set_ylim(-1.55, 1.3); axs.set_aspect('equal')
fig.text(0.0, 0.995, '(a)', fontsize=8, fontweight='bold', va='top')
fig.text(0.25, 0.995, f'MSR Action3D, "{names[cls]}", $T={T}$', ha='center', va='top', fontsize=FS)
axb = fig.add_axes([0.0, 0.715, 0.48, 0.06]); axb.axis('off')
axb.add_patch(FancyBboxPatch((0.02, 0.1), 0.96, 0.8, boxstyle='round,pad=0.02,rounding_size=0.15', fc='#EEF3F8', ec='#0072B2', lw=0.6))
axb.text(0.5, 0.5, 'encoder + $H$ heads: $\\mathbf{z}^{(m)}_t=\\mathrm{LN}(\\mathbf{W}^{(m)}_z\\mathbf{h}_t+\\mathbf{c}^{(m)}_z)$', ha='center', va='center', fontsize=FS)
axb.set_xlim(0, 1); axb.set_ylim(0, 1)
axz = fig.add_axes([0.09, 0.53, 0.37, 0.15])
im = axz.imshow(z.T, aspect='auto', cmap='RdBu_r', vmin=-2.5, vmax=2.5, interpolation='nearest')
axz.set_xlabel('frame $t$', labelpad=1)
axz.set_yticks([(m + 0.5) * d - 0.5 for m in range(H)]); axz.set_yticklabels([f'$m$={m + 1}' for m in range(H)], fontsize=6.3)
for m in range(1, H):
    axz.axhline(m * d - 0.5, color='white', lw=0.8)
axz.set_title('$H$=%d latent heads, $\\mathbf{z}^{(m)}_t\\in\\mathbb{R}^{%d}$' % (H, d), fontsize=FS)
for sp in axz.spines.values():
    sp.set_visible(True); sp.set_linewidth(0.4)

# ---------------- (b) operators on the lag pyramid   [top-right]
taus = r.net.head.kp.taus
pos = [(0.585, 0.73), (0.80, 0.73), (0.585, 0.53), (0.80, 0.53)]
vm = np.abs(K[[0, 2, 4, 6], :, :d]).max()
for (x0, y0), k in zip(pos, [0, 2, 4, 6]):
    ax = fig.add_axes([x0, y0, 0.15, 0.15])
    ax.imshow(K[k][:, :d], cmap='PuOr_r', vmin=-vm, vmax=vm, interpolation='nearest')
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.4)
    ax.set_title(f'$\\widehat{{\\mathbf{{M}}}}_{{\\tau={taus[k]:.0f}}}$', fontsize=7.5)
fig.text(0.53, 0.995, '(b)', fontsize=8, fontweight='bold', va='top')
fig.text(0.765, 0.995, 'closed-form affine Koopman operators\n(head $m$=1 shown; one set per head)', fontsize=FS, va='top', ha='center')

# ---------------- (c) lag-axis responses, tempo shift, max over lags   [bottom-left]
ax = fig.add_axes([0.1, 0.17, 0.36, 0.25])
ch = np.argsort(-np.abs(G[val > 0].max(0) - G[val > 0].min(0)))[:3]
cols = ['#D55E00', '#0072B2', '#009E73']
kk = np.arange(len(taus))
for c_, col in zip(ch, cols):
    gv = np.where(val > 0, G[:, c_], np.nan); g2 = np.where(val2 > 0, G2[:, c_], np.nan)
    ax.plot(kk, gv, '-o', color=col, ms=2.6, lw=0.9)
    ax.plot(kk, g2, '--s', color=col, ms=2.4, lw=0.8, mfc='white')
    km = np.nanargmax(gv); ax.annotate('', xy=(km, gv[km] + 0.02 * np.nanmax(np.abs(G))), xytext=(km, gv[km] + 0.25 * np.nanmax(np.abs(G))),
                                      arrowprops=dict(arrowstyle='->', lw=0.6, color=col))
ax.set_xticks(kk); ax.set_xticklabels([f'{t:.1f}' if t % 1 else f'{t:.0f}' for t in taus], fontsize=6.3)
ax.set_xlabel('lag $\\tau_k=2^{k/2}$ (frames)', labelpad=1); ax.set_ylabel('$\\mathbf{g}_k$ (3 channels)', labelpad=1)
ax.text(0.5, -0.3, '$\\mathbf{r}=\\max_k\\mathbf{g}_k$ $\\rightarrow$ classifier: concat (light encoders)\nor zero-init residual branch (strong backbones)', transform=ax.transAxes, ha='center', va='top', fontsize=6.5,
        bbox=dict(boxstyle='round,pad=0.25', fc='#FBEFE6', ec=C['ours'], lw=0.5))
ax.plot([], [], 'k-o', ms=2.4, lw=0.9, label='original, $\\rho=1$'); ax.plot([], [], 'k--s', ms=2.4, mfc='white', lw=0.8, label='$2\\times$ faster, $\\rho=2$')
ax.legend(loc='lower center', bbox_to_anchor=(0.45, 1.0), ncol=2, fontsize=6.5, handlelength=2.0, columnspacing=0.6, handletextpad=0.4)
fig.text(0.0, 0.47, '(c)', fontsize=8, fontweight='bold', va='top')

# ---------------- (d) semigroup consistency   [bottom-right]
k = 1
A1, b1 = K[k][:, :d], K[k][:, d:]
comp = A1 @ A1; tgt = K[k + 2][:, :d]
vm2 = max(np.abs(comp).max(), np.abs(tgt).max())
for j, (M_, ttl) in enumerate([(tgt, f'$\\widehat{{\\mathbf{{M}}}}_{{{2 * taus[k]:.1f}}}$'),
                                (comp, f'$\\approx\\widehat{{\\mathbf{{M}}}}_{{{taus[k]:.1f}}}^{{\\,2}}$')]):
    ax = fig.add_axes([0.585 + 0.215 * j, 0.22, 0.15, 0.15])
    ax.imshow(M_, cmap='PuOr_r', vmin=-vm2, vmax=vm2, interpolation='nearest'); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.4)
    ax.set_title(ttl, fontsize=7.5)
err = np.linalg.norm(K[k + 2] - np.concatenate([comp, A1 @ b1 + b1], 1)) / np.linalg.norm(K[k + 2])
fig.text(0.765, 0.19, 'semigroup law $\\widehat{\\mathbf{K}}_{2\\tau}\\approx\\widehat{\\mathbf{K}}_{\\tau}\\circ\\widehat{\\mathbf{K}}_{\\tau}$, '
         f'rel. error {err:.2f}\n(optional prior $\\mathcal{{L}}_{{\\mathrm{{sg}}}}$; diagnostic, $\\beta$=0 default)', ha='center', va='top', fontsize=6.5)
fig.text(0.56, 0.47, '(d)', fontsize=8, fontweight='bold', va='top')
# arrows between panels: (a)->(b), (b)->(c), (c)->(d)
fig.add_artist(FancyArrowPatch((0.475, 0.70), (0.565, 0.70), transform=fig.transFigure, arrowstyle='-|>', mutation_scale=7, lw=0.7, color=INK))
fig.add_artist(FancyArrowPatch((0.66, 0.51), (0.47, 0.44), transform=fig.transFigure, arrowstyle='-|>', mutation_scale=7, lw=0.7, color=INK, connectionstyle='arc3,rad=0.0'))
fig.add_artist(FancyArrowPatch((0.475, 0.30), (0.565, 0.30), transform=fig.transFigure, arrowstyle='-|>', mutation_scale=7, lw=0.7, color=INK))
save(fig, 'fig1_framework')
print('cls', names[cls], 'err', err)
