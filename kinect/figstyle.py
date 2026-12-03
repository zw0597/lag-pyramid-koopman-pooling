import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import glob as _g
for f in sorted(set(_g.glob('/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-*.otf') +
                    _g.glob('/usr/local/texlive/*/texmf-dist/fonts/opentype/public/tex-gyre/texgyretermes-*.otf'))):
    try:
        fm.fontManager.addfont(f)
    except Exception:
        pass
mpl.rcParams.update({
    'font.family': 'serif', 'font.serif': ['TeX Gyre Termes', 'STIXGeneral', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 7.5, 'axes.labelsize': 7.5, 'axes.titlesize': 7.5,
    'xtick.labelsize': 6.8, 'ytick.labelsize': 6.8, 'legend.fontsize': 6.8, 'axes.linewidth': 0.6,
    'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'xtick.direction': 'in', 'ytick.direction': 'in', 'lines.linewidth': 1.0, 'lines.markersize': 3.2,
    'legend.frameon': False, 'axes.spines.top': False, 'axes.spines.right': False,
    'savefig.dpi': 600, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.titlepad': 3,
})
# colour-blind safe palette (Okabe-Ito order); ours is always vermilion
INK = '#222222'; GRAY = '#8C8C8C'; LIGHT = '#D9D9D9'
C = dict(ours='#D55E00', gap='#0072B2', gapgmp='#56B4E9', cov='#009E73', attn='#CC79A7', tf='#E69F00',
         lstm='#000000', gapmlp='#7F7F7F', stgcn='#0072B2', ctrgcn='#56B4E9', cnn='#999933', sttr='#882255')


def panel(ax, s, x=-0.16, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom', ha='left')


def save(fig, name):
    fig.savefig(f'figs/{name}.pdf', bbox_inches='tight', pad_inches=0.02)
    fig.savefig(f'figs/{name}.png', bbox_inches='tight', pad_inches=0.02, dpi=600)
    plt.close(fig)

TW = 4.49   # text width of the PR manuscript layout (11.4 cm), inches
