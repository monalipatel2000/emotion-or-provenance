"""Figures for the paper. Reads only saved result files and label/order columns."""
import json, re, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from paths import *
FIG = OUTPUTS / 'figures'; FIG.mkdir(exist_ok=True)
PAL = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6']
INK, MUTED, GRID = '#1f1f1e', '#6b6a63', '#e4e3dd'
plt.rcParams.update({'font.size': 8, 'font.family': 'DejaVu Sans', 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': .6, 'axes.axisbelow': True,
                     'legend.frameon': False, 'pdf.fonttype': 42})
num = lambda s: int(re.search(r'(\d+)', s).group(1))

# Figure 1: labels laid out in file order.
man = pd.read_csv(MANIFEST)
tr = man[man.new_split == 'train'].copy(); tr['o'] = tr.image.map(num); tr = tr.sort_values('o')
mood_names = ['anger', 'disgust', 'fear', 'joy', 'sadness', 'surprise']
with zipfile.ZipFile(MET_ZIP) as z:
    met = pd.read_csv(z.open('label_E.csv'), encoding='utf-8', encoding_errors='replace')
met = met.rename(columns={met.columns[0]: 'file'}); met['o'] = met.file.map(num); met = met.sort_values('o')
met_y = met['sentiment category'].str.extract(r'(\d)')[0].astype(int).values - 1
met_names = ['happiness', 'love', 'anger', 'sorrow', 'fear', 'hate', 'surprise']
m3 = pd.read_csv(MEMOTION3).sort_values('image_id')
m3_names = ['very_negative', 'negative', 'neutral', 'positive', 'very_positive']
m3_y = m3.overall.map({n: i for i, n in enumerate(m3_names)}).values
fig, axes = plt.subplots(3, 1, figsize=(7.1, 3.9), gridspec_kw={'hspace': 1.75})
for ax, y, names, title in ((axes[0], tr.target.values, mood_names, 'MOOD, six emotions (7,000 training items)'),
                            (axes[1], met_y, met_names, 'MET-Meme English, seven sentiment categories (3,994 items)'),
                            (axes[2], m3_y, m3_names, 'Memotion 3, overall sentiment (7,000 training items)')):
    ax.imshow(y[None, :], aspect='auto', cmap=ListedColormap(PAL[:len(names)]), vmin=-.5, vmax=len(names) - .5,
              interpolation='nearest', extent=(0, len(y), 0, 1))
    ax.set_yticks([]); ax.grid(False); ax.set_title(title, fontsize=8, loc='left', color=INK, pad=3)
    for s in ax.spines.values(): s.set_visible(False)
    ax.legend(handles=[Patch(color=PAL[i], label=n.replace('_', ' ')) for i, n in enumerate(names)], ncol=len(names),
              loc='upper center', bbox_to_anchor=(.5, -.38), fontsize=6.5, handlelength=1, columnspacing=1.1, handletextpad=.4)
axes[2].set_xlabel('Position in released file order', labelpad=14)
fig.savefig(FIG / 'fig1_order_strips.pdf', bbox_inches='tight'); fig.savefig(FIG / 'fig1_order_strips.png', dpi=200, bbox_inches='tight')
plt.close(fig)

# Figure 2: order-prior macro-F1 against the permuted-label version.
a = pd.read_csv(recorded('order_audit.csv'))
short = {'MOOD': 'MOOD', 'MET-Meme English': 'MET-En', 'MET-Meme Chinese': 'MET-Zh', 'Memotion 3': 'Memotion 3'}
lab = {'sentiment category': 'sentiment', 'intention detection': 'intention', 'offensiveness detection': 'offensive',
       'metaphor occurrence': 'metaphor'}
a['name'] = a.dataset.map(short) + ': ' + a.label.map(lambda s: lab.get(s, s))
a = a.iloc[::-1].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(3.4, 3.5))
yy = np.arange(len(a))
ax.barh(yy + .19, a.order_prior_macro, height=.34, color=PAL[0], label='Order prior')
ax.barh(yy - .19, a.permuted_macro, height=.34, color='#b9b8b0', label='Labels permuted over order')
for i, r in a.iterrows(): ax.text(r.order_prior_macro + 1, i + .19, f'{r.order_prior_macro:.1f}', va='center', fontsize=6.5, color=INK)
ax.set_yticks(yy); ax.set_yticklabels(a.name, fontsize=7, color=INK); ax.set_xlim(0, 112); ax.set_xlabel('Macro-F1 (%)')
ax.grid(axis='y', visible=False); ax.legend(loc='lower right', fontsize=6.5)
fig.savefig(FIG / 'fig2_order_prior.pdf', bbox_inches='tight'); fig.savefig(FIG / 'fig2_order_prior.png', dpi=200, bbox_inches='tight')
plt.close(fig)

# Figure 3: leave-block-out curves on MOOD.
b = pd.read_csv(recorded('leave_block_out.csv'))
fig, ax = plt.subplots(figsize=(3.4, 2.4))
for i, (k, name) in enumerate((('clip_image', 'CLIP image'), ('clip_text', 'CLIP OCR text'), ('id', 'File number only'))):
    d = b[b.model == k]
    ax.plot(d.block, d.macro, marker='o', ms=4, lw=2, color=PAL[i])
    ax.text(d.block.iloc[-1] * 1.12, d.macro.iloc[-1], name, color=INK, fontsize=7, va='center')
ax.set_xscale('log'); ax.set_xticks([25, 50, 100, 200, 500, 1000]); ax.set_xticklabels(['25', '50', '100', '200', '500', '1000'])
ax.minorticks_off(); ax.set_xlim(20, 4200); ax.set_ylim(0, 85)
ax.set_xlabel('Held-out block width (consecutive file numbers)'); ax.set_ylabel('Macro-F1 (%)')
fig.savefig(FIG / 'fig3_block_curve.pdf', bbox_inches='tight'); fig.savefig(FIG / 'fig3_block_curve.png', dpi=200, bbox_inches='tight')
plt.close(fig)

# Figure 4: decomposition of the unseen-date drop.
r = json.loads(recorded('date_shift_results.json').read_text())['arms']
al = json.loads(recorded('alfred_date_benchmark_results.json').read_text())
fig, ax = plt.subplots(figsize=(3.4, 2.3))
vals = [r['ord_erm']['macro'], r['matched_control']['macro'], r['lodo_erm']['macro']]
names = ['Ordinary\nfolds', 'Date seen,\nlabel mix and size\nmatched', 'Unseen\ndate']
ax.bar([0, 1, 2], vals, width=.55, color=PAL[0])
for i, v in enumerate(vals): ax.text(i, v + 1, f'{v:.1f}', ha='center', fontsize=7, color=INK)
ax.plot([0, 2], [al['ordinary_folds']['mean_macro'], al['unseen_date']['mean_macro']], marker='s', ms=5, lw=0, color=PAL[1])
for x, v in ((0, al['ordinary_folds']['mean_macro']), (2, al['unseen_date']['mean_macro'])):
    ax.text(x + .33, v, f'{v:.1f}', va='center', fontsize=7, color=INK)
ax.set_xticks([0, 1, 2]); ax.set_xticklabels(names, fontsize=7, color=INK); ax.set_ylim(0, 100); ax.set_ylabel('Macro-F1 (%)')
ax.grid(axis='x', visible=False)
ax.legend(handles=[Patch(color=PAL[0], label='Frozen CLIP head'),
                   plt.Line2D([], [], marker='s', lw=0, color=PAL[1], label='ALFRED (local)')], fontsize=6.5, loc='upper right')
fig.savefig(FIG / 'fig4_decomposition.pdf', bbox_inches='tight'); fig.savefig(FIG / 'fig4_decomposition.png', dpi=200, bbox_inches='tight')
plt.close(fig)
print('figures written')
