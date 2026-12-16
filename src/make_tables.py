"""Writes the two generated LaTeX tables from saved result files."""
from pathlib import Path
import pandas as pd

from paths import *
T = OUTPUTS / 'tables'; T.mkdir(exist_ok=True)
lab = {'sentiment category': 'sentiment (7)', 'intention detection': 'intention', 'offensiveness detection': 'offensiveness',
       'metaphor occurrence': 'metaphor', 'emotion': 'emotion (6)', 'sentiment': 'sentiment (3)', 'overall': 'overall sentiment',
       'humour': 'humour', 'sarcastic': 'sarcasm', 'offensive': 'offensiveness', 'motivational': 'motivational'}

a = pd.read_csv(recorded('order_audit.csv'))
lines, last = [], None
for _, r in a.iterrows():
    if last is not None and r.dataset != last: lines.append(r'\addlinespace')
    name = r.dataset if r.dataset != last else ''
    last = r.dataset
    lines.append(f"{name} & {lab[r.label]} & {r.n:,} & {r.adjacent:.1f} & {r.adjacent_null_mean:.1f} & "
                 f"{r.order_prior_macro:.1f} & {r.permuted_macro:.1f} & {r.majority_macro:.1f} & "
                 f"{'yes' if r.leaking else 'no'} \\\\")
(T / 'order.tex').write_text('\n'.join(lines) + '\n\\bottomrule\n', encoding='utf-8')

f = recorded('met_block_gb18030.csv')
log = OUTPUTS / 'met_block_gb18030.log'
if f.exists() or log.exists():
    # Until the run has written its CSV, read the rows it has already printed to the log.
    import ast
    m = pd.read_csv(f) if f.exists() else pd.DataFrame(
        [ast.literal_eval(l) for l in log.read_text(encoding='utf-8').splitlines() if l.startswith("{'dataset'")])
    m['split'] = m.split.astype(str)
    model = {'order_prior': 'Order prior', 'clip_image': 'CLIP image', 'clip_image_text': 'CLIP img+text'}
    lines = []
    for ds in m.dataset.unique():
        for col in ('sentiment category', 'intention detection', 'metaphor occurrence'):
            first = True
            for k in ('order_prior', 'clip_image', 'clip_image_text'):
                d = m[(m.dataset == ds) & (m.label == col) & (m.model == k)].set_index('split')
                if len(d) < 4: continue
                v = [d.loc[s, 'macro'] for s in ('random', '25', '100', '500')]
                head = f"{ds.replace('MET-Meme ', '')[:2]} {lab[col].split(' (')[0]}" if first else ''
                first = False
                lines.append(f"{head} & {model[k]} & " + ' & '.join(f'{x:.1f}' for x in v) + f" & ${v[3] - v[0]:+.1f}$ \\\\")
            lines.append(r'\addlinespace')
    (T / 'met.tex').write_text('\n'.join(lines[:-1]) + '\n\\bottomrule\n', encoding='utf-8')
print('tables written')
