"""E1: collection-order audit across meme affect datasets. Uses labels and file order only."""
import hashlib, json, re, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

from paths import *
num = lambda s: int(re.search(r'(\d+)', s).group(1))
SEEDS, K, NPERM = (13, 29, 47), 15, 1000


def order_prior(tr_ord, tr_y, q_ord, ncls):
    """Majority label of up to K nearest training items on each side in order."""
    s = np.argsort(tr_ord, kind='stable'); o, lab = tr_ord[s], tr_y[s]
    out = np.zeros(len(q_ord), int)
    for n, v in enumerate(q_ord):
        c = np.searchsorted(o, v)
        out[n] = np.bincount(lab[max(0, c - K):c + K], minlength=ncls).argmax()
    return out


def audit(name, col, order, labels, groups):
    y = pd.Series(labels).astype('category').cat.codes.values
    ncls = int(y.max()) + 1
    g = pd.Series(groups).astype('category').cat.codes.values
    s = np.argsort(order, kind='stable'); ys = y[s]
    adj = float((ys[1:] == ys[:-1]).mean())
    rng = np.random.default_rng(13)
    null = np.array([(lambda p: (p[1:] == p[:-1]).mean())(rng.permutation(ys)) for _ in range(NPERM)])
    real, perm = [], []
    for seed in SEEDS:
        yp = np.random.default_rng(seed).permutation(y)
        pr, pp = np.zeros(len(y), int), np.zeros(len(y), int)
        for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(order, y, g):
            pr[b] = order_prior(order[a], y[a], order[b], ncls)
            pp[b] = order_prior(order[a], yp[a], order[b], ncls)
        real.append(100 * f1_score(y, pr, average='macro'))
        perm.append(100 * f1_score(yp, pp, average='macro'))
    maj = 100 * f1_score(y, np.full(len(y), np.bincount(y).argmax()), average='macro')
    gaps = [r - p for r, p in zip(real, perm)]
    row = dict(dataset=name, label=col, n=len(y), classes=ncls, adjacent=100 * adj,
               adjacent_null_mean=100 * null.mean(), adjacent_null_max=100 * null.max(),
               order_prior_macro=float(np.mean(real)), order_prior_sd=float(np.std(real, ddof=1)),
               permuted_macro=float(np.mean(perm)), majority_macro=maj, min_gap=float(min(gaps)),
               leaking=bool(adj > null.max() and min(gaps) >= 5))
    print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    return row



rows = []

man = pd.read_csv(MANIFEST)
tr = man[man.new_split == 'train'].reset_index(drop=True)
assert len(tr) == 7000
for col in ('emotion', 'sentiment'):
    rows.append(audit('MOOD', col, tr.image.map(num).values, tr[col].values, tr.group_id.values))

zp = MET_ZIP
with zipfile.ZipFile(zp) as z:
    # Image names differ in punctuation between the label files and the archive (Chinese part), so match on
    # language folder and number. Fixed after the first run matched no Chinese image; see NOTES.md.
    digest = {(n[0], num(Path(n).name)): hashlib.md5(z.read(n)).hexdigest() for n in z.namelist()
              if n.lower().endswith(('.jpg', '.jpeg', '.png'))}
    for lang, f in (('MET-Meme English', 'label_E.csv'), ('MET-Meme Chinese', 'label_C.csv')):
        member = [n for n in z.namelist() if Path(n).name == f][0]
        with z.open(member) as fh:
            d = pd.read_csv(fh, encoding='utf-8', encoding_errors='replace')  # labels decode to the same classes as with GB18030
        d = d.rename(columns={d.columns[0]: 'file'}).dropna(subset=['file']).reset_index(drop=True)
        key = [(f[6], num(n)) for n in d.file]
        grp = np.array([digest.get(k, f'missing_{k}') for k in key])
        print(lang, len(d), 'rows; images matched', sum(k in digest for k in key), 'duplicate rows', len(d) - len(set(grp)))
        for col in ('sentiment category', 'intention detection', 'offensiveness detection', 'metaphor occurrence'):
            ok = d[col].notna().values
            rows.append(audit(lang, col, d.file.map(num).values[ok], d[col].astype(str).values[ok], grp[ok]))

m3 = pd.read_csv(MEMOTION3)
for col in ('overall', 'humour', 'sarcastic', 'offensive', 'motivational'):
    rows.append(audit('Memotion 3', col, m3.image_id.values, m3[col].astype(str).values, m3.exact_group_id.values))

pd.DataFrame(rows).to_csv(OUTPUTS / 'order_audit.csv', index=False)
(OUTPUTS / 'order_audit.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
