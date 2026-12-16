"""What determines a MOOD label? Pairwise decomposition on grouped-train rows only."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image, ImageDraw
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from difflib import SequenceMatcher

from paths import *
OUT = OUTPUTS
man = pd.read_csv(MANIFEST)
tr = man[man.new_split == 'train'].reset_index(drop=True)
tr['file_id'] = tr.image.str.extract(r'(\d+)').astype(int)
tr['ocr_text'] = tr.ocr_text.fillna('').astype(str)
y = tr.target.values; fid = tr.file_id.values
gid = pd.Series(tr.group_id).astype('category').cat.codes.values
z = np.load(FEAT / 'train_features.npz', allow_pickle=True)
p = {str(n): i for i, n in enumerate(z['images'])}; o = np.array([p[i] for i in tr.image])
Xi = z['image'][o].astype(np.float32); Xi /= np.linalg.norm(Xi, axis=1, keepdims=True)
T = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=2, sublinear_tf=True).fit_transform(tr.ocr_text)

print('[1] Exact duplicates: label agreement by ID distance')
d = tr.groupby('group_id').filter(lambda g: len(g) > 1)
rows = []
for _, g in d.groupby('group_id'):
    a = g[['file_id', 'target', 'ocr_text']].values
    for i in range(len(a)):
        for j in range(i + 1, len(a)):
            rows.append((abs(a[i][0] - a[j][0]), a[i][1] == a[j][1], a[i][2] == a[j][2]))
D = pd.DataFrame(rows, columns=['gap', 'same', 'same_ocr'])
D['bin'] = pd.cut(D.gap, [0, 10, 100, 1000, 3000, 20000])
print(D.groupby('bin', observed=True).agg(pairs=('same', 'size'), label_agree=('same', 'mean'), ocr_equal=('same_ocr', 'mean')).round(3).to_string())

print('\n[2] Non-duplicate pairs: visual x caption x ID-distance')
S = Xi @ Xi.T
rng = np.random.default_rng(13)
recs = []
n = len(tr)
top = np.argsort(-S, axis=1)[:, 1:41]
for i in range(n):
    for j in top[i]:
        if i < j and gid[i] != gid[j]:
            recs.append((i, j))
near = np.array(recs)
rand = rng.integers(0, n, (60000, 2)); rand = rand[(rand[:, 0] != rand[:, 1]) & (gid[rand[:, 0]] != gid[rand[:, 1]])]
P = np.r_[near, rand]
vis = (Xi[P[:, 0]] * Xi[P[:, 1]]).sum(1)
Tn = T  # tfidf is L2 normalised
txt = np.asarray(Tn[P[:, 0]].multiply(Tn[P[:, 1]]).sum(1)).ravel()
gap = np.abs(fid[P[:, 0]] - fid[P[:, 1]])
same = (y[P[:, 0]] == y[P[:, 1]]).astype(float)
q = pd.DataFrame(dict(vis=vis, txt=txt, gap=gap, same=same))
q['V'] = pd.cut(q.vis, [-1, .6, .75, .85, .92, 1.01], labels=['<.60', '.60-.75', '.75-.85', '.85-.92', '>.92'])
q['Tx'] = np.where(q.txt > .5, 'same caption', np.where(q.txt > .15, 'partial', 'different caption'))
q['G'] = np.where(q.gap <= 100, 'ID<=100', np.where(q.gap <= 1000, 'ID<=1000', 'ID>1000'))
tab = q.groupby(['V', 'Tx', 'G'], observed=True).same.agg(['mean', 'size'])
tab = tab[tab['size'] >= 30]
print((tab.assign(mean=lambda t: (100 * t['mean']).round(1))).to_string())
print('chance P(same label) %.1f' % (100 * ((np.bincount(y) / n) ** 2).sum()))

print('\n[3] Pair model: standardised effect on P(same label)')
X = np.c_[q.vis, q.txt, np.log1p(q.gap)]
m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)).fit(X, q.same)
print(dict(zip(['visual_sim', 'caption_sim', 'log_id_gap'], m[-1].coef_[0].round(3))))

print('\n[4] Does file ID add information to CLIP image? (exact-group 5-fold)')
K = 15
s = np.argsort(fid); of = fid[s]
def prior_vec(train_idx, q_ids, q_gid):
    # class histogram of nearest-ID training neighbours, excluding own exact group
    t = np.sort(train_idx)[np.argsort(fid[np.sort(train_idx)])]
    ids = fid[t]; out = np.zeros((len(q_ids), 6))
    for n_, (a, g) in enumerate(zip(q_ids, q_gid)):
        c = np.searchsorted(ids, a); lo, hi = max(0, c - K - 3), min(len(ids), c + K + 3)
        idx = t[lo:hi]; idx = idx[gid[idx] != g]
        out[n_] = np.bincount(y[idx], minlength=6) / max(1, len(idx))
    return out
oof = {k: np.zeros(n, int) for k in ('clip', 'prior', 'clip+prior')}
for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=13).split(Xi, y, gid):
    pa = prior_vec(a, fid[a], gid[a]); pb = prior_vec(a, fid[b], gid[b])
    oof['prior'][b] = pb.argmax(1)
    oof['clip'][b] = make_pipeline(StandardScaler(), LogisticRegression(C=.01, max_iter=400)).fit(Xi[a], y[a]).predict(Xi[b])
    oof['clip+prior'][b] = make_pipeline(StandardScaler(), LogisticRegression(C=.01, max_iter=400)).fit(np.c_[Xi[a], 10 * pa], y[a]).predict(np.c_[Xi[b], 10 * pb])
for k, v in oof.items():
    print(f'{k:12s} macro {100*f1_score(y,v,average="macro"):.2f} acc {100*accuracy_score(y,v):.2f}')

print('\n[5] Sequence view: 3 ID windows')
ss = tr.sort_values('file_id')
for start in (2000, 7400, 8500):
    w = ss[(ss.file_id >= start) & (ss.file_id < start + 45)]
    print(start, ' '.join(e[:3] for e in w.emotion))

def sheet(sel, path, cols=8, sz=170):
    rowsn = int(np.ceil(len(sel) / cols)); img = Image.new('RGB', (cols * sz, rowsn * (sz + 18)), 'white'); dr = ImageDraw.Draw(img)
    for k, (_, r) in enumerate(sel.iterrows()):
        im = Image.open(IMAGES / r.image).convert('RGB'); im.thumbnail((sz - 4, sz - 4))
        x, yy = (k % cols) * sz, (k // cols) * (sz + 18); img.paste(im, (x, yy + 16)); dr.text((x + 2, yy + 2), f'{r.file_id} {r.emotion}', fill='black')
    img.save(path)
sheet(ss[(ss.file_id >= 7400) & (ss.file_id < 7600)].iloc[::4].head(32), OUT / 'sheet_ids_7400.jpg')
sheet(ss[(ss.file_id >= 2000) & (ss.file_id < 2200)].iloc[::4].head(32), OUT / 'sheet_ids_2000.jpg')
