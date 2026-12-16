"""Leave-batch-out stress test. Uses grouped train; known validation only as a query. Never reads grouped test."""
import glob, json, sys
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from paths import *
OUT = OUTPUTS
man = pd.read_csv(MANIFEST)
man['file_id'] = man.image.str.extract(r'(\d+)').astype(int)
tr = man[man.new_split == 'train'].reset_index(drop=True)
va = man[man.new_split == 'validation'] if (man.new_split == 'validation').any() else man[man.new_split == 'val']
va = va.reset_index(drop=True)
print(len(tr), len(va), man.new_split.value_counts().to_dict())
y = tr.target.values

def load(name):
    z = np.load(FEAT / f'{name}_features.npz', allow_pickle=True)
    return z, {str(n): i for i, n in enumerate(z['images'])}
ztr, ptr = load('train'); zva, pva = load('val')
o = np.array([ptr[i] for i in tr.image]); ov = np.array([pva[i] for i in va.image])
Xi, Xt = ztr['image'][o].astype(np.float32), ztr['text'][o].astype(np.float32)
Vi, Vt = zva['image'][ov].astype(np.float32), zva['text'][ov].astype(np.float32)

lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=.01, max_iter=400))
gbm = lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=.05, random_state=13)

def cv(make, X, groups, seed):
    oof = np.zeros(len(y), int)
    for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups):
        oof[b] = make().fit(X[a], y[a]).predict(X[b])
    return 100 * f1_score(y, oof, average='macro'), 100 * accuracy_score(y, oof), oof

gid = pd.Series(tr.group_id).astype('category').cat.codes.values
ids = tr[['file_id']].values.astype(float)
rows = []
print('\n[F] Hold out contiguous ID blocks; exact-duplicate copies of held-out items purged from training')
def block_cv(make, X, w, seed):
    blocks = tr.file_id.values // w
    u = np.unique(blocks); rng = np.random.default_rng(seed); rng.shuffle(u)
    fold = {b: i % 5 for i, b in enumerate(u)}
    f = np.array([fold[b] for b in blocks]); pred = np.zeros(len(y), int)
    for k in range(5):
        te = f == k
        trn = (~te) & ~np.isin(gid, gid[te])
        pred[te] = make().fit(X[trn], y[trn]).predict(X[te])
    return 100*f1_score(y, pred, average='macro'), 100*accuracy_score(y, pred)
for w in (25, 50, 100, 200, 500, 1000):
    for name, make, X in (('id', gbm, ids), ('clip_image', lr, Xi), ('clip_text', lr, Xt)):
        v = np.array([block_cv(make, X, w, s) for s in (13, 29, 47)])
        rows.append(dict(block=w, model=name, macro=v[:, 0].mean(), macro_sd=v[:, 0].std(ddof=1), acc=v[:, 1].mean(), acc_sd=v[:, 1].std(ddof=1)))
        print(f'block {w:5d} {name:11s} macro {v[:,0].mean():6.2f} +- {v[:,0].std(ddof=1):.2f}  acc {v[:,1].mean():6.2f} +- {v[:,1].std(ddof=1):.2f}', flush=True)
pd.DataFrame(rows).to_csv(OUT / 'leave_block_out.csv', index=False)

print('\n[G] Can content identify the ID decile? (chance 10%)')
dec = pd.qcut(tr.file_id, 10, labels=False).values
for name, X in (('clip_image', Xi), ('clip_text', Xt)):
    oof = np.zeros(len(y), int)
    for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=13).split(X, dec, gid):
        oof[b] = lr().fit(X[a], dec[a]).predict(X[b])
    print(name, 'decile acc', round(100 * accuracy_score(dec, oof), 2))


s = np.argsort(tr.file_id.values)
def local_prior(q_ids, q_gid, K=15):
    order = tr.file_id.values[s]; lab = y[s]; g = gid[s]
    out = np.zeros(len(q_ids), int)
    for n, (i, gg) in enumerate(zip(q_ids, q_gid)):
        c = np.searchsorted(order, i)
        lo, hi = max(0, c - K - 3), min(len(order), c + K + 3)
        m = g[lo:hi] != gg
        out[n] = np.bincount(lab[lo:hi][m], minlength=6).argmax()
    return out
print('\n[I] Known-validation scores of the file-number predictors (saved-model comparison not released)')
g = gbm().fit(ids, y)
vy = va.target.values
vp = g.predict(va[['file_id']].values.astype(float))
print('ID-only (fit grouped train), known val: macro %.2f acc %.2f weighted %.2f' % (
    100*f1_score(vy, vp, average='macro'), 100*accuracy_score(vy, vp), 100*f1_score(vy, vp, average='weighted')))
vgid = np.full(len(va), -1)
vprior = local_prior(va.file_id.values, vgid)
print('local prior, known val: macro %.2f acc %.2f' % (100*f1_score(vy, vprior, average='macro'), 100*accuracy_score(vy, vprior)))
vagree = vprior == vy
print('val label=prior %.1f%%' % (100*vagree.mean()))
