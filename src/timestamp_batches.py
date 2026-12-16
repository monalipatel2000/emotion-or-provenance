"""Hold out real archive-date batches. Grouped train rows only; grouped test never read."""
import sys, zipfile
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, accuracy_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold

from paths import *
inner, OUT = OUTPUTS, OUTPUTS  # argv[1]: meme_emotion/final.zip extracted from the official release zip
with zipfile.ZipFile(inner) as z:
    t = pd.DataFrame([(Path(i.filename).name, *i.date_time) for i in z.infolist() if not i.is_dir()],
                     columns=['image', 'Y', 'M', 'D', 'h', 'm', 's'])
t['date'] = t.Y.astype(str) + '-' + t.M.astype(str).str.zfill(2) + '-' + t.D.astype(str).str.zfill(2)
t['stamp'] = pd.to_datetime(t[['Y', 'M', 'D', 'h', 'm', 's']].rename(columns=dict(Y='year', M='month', D='day', h='hour', m='minute', s='second')))
t[['image', 'date', 'stamp']].to_csv(OUT / 'archive_timestamps.csv', index=False)

man = pd.read_csv(MANIFEST)
tr = man[man.new_split == 'train'].merge(t, on='image').reset_index(drop=True)
assert len(tr) == 7000
tr['file_id'] = tr.image.str.extract(r'(\d+)').astype(int)
y = tr.target.values; gid = pd.Series(tr.group_id).astype('category').cat.codes.values
z = np.load(FEAT / 'train_features.npz', allow_pickle=True)
p = {str(n): i for i, n in enumerate(z['images'])}; o = np.array([p[i] for i in tr.image])
Xi, Xt = z['image'][o].astype(np.float32), z['text'][o].astype(np.float32)
names = ['anger', 'disgust', 'fear', 'joy', 'sadness', 'surprise']

print('[1] label mix by archive date (row %)')
tab = (pd.crosstab(tr.date, tr.emotion, normalize='index') * 100).round(1)
tab.insert(0, 'n', tr.date.value_counts()); tab['id_min'] = tr.groupby('date').file_id.min(); tab['id_max'] = tr.groupby('date').file_id.max()
print(tab.to_string()); tab.to_csv(OUT / 'label_mix_by_date.csv')

gbm = lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=.05, random_state=13)
lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=.01, max_iter=400, class_weight='balanced'))
dates = pd.get_dummies(tr.date).values.astype(float)
stamp = (tr.stamp - tr.stamp.min()).dt.total_seconds().values[:, None]

print('\n[2] Random-style exact-group 5-fold (the usual protocol)')
def cv(make, X):
    pred = np.zeros(len(y), int)
    for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=13).split(X, y, gid):
        pred[b] = make().fit(X[a], y[a]).predict(X[b])
    return pred
base = {}
for name, make, X in (('date only', gbm, dates), ('timestamp only', gbm, stamp), ('CLIP image', lr, Xi), ('CLIP text', lr, Xt)):
    base[name] = cv(make, X)
    print(f'{name:16s} macro {100*f1_score(y,base[name],average="macro"):.2f} acc {100*accuracy_score(y,base[name]):.2f}', flush=True)

print('\n[3] Leave-one-date-out; exact duplicates of held-out rows purged from training')
big = tr.date.value_counts(); big = big[big >= 100].index.tolist()
pred = {k: np.full(len(y), -1) for k in ('image', 'text')}
for d in big:
    te = (tr.date == d).values; trn = ~te & ~np.isin(gid, gid[te])
    pred['image'][te] = lr().fit(Xi[trn], y[trn]).predict(Xi[te])
    pred['text'][te] = lr().fit(Xt[trn], y[trn]).predict(Xt[te])
    print(f'{d} n={te.sum():5d} kept_train={trn.sum():5d} | LODO image acc {100*(pred["image"][te]==y[te]).mean():.1f} '
          f'vs usual {100*(base["CLIP image"][te]==y[te]).mean():.1f} | LODO text acc {100*(pred["text"][te]==y[te]).mean():.1f} '
          f'vs usual {100*(base["CLIP text"][te]==y[te]).mean():.1f}', flush=True)
m = pred['image'] >= 0
print(f'covered {m.sum()} of {len(y)}')
for k, base_k in (('image', 'CLIP image'), ('text', 'CLIP text')):
    print(f'{k}: usual macro {100*f1_score(y[m],base[base_k][m],average="macro"):.2f} acc {100*accuracy_score(y[m],base[base_k][m]):.2f} '
          f'-> LODO macro {100*f1_score(y[m],pred[k][m],average="macro"):.2f} acc {100*accuracy_score(y[m],pred[k][m]):.2f}')
print('\n[4] Per-class recall, image: usual -> LODO (separates lost batch signal from class-mix shift)')
for c, n in enumerate(names):
    s = (y == c) & m
    print(f'{n:9s} n={s.sum():5d} usual {100*(base["CLIP image"][s]==c).mean():.1f} -> LODO {100*(pred["image"][s]==c).mean():.1f}')
print('class-balanced acc (mean recall) usual %.2f -> LODO %.2f' % (
    100*recall_score(y[m], base['CLIP image'][m], average='macro'), 100*recall_score(y[m], pred['image'][m], average='macro')))

print('\n[5] Can image content identify the date? (majority baseline %.1f)' % (100 * tr.date.value_counts(normalize=True).iloc[0]))
dc = tr.date.astype('category').cat.codes.values
pd_ = np.zeros(len(y), int)
for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=13).split(Xi, dc, gid):
    pd_[b] = make_pipeline(StandardScaler(), LogisticRegression(C=.01, max_iter=400)).fit(Xi[a], dc[a]).predict(Xi[b])
print('CLIP image date acc %.2f' % (100 * accuracy_score(dc, pd_)))
