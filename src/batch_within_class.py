"""Are archive dates more than an echo of the label? Predict date WITHIN one emotion. Grouped train only."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import balanced_accuracy_score, accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

from paths import *
OUT = OUTPUTS
t = pd.read_csv(DATA / 'mood_archive_timestamps.csv')
man = pd.read_csv(MANIFEST)
tr = man[man.new_split == 'train'].merge(t, on='image').reset_index(drop=True)
z = np.load(FEAT / 'train_features.npz', allow_pickle=True)
p = {str(n): i for i, n in enumerate(z['images'])}; o = np.array([p[i] for i in tr.image])
Xi, Xt = z['image'][o].astype(np.float32), z['text'][o].astype(np.float32)
gid = pd.Series(tr.group_id).astype('category').cat.codes.values
for emo, g in tr.groupby('emotion'):
    keep = g.date.value_counts(); keep = keep[keep >= 40].index
    g = g[g.date.isin(keep)]
    if len(keep) < 2:
        print(emo, 'fewer than two usable dates'); continue
    i = g.index.values; d = g.date.astype('category').cat.codes.values
    row = [f'{emo:9s} n={len(i):5d} dates={len(keep):2d} chance(balanced) {100/len(keep):5.1f}']
    for name, X in (('image', Xi), ('text', Xt)):
        vals = []
        for seed in (13, 29, 47):
            pr = np.zeros(len(i), int)
            for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X[i], d, gid[i]):
                pr[b] = make_pipeline(StandardScaler(), LogisticRegression(C=.01, max_iter=400, class_weight='balanced')).fit(X[i][a], d[a]).predict(X[i][b])
            shuf = np.random.default_rng(seed).permutation(d)
            vals.append((balanced_accuracy_score(d, pr), balanced_accuracy_score(shuf, pr)))
        v = 100 * np.array(vals).mean(0)
        row.append(f'{name} balanced acc {v[0]:5.1f} (permuted {v[1]:5.1f})')
    print(' | '.join(row), flush=True)
