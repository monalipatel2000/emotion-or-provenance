"""Frozen, single-run metadata baselines on the local original split. See ORIGINAL_SPLIT_PROTOCOL.md."""
import hashlib, json, sys
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, accuracy_score
from sklearn.model_selection import train_test_split

from paths import *
OUT = OUTPUTS / 'original_split_results.json'
assert not OUT.exists(), 'Single run: results already exist'

man = pd.read_csv(MANIFEST)
t = pd.read_csv(DATA / 'mood_archive_timestamps.csv')
df = man[['image', 'target', 'group_id', 'original_split']].merge(t, on='image')
assert len(df) == 10005
assert set(df[df.original_split == 'test'].image) == set(pd.read_csv(MOOD_DIR / 'test.csv').image)
df['file_id'] = df.image.str.extract(r'(\d+)').astype(int)
df['gid'] = df.group_id.astype('category').cat.codes
df['secs'] = (pd.to_datetime(df.stamp) - pd.to_datetime(df.stamp).min()).dt.total_seconds()
D = pd.get_dummies(df.date).values.astype(float)
gbm = lambda **k: HistGradientBoostingClassifier(max_iter=200, learning_rate=.05, random_state=13, **k)


def id_prior(tr, q, labels=None, K=15):
    s = np.argsort(df.file_id.values[tr])
    order, g = df.file_id.values[tr][s], df.gid.values[tr][s]
    lab = (df.target.values[tr] if labels is None else labels)[s]
    out = np.zeros(len(q), int)
    for n, i in enumerate(q):
        c = np.searchsorted(order, df.file_id.values[i])
        lo, hi = max(0, c - K - 3), min(len(order), c + K + 3)
        m = g[lo:hi] != df.gid.values[i]
        out[n] = np.bincount(lab[lo:hi][m], minlength=6).argmax()
    return out


def predictors(tr, q):
    y = df.target.values[tr]
    idx = df[['file_id']].values.astype(float); sec = df[['secs']].values
    shuf = np.random.default_rng(13).permutation(y)
    return {'id_prior': id_prior(tr, q),
            'id_gbm': gbm(class_weight='balanced').fit(idx[tr], y).predict(idx[q]),
            'date_gbm': gbm().fit(D[tr], y).predict(D[q]),
            'timestamp_gbm': gbm().fit(sec[tr], y).predict(sec[q]),
            'majority': np.full(len(q), np.bincount(y).argmax()),
            'id_prior_shuffled_labels': id_prior(tr, q, shuf)}


def score(y, p):
    rng = np.random.default_rng(13)
    boot = [f1_score(y[b], p[b], average='macro', labels=range(6), zero_division=0)
            for b in (rng.integers(0, len(y), len(y)) for _ in range(2000))]
    return {'macro': 100 * f1_score(y, p, average='macro', labels=range(6), zero_division=0),
            'macro_ci95': [100 * float(v) for v in np.percentile(boot, [2.5, 97.5])],
            'weighted': 100 * f1_score(y, p, average='weighted', zero_division=0),
            'acc': 100 * accuracy_score(y, p)}


tr = np.where(df.original_split == 'train')[0]
res = {'n': {k: int((df.original_split == k).sum()) for k in ('train', 'val', 'test')}}
for split in ('test', 'val'):
    q = np.where(df.original_split == split)[0]
    res[split] = {k: score(df.target.values[q], v) for k, v in predictors(tr, q).items()}

# Comparator: the authors' saved local ALFRED predictions on the original test split (not released); recorded value.
res['local_alfred_test'] = json.loads((RESULTS / 'original_split_results.json').read_text())['local_alfred_test']

rep = {'id_prior': [], 'timestamp_gbm': []}
sec = df[['secs']].values
for seed in range(100, 120):
    a, temp = train_test_split(np.arange(len(df)), test_size=.3, random_state=seed, stratify=df.target)
    _, b = train_test_split(temp, test_size=.5, random_state=seed, stratify=df.target.values[temp])
    y = df.target.values
    rep['id_prior'].append(100 * f1_score(y[b], id_prior(a, b), average='macro', labels=range(6), zero_division=0))
    rep['timestamp_gbm'].append(100 * f1_score(y[b], gbm().fit(sec[a], y[a]).predict(sec[b]), average='macro', labels=range(6), zero_division=0))
res['repeated_splits'] = {k: {'mean': float(np.mean(v)), 'min': float(np.min(v)), 'max': float(np.max(v))} for k, v in rep.items()}
res['protocol_sha256'] = hashlib.sha256((REPO / 'protocols/ORIGINAL_SPLIT_PROTOCOL.md').read_bytes()).hexdigest()
OUT.write_text(json.dumps(res, indent=2), encoding='utf-8')
print(json.dumps(res, indent=2))
