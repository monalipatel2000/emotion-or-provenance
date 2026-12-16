"""E2/E3: unseen-date decomposition and order-prior product of experts on frozen CLIP features.
MOOD grouped training rows only. File order is used only to build a training-time bias term."""
import json, re
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold

from paths import *
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
SEEDS, EPOCHS, BATCH, K = (13, 29, 47), 40, 512, 15

t = pd.read_csv(DATA / 'mood_archive_timestamps.csv')
man = pd.read_csv(MANIFEST)
tr = man[man.new_split == 'train'].merge(t, on='image').reset_index(drop=True)
assert len(tr) == 7000
z = np.load(FEAT / 'train_features.npz', allow_pickle=True)
p = {str(n): i for i, n in enumerate(z['images'])}; o = np.array([p[i] for i in tr.image])
X = np.hstack([z['image'][o], z['text'][o]]).astype(np.float32)
y = tr.target.values
N = len(y)
gid = tr.group_id.astype('category').cat.codes.values
fid = tr.image.map(lambda s: int(re.search(r'(\d+)', s).group(1))).values
dates = tr.date.values
big = tr.date.value_counts(); big = sorted(big[big >= 100].index.tolist())


def order_logprior(idx):
    """Laplace-smoothed label distribution of up to 2K order-neighbours inside idx, own group excluded."""
    s = idx[np.argsort(fid[idx], kind='stable')]
    lab, g = y[s], gid[s]
    out = np.zeros((N, 6), np.float32)
    for pos, i in enumerate(s):
        lo, hi = max(0, pos - K), min(len(s), pos + K + 1)
        m = g[lo:hi] != g[pos]
        c = np.bincount(lab[lo:hi][m], minlength=6) + 1.0
        out[i] = np.log(c / c.sum())
    return out[idx]


def fit(a, q, seed, mode):
    """Returns softmax probabilities of f(x) alone on q."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    mu, sd = X[a].mean(0), X[a].std(0) + 1e-6
    Xa = torch.tensor((X[a] - mu) / sd, device=DEV); Xq = torch.tensor((X[q] - mu) / sd, device=DEV)
    ya = torch.tensor(y[a], device=DEV)
    bias = None
    if mode in ('poe', 'poe_perm'):
        b = order_logprior(a)
        if mode == 'poe_perm':
            for c in range(6):
                s = np.where(y[a] == c)[0]; b[s] = b[rng.permutation(s)]
        bias = torch.tensor(b, device=DEV)
    enc = nn.Sequential(nn.Linear(X.shape[1], 512), nn.ReLU(), nn.Dropout(.3)).to(DEV)
    head = nn.Linear(512, 6).to(DEV)
    opt = torch.optim.Adam([*enc.parameters(), *head.parameters()], lr=1e-3, weight_decay=1e-4)
    for ep in range(EPOCHS):
        enc.train(); perm = torch.randperm(len(ya), device=DEV)
        for i in range(0, len(perm), BATCH):
            bi = perm[i:i + BATCH]; logit = head(enc(Xa[bi]))
            if bias is not None: logit = logit + bias[bi]
            loss = F.cross_entropy(logit, ya[bi])
            opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    with torch.no_grad():
        return F.softmax(head(enc(Xq)), 1).cpu().numpy()


ARMS = ('lodo_erm', 'lodo_poe', 'lodo_poe_perm', 'matched_control', 'ord_erm', 'ord_poe', 'ord_poe_perm')
prob = {m: {s: np.zeros((N, 6), np.float32) for s in SEEDS} for m in ARMS}
train_mix = {}
covered = np.isin(dates, big)

for d in big:
    te = dates == d
    pool = np.where(~te & ~np.isin(gid, gid[te]))[0]
    q = np.where(te)[0]
    need = np.bincount(y[pool], minlength=6)
    train_mix[d] = need.tolist()
    for s in SEEDS:
        prob['lodo_erm'][s][q] = fit(pool, q, s, 'erm')
        prob['lodo_poe'][s][q] = fit(pool, q, s, 'poe')
        prob['lodo_poe_perm'][s][q] = fit(pool, q, s, 'poe_perm')
        rng = np.random.default_rng(1000 + s)
        for a_, b_ in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(q, y[q], gid[q]):
            fq = q[b_]
            cand = np.where(~np.isin(np.arange(N), fq) & ~np.isin(gid, gid[fq]))[0]
            sel = np.concatenate([rng.choice(cand[y[cand] == c], size=min(need[c], (y[cand] == c).sum()), replace=False)
                                  for c in range(6)])
            prob['matched_control'][s][fq] = fit(sel, fq, s, 'erm')
    print(d, 'done', len(q), flush=True)

for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=13).split(X, y, gid):
    for s in SEEDS:
        prob['ord_erm'][s][b] = fit(a, b, s, 'erm')
        prob['ord_poe'][s][b] = fit(a, b, s, 'poe')
        prob['ord_poe_perm'][s][b] = fit(a, b, s, 'poe_perm')
    print('ordinary fold done', flush=True)

# Diagnostics on unseen-date ERM probabilities: oracle and EM prior correction per held-out date.
for name in ('lodo_oracle_prior', 'lodo_em_prior'):
    prob[name] = {s: np.zeros((N, 6), np.float32) for s in SEEDS}
for d in big:
    q = np.where(dates == d)[0]
    pi_tr = np.array(train_mix[d], float); pi_tr /= pi_tr.sum()
    pi_te = (np.bincount(y[q], minlength=6) + 1e-3); pi_te = pi_te / pi_te.sum()
    for s in SEEDS:
        P = prob['lodo_erm'][s][q].astype(float)
        w = P * (pi_te / pi_tr); prob['lodo_oracle_prior'][s][q] = w / w.sum(1, keepdims=True)
        pi = pi_tr.copy()
        for _ in range(100):
            w = P * (pi / pi_tr); w /= w.sum(1, keepdims=True); pi = w.mean(0)
        prob['lodo_em_prior'][s][q] = w

full_prior = order_logprior(np.arange(N)).argmax(1)
conflict = full_prior != y
m_ = covered


def metrics(P):
    pr = P.argmax(1)
    per = {d: 100 * float((pr[dates == d] == y[dates == d]).mean()) for d in big}
    return dict(macro=100 * f1_score(y[m_], pr[m_], average='macro'), acc=100 * float((pr[m_] == y[m_]).mean()),
                balanced=100 * recall_score(y[m_], pr[m_], average='macro'), worst_date=min(per.values()),
                conflict_acc=100 * float((pr[m_ & conflict] == y[m_ & conflict]).mean()),
                agree_acc=100 * float((pr[m_ & ~conflict] == y[m_ & ~conflict]).mean()),
                recall=(100 * recall_score(y[m_], pr[m_], average=None)).tolist(), per_date=per)


res = {'covered': int(m_.sum()), 'conflict_rows': int((m_ & conflict).sum()), 'dates': big, 'train_mix': train_mix, 'arms': {}}
for k, v in prob.items():
    per_seed = [metrics(v[s]) for s in SEEDS]
    res['arms'][k] = {'seeds': per_seed, **{x: float(np.mean([r[x] for r in per_seed]))
                                           for x in ('macro', 'acc', 'balanced', 'worst_date', 'conflict_acc', 'agree_acc')},
                      'macro_per_seed': [r['macro'] for r in per_seed]}

rng = np.random.default_rng(13); idx = np.where(m_)[0]
pred = {k: np.stack([v[s].argmax(1) for s in SEEDS]) for k, v in prob.items()}
PAIRS = [('lodo_poe', 'lodo_erm'), ('lodo_poe', 'lodo_poe_perm'), ('lodo_poe_perm', 'lodo_erm'), ('matched_control', 'lodo_erm'),
         ('ord_erm', 'matched_control'), ('ord_erm', 'lodo_erm'), ('ord_poe', 'ord_erm'), ('lodo_oracle_prior', 'lodo_erm'),
         ('lodo_em_prior', 'lodo_erm')]
boot = {f'{a}-{b}': [] for a, b in PAIRS}
for _ in range(2000):
    r = rng.choice(idx, len(idx))
    f = {k: np.mean([f1_score(y[r], pred[k][i][r], average='macro') for i in range(3)]) for k in pred}
    for a, b in PAIRS: boot[f'{a}-{b}'].append(100 * (f[a] - f[b]))
res['paired_bootstrap'] = {k: dict(diff=res['arms'][k.split('-')[0]]['macro'] - res['arms'][k.split('-')[1]]['macro'],
                                   lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5))) for k, v in boot.items()}
(OUTPUTS / 'date_shift_results.json').write_text(json.dumps(res, indent=2), encoding='utf-8')
np.savez_compressed(OUTPUTS / 'date_shift_predictions.npz', y=y, dates=dates, covered=m_, conflict=conflict, images=tr.image.values,
                    **{f'{k}_seed{s}': v[s] for k, v in prob.items() for s in SEEDS})
for k in prob:
    a = res['arms'][k]
    print(f"{k:18s} macro {a['macro']:.2f} {[round(x, 2) for x in a['macro_per_seed']]} acc {a['acc']:.2f} bal {a['balanced']:.2f} "
          f"worst {a['worst_date']:.2f} conflict {a['conflict_acc']:.2f} agree {a['agree_acc']:.2f}")
for k, v in res['paired_bootstrap'].items(): print(k, {x: round(w, 2) for x, w in v.items()})
