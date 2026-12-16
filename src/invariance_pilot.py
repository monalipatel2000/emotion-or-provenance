"""Pilot: label-conditional batch adversary on frozen CLIP features. Leave-one-date-out on grouped train only.
Dates are used in training only; inference sees image and text. Lambda is chosen on an inner held-out date."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, recall_score

from paths import *
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
LAMS, SEEDS, EPOCHS, BATCH = (.03, .1, .3), (13, 29, 47), 40, 512

t = pd.read_csv(DATA / 'mood_archive_timestamps.csv')
man = pd.read_csv(MANIFEST)
tr = man[man.new_split == 'train'].merge(t, on='image').reset_index(drop=True)
assert len(tr) == 7000
z = np.load(FEAT / 'train_features.npz', allow_pickle=True)
p = {str(n): i for i, n in enumerate(z['images'])}; o = np.array([p[i] for i in tr.image])
X = np.hstack([z['image'][o], z['text'][o]]).astype(np.float32)
y = tr.target.values
gid = tr.group_id.astype('category').cat.codes.values
dates = tr.date.values
big = tr.date.value_counts(); big = big[big >= 100].index.tolist()


class Grl(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam): ctx.lam = lam; return x.view_as(x)
    @staticmethod
    def backward(ctx, g): return -ctx.lam * g, None


def fit(a, q, seed, mode, lam=0.):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    mu, sd = X[a].mean(0), X[a].std(0) + 1e-6
    Xa = torch.tensor((X[a] - mu) / sd, device=DEV); Xq = torch.tensor((X[q] - mu) / sd, device=DEV)
    ya = torch.tensor(y[a], device=DEV)
    dom = pd.Series(dates[a]).astype('category').cat.codes.values.astype(np.int64)
    if mode == 'adv_random':
        for c in range(6):
            s = np.where(y[a] == c)[0]; dom[s] = rng.permutation(dom[s])
    nd = int(dom.max()) + 1; da = torch.tensor(dom, device=DEV)
    cells = (ya * nd + da); ncell = 6 * nd
    w = 1 / torch.bincount(da, minlength=nd).float().clamp(min=1); w = w / w.mean()
    enc = nn.Sequential(nn.Linear(X.shape[1], 512), nn.ReLU(), nn.Dropout(.3)).to(DEV)
    head = nn.Linear(512, 6).to(DEV)
    adv = nn.Sequential(nn.Linear(518, 128), nn.ReLU(), nn.Linear(128, nd)).to(DEV)
    opt = torch.optim.Adam([*enc.parameters(), *head.parameters(), *adv.parameters()], lr=1e-3, weight_decay=1e-4)
    q_w = torch.ones(ncell, device=DEV) / ncell
    for ep in range(EPOCHS):
        enc.train(); perm = torch.randperm(len(ya), device=DEV)
        ramp = min(1, ep / 10)
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]; h = enc(Xa[b]); ce = F.cross_entropy(head(h), ya[b], reduction='none')
            if mode == 'dro':
                lv = torch.zeros(ncell, device=DEV).index_add(0, cells[b], ce)
                n = torch.zeros(ncell, device=DEV).index_add(0, cells[b], torch.ones_like(ce)).clamp(min=1)
                lv = lv / n
                q_w = q_w * torch.exp(.05 * lv.detach()); q_w = q_w / q_w.sum()
                loss = (q_w * lv).sum()
            else:
                loss = ce.mean()
            if mode in ('adv', 'adv_random'):
                g = adv(torch.cat([Grl.apply(h, lam * ramp), F.one_hot(ya[b], 6).float()], 1))
                loss = loss + F.cross_entropy(g, da[b], weight=w)
            opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    with torch.no_grad():
        return head(enc(Xq)).argmax(1).cpu().numpy()


pred = {m: {s: np.full(len(y), -1) for s in SEEDS} for m in ('erm', 'adv', 'adv_random', 'dro')}
chosen = []
for d in big:
    te = dates == d
    pool = ~te & ~np.isin(gid, gid[te])
    inner = pd.Series(dates[pool]).value_counts().index[0]
    iv = pool & (dates == inner); itr = pool & ~iv & ~np.isin(gid, gid[iv])
    a, q, ia, iq = np.where(pool)[0], np.where(te)[0], np.where(itr)[0], np.where(iv)[0]
    for s in SEEDS:
        pred['erm'][s][q] = fit(a, q, s, 'erm')
        pred['dro'][s][q] = fit(a, q, s, 'dro')
        for m in ('adv', 'adv_random'):
            scores = [f1_score(y[iq], fit(ia, iq, s, m, l), average='macro', zero_division=0) for l in LAMS]
            lam = LAMS[int(np.argmax(scores))]; chosen.append((d, s, m, lam))
            pred[m][s][q] = fit(a, q, s, m, lam)
    print(d, 'done', flush=True)

m_ = pred['erm'][SEEDS[0]] >= 0
res = {}
for k, v in pred.items():
    macro = [100 * f1_score(y[m_], v[s][m_], average='macro') for s in SEEDS]
    bal = [100 * recall_score(y[m_], v[s][m_], average='macro') for s in SEEDS]
    per = {d: float(np.mean([100 * (v[s][dates == d] == y[dates == d]).mean() for s in SEEDS])) for d in big}
    res[k] = {'macro': macro, 'macro_mean': float(np.mean(macro)), 'balanced_mean': float(np.mean(bal)),
              'worst_date_acc': min(per.values()), 'per_date_acc': per}
res['chosen_lambda'] = chosen
res['covered'] = int(m_.sum())
(OUTPUTS / 'invariance_pilot_results.json').write_text(json.dumps(res, indent=2), encoding='utf-8')
for k in pred:
    print(k, {x: round(res[k][x], 2) for x in ('macro_mean', 'balanced_mean', 'worst_date_acc')}, [round(x, 2) for x in res[k]['macro']])
