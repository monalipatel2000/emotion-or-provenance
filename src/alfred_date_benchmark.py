"""ALFRED on unseen archive dates versus ordinary folds. See PROTOCOL.md.
`run [--max-runs N]` trains missing runs and is resumable. `report` aggregates."""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from paths import *
sys.path.insert(0, str(ALFRED_DIR))  # local ALFRED re-training code (train.py, models.py, ...), not released
SEEDS = (13, 29, 47)
OUT = OUTPUTS / 'alfred_date_runs'


def design():
    t = pd.read_csv(DATA / 'mood_archive_timestamps.csv')
    man = pd.read_csv(MANIFEST)
    tr = man[man.new_split == 'train'].merge(t, on='image').reset_index(drop=True)
    assert len(tr) == 7000
    v = man[man.new_split == 'val'].merge(t, on='image').reset_index(drop=True)
    assert len(v) == 1503
    return tr, v


def folds(tr, v):
    from sklearn.model_selection import StratifiedGroupKFold
    gid = tr.group_id.astype('category').cat.codes.values
    big = tr.date.value_counts(); big = big[big >= 100].index.tolist()
    scored = np.isin(tr.date, big)
    out = []
    for d in big:
        te = (tr.date == d).values
        out.append((f'date_{d}', tr.image[~te & ~np.isin(gid, gid[te])].tolist(), tr.image[te].tolist(),
                    v.image[v.date != d].tolist()))
    for k, (a, b) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=13).split(tr, tr.target, gid)):
        out.append((f'fold_{k}', tr.image[a].tolist(), tr.image[b[scored[b]]].tolist(), v.image.tolist()))
    return out


def restrict(data, base, split, images):
    df, ids, y = base[split]
    keep = df.image.isin(set(images)).values
    assert keep.sum() == len(set(images))
    return df[keep].reset_index(drop=True), ids[keep], y[keep]


def run(args):
    import torch
    import train as T
    tr, v = design()
    plan = folds(tr, v)
    data = T.CachedData(T.BASE / 'cache')
    base = dict(data.splits)
    assert set(tr.image) == set(base['train'][0].image)
    data.splits = {'train': None, 'val': None}  # grouped test is not available to any fold
    OUT.mkdir(exist_ok=True)
    config, done = dict(T.DEFAULTS), 0
    for seed in SEEDS:
        for name, a, q, val in plan:
            tag = f'{name}_seed{seed}'
            final = OUT / tag
            if (final / 'heldout.npz').exists():
                continue
            if done == args.max_runs:
                return
            start = time.perf_counter()
            run_dir = T.BASE / 'runs' / f'tails_seed{seed}_alfred__bench_{name}'
            if run_dir.exists():
                shutil.rmtree(run_dir)  # leftover of an interrupted run of this benchmark
            data.splits = {'train': restrict(data, base, 'train', a), 'val': restrict(data, base, 'val', val),
                           'heldout': restrict(data, base, 'train', q)}
            T.train_one(data, 'alfred', seed, config, tag=f'bench_{name}')
            ckpt = torch.load(run_dir / 'best.pt', map_location='cpu', weights_only=False)
            model = T.Predictor('alfred', seed, config).cuda()
            model.load_state_dict(ckpt['state_dict'], strict=True)
            _, probs = T.predict(model, data, 'heldout', config['batch_size'])
            df, _, y = data.splits['heldout']
            (run_dir / 'best.pt').unlink()
            np.savez_compressed(run_dir / 'heldout.tmp.npz', probabilities=probs, targets=y, images=df.image.to_numpy(),
                                epoch=ckpt['epoch'], train_n=len(a), val_n=len(val))
            del model, ckpt
            torch.cuda.empty_cache()
            final.parent.mkdir(exist_ok=True)
            (run_dir / 'heldout.tmp.npz').rename(run_dir / 'heldout.npz')
            shutil.move(str(run_dir), str(final))
            done += 1
            print(f'BENCH finished {tag} in {time.perf_counter() - start:.0f}s', flush=True)


def report():
    from sklearn.metrics import accuracy_score, f1_score, recall_score
    tr, _ = design()
    dates = dict(zip(tr.image, tr.date))
    names = ['anger', 'disgust', 'fear', 'joy', 'sadness', 'surprise']
    res = {}
    for arm, prefix, n in (('unseen_date', 'date_', 9), ('ordinary_folds', 'fold_', 5)):
        rows = []
        for seed in SEEDS:
            files = sorted(OUT.glob(f'{prefix}*_seed{seed}/heldout.npz'))
            assert len(files) == n, (arm, seed, len(files))
            z = [np.load(f, allow_pickle=True) for f in files]
            y = np.concatenate([i['targets'] for i in z])
            p = np.concatenate([i['probabilities'] for i in z]).argmax(1)
            img = np.concatenate([i['images'] for i in z])
            assert len(y) == len(set(img)) == 6883
            d = pd.Series([dates[str(i)] for i in img])
            rows.append({'seed': seed, 'macro': 100 * f1_score(y, p, average='macro'), 'acc': 100 * accuracy_score(y, p),
                         'balanced': 100 * recall_score(y, p, average='macro'),
                         'recall': dict(zip(names, (100 * recall_score(y, p, average=None)).tolist())),
                         'per_date_acc': {k: float(100 * (p[d == k] == y[d == k]).mean()) for k in sorted(d.unique())}})
        res[arm] = {'seeds': rows, **{f'mean_{k}': float(np.mean([r[k] for r in rows])) for k in ('macro', 'acc', 'balanced')}}
    (OUTPUTS / 'alfred_date_benchmark_results.json').write_text(json.dumps(res, indent=2), encoding='utf-8')
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['run', 'report'])
    p.add_argument('--max-runs', type=int, default=-1)
    a = p.parse_args()
    run(a) if a.action == 'run' else report()
