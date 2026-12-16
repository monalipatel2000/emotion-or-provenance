"""E4: random folds versus contiguous order blocks on MET-Meme with frozen CLIP features."""
import hashlib, io, json, re, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True  # some MET-Meme files are truncated; decode what is present
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from paths import *
num = lambda s: int(re.search(r'(\d+)', s).group(1))
ZP = MET_ZIP
CACHE = FEAT / 'met_clip_features.npz'
SEEDS, K = (13, 29, 47), 15
COLS = ('sentiment category', 'intention detection', 'offensiveness detection', 'metaphor occurrence')


def extract():
    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained(CLIP_ID, revision=CLIP_REV).cuda().half().eval()
    proc = CLIPProcessor.from_pretrained(CLIP_ID, revision=CLIP_REV)
    out = {}
    with zipfile.ZipFile(ZP) as z:
        text = pd.read_csv(z.open('E_text.csv'), encoding='gb18030')  # the caption file is GB18030, not UTF-8
        text = {num(a): ('' if pd.isna(b) else str(b)) for a, b in zip(text.iloc[:, 0], text.iloc[:, 1])}
        for lang in 'EC':
            names = sorted((n for n in z.namelist() if n.startswith(lang) and n.lower().endswith(('.jpg', '.jpeg', '.png'))),
                           key=lambda n: num(Path(n).name))
            ids, img, txt, md5 = [], [], [], []
            for i in range(0, len(names), 64):
                raw = [z.read(n) for n in names[i:i + 64]]
                pics = [Image.open(io.BytesIO(r)).convert('RGB') for r in raw]
                with torch.no_grad():
                    px = proc(images=pics, return_tensors='pt')['pixel_values'].cuda().half()
                    img.append(F.normalize(model.visual_projection(model.vision_model(pixel_values=px).pooler_output).float(), dim=-1).cpu().numpy())
                    if lang == 'E':
                        tk = proc.tokenizer([text.get(num(Path(n).name), '') for n in names[i:i + 64]], padding=True,
                                            truncation=True, max_length=77, return_tensors='pt').to('cuda')
                        txt.append(F.normalize(model.text_projection(model.text_model(**tk).pooler_output).float(), dim=-1).cpu().numpy())
                ids += [num(Path(n).name) for n in names[i:i + 64]]; md5 += [hashlib.md5(r).hexdigest() for r in raw]
                print(lang, i, flush=True)
            out[f'{lang}_id'] = np.array(ids); out[f'{lang}_image'] = np.vstack(img); out[f'{lang}_md5'] = np.array(md5)
            if txt: out[f'{lang}_text'] = np.vstack(txt)
    np.savez_compressed(CACHE, **out)


if not CACHE.exists(): extract()
Z = np.load(CACHE)
OUT = OUTPUTS / 'met_block_gb18030.csv'
lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=.01, max_iter=400))


def prior(tr_ord, tr_y, q_ord, ncls):
    s = np.argsort(tr_ord, kind='stable'); o, lab = tr_ord[s], tr_y[s]
    return np.array([np.bincount(lab[max(0, c - K):c + K], minlength=ncls).argmax() for c in np.searchsorted(o, q_ord)])


rows = []
with zipfile.ZipFile(ZP) as z:
    for lang, name, f in (('E', 'MET-Meme English', 'label_E.csv'), ('C', 'MET-Meme Chinese', 'label_C.csv')):
        d = pd.read_csv(z.open(f), encoding='utf-8', encoding_errors='replace')
        d = d.rename(columns={d.columns[0]: 'file'}).dropna(subset=['file']).reset_index(drop=True)
        pos = {int(i): n for n, i in enumerate(Z[f'{lang}_id'])}
        sel = np.array([pos[num(n)] for n in d.file])
        order = d.file.map(num).values
        gid = pd.Series(Z[f'{lang}_md5'][sel]).astype('category').cat.codes.values
        feats = {'clip_image': Z[f'{lang}_image'][sel]}
        if lang == 'E': feats['clip_image_text'] = np.hstack([Z['E_image'][sel], Z['E_text'][sel]])
        for col in COLS:
            y = d[col].astype(str).astype('category').cat.codes.values; ncls = int(y.max()) + 1
            for split in ('random', 25, 100, 500):
                acc = {k: [] for k in ('order_prior', *feats)}
                for seed in SEEDS:
                    if split == 'random':
                        fold = np.zeros(len(y), int)
                        for k, (_, b) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(order, y, gid)):
                            fold[b] = k
                    else:
                        blocks = order // split; u = np.unique(blocks); np.random.default_rng(seed).shuffle(u)
                        m = {b: i % 5 for i, b in enumerate(u)}; fold = np.array([m[b] for b in blocks])
                    pred = {k: np.zeros(len(y), int) for k in acc}
                    for k in range(5):
                        te = fold == k; trn = ~te & ~np.isin(gid, gid[te])
                        pred['order_prior'][te] = prior(order[trn], y[trn], order[te], ncls)
                        for fn, X in feats.items(): pred[fn][te] = lr().fit(X[trn], y[trn]).predict(X[te])
                    for k in acc: acc[k].append(100 * f1_score(y, pred[k], average='macro'))
                for k, v in acc.items():
                    rows.append(dict(dataset=name, label=col, split=str(split), model=k, macro=float(np.mean(v)), sd=float(np.std(v, ddof=1))))
                    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(OUT, index=False)
