"""Paths and model identifiers shared by every script. Point the dataset locations at your downloads, either by
editing the defaults below or by setting the environment variables of the same name."""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / 'data'          # released split, archive dates, template families, Memotion 3 duplicate groups
RESULTS = REPO / 'results'    # outputs recorded for the paper (read-only)
FEAT = REPO / 'features'      # extracted features and local manifests (not in git)
OUTPUTS = REPO / 'outputs'    # every new run writes here (not in git)

MOOD_DIR = Path(os.environ.get('MOOD_DIR', REPO / 'external/MOOD'))                 # holds train.csv, val.csv, test.csv
IMAGES = Path(os.environ.get('MOOD_IMAGES', MOOD_DIR / 'images'))                    # holds the 10,005 MOOD image files
MET_ZIP = Path(os.environ.get('MET_ZIP', REPO / 'external/met-meme-v2.zip'))          # Kaggle liaolianfoka/met-meme, version 2
MEMOTION3_DIR = Path(os.environ.get('MEMOTION3_DIR', REPO / 'external/Memotion3'))   # holds the official train.csv
ALFRED_DIR = Path(os.environ.get('ALFRED_DIR', REPO / 'external/alfred_local'))      # local ALFRED re-training code (not released)
MANIFEST = FEAT / 'mood_manifest.csv'                                                # written by prepare_mood.py
MEMOTION3 = FEAT / 'memotion3_train.csv'                                             # written by prepare_memotion3.py

CLIP_ID, CLIP_REV = 'openai/clip-vit-large-patch14', '32bd64288804d66eefd0ccbe215aa642df71cc41'

for _p in (FEAT, OUTPUTS): _p.mkdir(exist_ok=True)


def recorded(name):
    """An earlier stage's output: your own run in outputs/ if it exists, otherwise the copy recorded for the paper."""
    return OUTPUTS / name if (OUTPUTS / name).exists() else RESULTS / name
