"""Build features/memotion3_train.csv: the official Memotion 3 training labels joined with the released exact-duplicate
groups (data/memotion3_train_groups.csv). The order key is the released row index, which is also the image file number."""
import pandas as pd
from paths import *

LABELS = ['humour', 'sarcastic', 'offensive', 'motivational', 'overall']
src = pd.read_csv(MEMOTION3_DIR / 'train.csv', keep_default_na=False)
src = src.rename(columns={src.columns[0]: 'image_id'})
assert len(src) == 7000 and (src.image_id.astype(int).values == range(7000)).all(), 'Expected the 7,000-row Memotion 3 train.csv'
groups = pd.read_csv(DATA / 'memotion3_train_groups.csv')
out = src[['image_id', *LABELS]].astype({'image_id': int}).merge(groups, on='image_id', validate='one_to_one')
assert len(out) == 7000
out.to_csv(MEMOTION3, index=False)
print('wrote', MEMOTION3)
