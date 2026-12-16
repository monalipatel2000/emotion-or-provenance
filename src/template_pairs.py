"""Count same-template, different-caption, different-emotion pairs in MOOD dev rows (train+val)."""
import pandas as pd
from pathlib import Path
import json
from paths import *
fam = pd.read_csv(DATA / 'template_families_0.7.csv')
man = pd.read_csv(MANIFEST)
d = man[man.new_split.isin(['train', 'val'])].merge(fam[['image', 'family']], on='image')
d = d.drop_duplicates('group_id')  # one item per exact-duplicate group
print('dev items (one per exact group):', len(d))
g = d.groupby('family')
multi = g.filter(lambda x: len(x) >= 2)
print('items in families with 2+ distinct images:', len(multi), 'families:', multi.family.nunique())
mixed = multi.groupby('family').filter(lambda x: x.emotion.nunique() >= 2)
print('items in families with 2+ emotions:', len(mixed), 'families:', mixed.family.nunique())
pairs = same = 0
for _, x in multi.groupby('family'):
    e = x.emotion.values; n = len(e)
    for i in range(n):
        for j in range(i + 1, n):
            pairs += 1; same += e[i] == e[j]
print('within-family pairs:', pairs, 'different-emotion pairs:', pairs - same, f'({100*(pairs-same)/pairs:.1f}%)')
json.dump({'dev_items_one_per_exact_group': len(d), 'items_in_multi_image_families': len(multi),
           'multi_image_families': int(multi.family.nunique()), 'items_in_mixed_emotion_families': len(mixed),
           'mixed_emotion_families': int(mixed.family.nunique()), 'within_family_pairs': pairs,
           'different_emotion_pairs': int(pairs - same)}, open(OUTPUTS / 'template_pairs.json', 'w'), indent=2)
