# Emotion or Provenance? Collection-Order Leakage in Meme Affect Benchmarks

Code, derived data files and recorded results for the paper

> Monali Patel and Kaushal Jani. *Emotion or Provenance? Collection-Order Leakage in Meme Affect Benchmarks.*
> Department of Computer Engineering, Indus University, Ahmedabad. Manuscript, 2026.

Scraped meme collections are gathered in batches, and in two widely used resources the released file order
alone predicts the label. This repository holds the audit and every experiment in the paper. The audit needs
only labels and file names. The experiments test how much of a content model's score depends on having
batch-mates of the test items in training.

## Main results

| Finding | Number |
|---|---|
| MOOD: emotion from the 30 nearest file numbers, no pixels or text | 71.4 macro-F1 (14.3 with labels permuted) |
| MET-Meme English / Chinese, sentiment category | 28.4 / 22.6 (permuted 11.7 / 11.8) |
| Memotion 3, all five label columns | no order signal (negative control) |
| MOOD random split: archive timestamp alone vs locally trained ALFRED | 71.0 vs 78.7 |
| Frozen CLIP image + text head, ordinary folds → unseen archive date | 75.2 → 65.3 |
| Label-and-size-matched control (date represented in training) | 72.7 (recovers 7.3 of the 9.8 points) |
| Local ALFRED, ordinary folds → unseen archive date | 64.3 → 47.3 |
| GroupDRO, date adversary, order-prior product of experts | none improves unseen-date performance |

We do not claim that any label is wrong, and we do not test any published score.

## What is in this repository

```
data/       split, archive timestamps, template families, Memotion 3 duplicate groups (no images, captions or labels)
results/    every number in the paper as recorded (aggregate JSON and CSV only)
src/        the scripts that produced them
protocols/  the evaluation protocols, written before each experiment was run
```

| File | Rows | Contents |
|---|---|---|
| `data/mood_grouped_split.csv` | 10,005 | MOOD image name, original split and row, file and pixel hashes, duplicate group, grouped split (same file as the companion repository) |
| `data/mood_archive_timestamps.csv` | 10,005 | MOOD image name, `date` and `stamp`: the modification time of each image entry in the official release archive |
| `data/template_families_0.7.csv` | 10,005 | label-free template families (from the companion repository) |
| `data/memotion3_train_groups.csv` | 7,000 | Memotion 3 training `image_id` and exact-duplicate group |

## Setup

Python 3.10 or newer; a CUDA GPU for the CLIP and head experiments (8 GB is enough). Install the packages:

```bash
pip install -r requirements.txt
```

Download the datasets from their original authors. They are not redistributed here.

1. **MOOD**: from the ALFRED repository, https://github.com/shiv6891/ALFRED_MemeEmotionDetection (see its data
   link). Put the split files `train.csv`, `val.csv` and `test.csv` in `external/MOOD/` and the 10,005 images in
   `external/MOOD/images/`. For `timestamp_batches.py`, also extract `meme_emotion/final.zip` from the release zip.
2. **MET-Meme**: version 2 of the Kaggle dataset `liaolianfoka/met-meme`, saved as `external/met-meme-v2.zip`.
3. **Memotion 3**: the official training file `train.csv`, in `external/Memotion3/`.

To keep the data elsewhere, set `MOOD_DIR`, `MOOD_IMAGES`, `MET_ZIP` and `MEMOTION3_DIR`, or edit `src/paths.py`.
CLIP weights are downloaded from Hugging Face at the revision pinned in `src/paths.py`.

## Reproduce

Run from `src/`. Each script writes to `outputs/`. `make_tables.py` and `make_figures.py` read your copy in
`outputs/` if it exists, and otherwise the copy recorded in `results/`.

```bash
cd src
python prepare_mood.py --verify-images     # joins the released split with the MOOD files, checks image hashes
python prepare_memotion3.py
python extract_clip_features.py train val  # CLIP ViT-L/14 embeddings; the MOOD test split is never used here
```

| Paper | Command | Output |
|---|---|---|
| Table 1, Figure 1 (order audit) | `python order_audit.py` | `order_audit.csv`, `order_audit.json` |
| Table 2 (random split, metadata only) | `python original_split_baselines.py` | `original_split_results.json` |
| Section 5.1, pairwise and within-class results | `python label_determinants.py`, `python batch_within_class.py` | printed |
| Section 5.2, validation comparison | `python batch_probe.py` (section I) | printed |
| Figure 2 (contiguous blocks) | `python batch_probe.py` | `leave_block_out.csv` |
| Table 3 (MET-Meme blocks) | `python met_block.py` | `met_block_gb18030.csv` |
| Table 4, Figure 3, OP-PoE rows of Table 5 | `python date_shift.py` | `date_shift_results.json` |
| GroupDRO and adversary rows of Table 5 | `python invariance_pilot.py` | `invariance_pilot_results.json` |
| ALFRED on unseen dates | `python alfred_date_benchmark.py run`, then `report` | `alfred_date_benchmark_results.json` |
| "Batches and templates" counts | `python template_pairs.py` | `template_pairs.json` |
| Archive timestamps and label mix by date | `python timestamp_batches.py <path to final.zip>` | `archive_timestamps.csv`, `label_mix_by_date.csv` |
| Tables and figures as in the paper | `python make_tables.py`, `python make_figures.py` | `tables/`, `figures/` |

Notes:

- **The MOOD test split is not used** by any experiment, except `original_split_baselines.py`, which scores
  metadata-only predictors on the local stratified random split, as `protocols/ORIGINAL_SPLIT_PROTOCOL.md`
  records.
- **ALFRED.** We retrained ALFRED locally with partial fine-tuning, starting from the public ALFRED code; this is not
  its published configuration. `alfred_date_benchmark.py` is included so the folds and scoring can be read, but
  it needs that local training code (set `ALFRED_DIR`), which is not part of this release. Its results are in
  `results/alfred_date_benchmark_results.json`. The ALFRED comparator in Table 2 is likewise read from the recorded
  results.
- **MET-Meme captions** are GB18030-encoded; `met_block.py` decodes them as such. Label files give the same classes
  under either decoding.
- Seeds are 13, 29 and 47. In our check of this release on the original data, every recorded number was reproduced
  exactly except the GroupDRO arm of `invariance_pilot.py`, whose GPU scatter-add is nondeterministic: macro-F1
  65.22 against the recorded 65.27, worst-date accuracy 54.2 against 54.8.

## Citation

```bibtex
@unpublished{patel2026provenance,
  author = {Patel, Monali and Jani, Kaushal},
  title  = {Emotion or Provenance? Collection-Order Leakage in Meme Affect Benchmarks},
  note   = {Manuscript},
  year   = {2026}
}
```

Please also cite MOOD and ALFRED, MET-Meme and Memotion 3 if you use them. The companion repository
https://github.com/monalipatel2000/remember-the-template holds the template-family construction.

## License

Code and the derived data files in `data/` and `results/` are released under the MIT License (see `LICENSE`).
MOOD, MET-Meme and Memotion 3 remain under their owners' terms.
