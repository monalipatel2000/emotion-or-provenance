> Pre-registration record, copied from the authors' working folder; only this note is added. Folder and file
> names in the text refer to that folder. The scripts it names are in `src/` (see the README for the mapping).

# ALFRED on unseen archive dates: frozen protocol

Frozen 31 October 2026, before any ALFRED model was trained for this benchmark.
Script: `run_benchmark.py`. Grouped test rows are not loaded into any fold.

## Question

How much does matched local ALFRED lose when a whole archive date is unseen, compared
with ordinary folds over the same rows?

## Model

The `alfred` mode of `predictive_architecture_20261018/train.py`, called through its own
`train_one` with unchanged settings: 12 epochs, batch 32, head lr 1e-4, tail lr 2e-5,
weight decay .01, label smoothing .1. This is the local partial fine-tuning version. It
is not the published configuration and this benchmark does not test 82.43.

## Folds

All from the 7,000 grouped training rows. Seeds 13, 29, 47.

- **Unseen date**: each of the nine dates with at least 100 rows is held out in turn.
  Exact-duplicate groups of held-out rows are purged from training. Checkpoints are
  chosen on grouped validation with that date's rows removed.
- **Ordinary folds**: exact-group 5-fold, `StratifiedGroupKFold(5, shuffle=True,
  random_state=13)` on the manifest row order, the same folds as the CLIP result.
  Checkpoints are chosen on full grouped validation.

Scores for both arms use the same 6,883 rows. No hyperparameter is tuned. No seed, date
or fold is dropped. A failed run is rerun, and any failure is reported.

## Metrics

Pooled macro-F1 (primary), accuracy, class-balanced accuracy, per-class recall, per-date
accuracy, reported per seed and as a mean.

## Reading the result, decided in advance

- **Material drop**: unseen-date macro-F1 is below ordinary folds in all three seeds, the
  mean gap is at least 3 points, and class-balanced accuracy falls too.
- **Small drop**: mean gap under 3 points. The paper then reports that ALFRED is fairly
  robust to date holdout, and says so plainly.
- Either way the drop mixes lost batch signal with class shift between dates. It may not
  be attributed to shortcut learning alone.
- Comparing with frozen CLIP (72.39 to 64.38) is descriptive only. CLIP was linear,
  image-only and has one fit per fold.
- All rows here have been used in earlier exploratory audits. This is a benchmark
  measurement on training data, not a confirmation on untouched data.
