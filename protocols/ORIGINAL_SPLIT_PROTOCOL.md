# Original-split metadata baselines: frozen protocol

Frozen 31 October 2026, before any score below was computed. One run only.
Script: `original_split_baselines.py`. It stops if its output file already exists.

## Which split this is

The local "original" split is 7,003 / 1,501 / 1,501 from `prepare_data_splits.py`
(stratified random, seed 42). That script is untracked and local. Nothing here shows it
is the ALFRED authors' split, and the published table had 10,004 rows against 10,005
here. **This run therefore cannot test the published 82.43 directly.** It measures what
metadata scores on a random split of this kind. The repeated splits below show whether
the result depends on one particular split.

## Authorisation and the sealed test

The owner approved this run in chat. Original-split rows overlap the sealed grouped
test, so grouped-test labels are read. Limits:

- Only metadata predictors are scored. No image, text or neural model is run or trained.
- Results are aggregates over original splits. Nothing is broken out by `new_split`.
- Files in `experiments/predictive_architecture_20261018/runs/*/test_predictions.npz`
  are not read.

The grouped test stays unused for model selection. Its rows are no longer untouched by
every analysis, and any paper using it must disclose this run.

## Predictors, all fitted on original train labels only

- **ID prior**: majority label of file-ID neighbours in train, window K=15 plus 3 each
  side, query's exact-duplicate group excluded (same as `batch_probe.py`).
- **ID GBM**: HistGradientBoosting on file number, `max_iter=200, learning_rate=.05,
  random_state=13, class_weight='balanced'`.
- **Date GBM**: same booster without class weights, on one-hot archive date.
- **Timestamp GBM**: same, on seconds since the earliest archive stamp.
- **Controls**: majority class; ID prior with shuffled train labels (seed 13).

No hyperparameter is tuned. No predictor is combined with another or with a model.

## Metrics

Macro-F1 (primary), weighted F1, accuracy, on original test, then original validation.
95% bootstrap interval for macro-F1 (2,000 resamples, seed 13).

Repeated splits: 20 fresh stratified 70/15/15 splits (seeds 100–119), ID prior and
Timestamp GBM, reporting mean, minimum and maximum test macro-F1.

## Comparator

Saved local ALFRED on the same rows, from
`review_readiness_20261017/output/duplicate_overlap_saved_metrics.csv`, row
`test, all_original_examples`. 82.43 is quoted only as context.

## Reading the result, decided in advance

- Best metadata macro-F1 at or above local ALFRED: the claim is that "file metadata
  alone matches or beats local ALFRED on a random split".
- Below local ALFRED but within 10 points: "metadata alone reaches most of the score".
- More than 10 points below: leakage is still reported from the holdouts, but the claim
  is weakened and the proposal must say so.
- In no case may this be described as showing that the published 82.43 is invalid.
