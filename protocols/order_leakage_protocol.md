> Pre-registration record, copied from the authors' working folder; only this note is added. Folder and file
> names in the text refer to that folder. The scripts it names are in `src/` (see the README for the mapping).

# Collection-order leakage paper: frozen protocol

Frozen 12 November 2026, before any script in this folder was run. The MOOD grouped test
(1,502 rows) is never loaded. MOOD analyses use the 7,000 grouped training rows only.
Memotion 3 uses its labelled training file only. MET-Meme uses its full labelled release.
All rows have been seen by earlier exploratory audits, so these are measurements, not
confirmations on untouched data. Every arm is run once and reported whatever it shows.

## E1. Cross-dataset order audit (`order_audit.py`), labels and file order only

Datasets and label columns: MOOD (emotion, sentiment); MET-Meme English and Chinese
(sentiment category, intention, offensiveness, metaphor occurrence); Memotion 3 train
(overall, humour, sarcastic, offensive, motivational). Order key: the number in the file
name (MOOD, MET-Meme) or the released row index (Memotion 3).

- Adjacent agreement: share of neighbouring items in order with the same label, against
  the permutation null (1,000 label permutations).
- Order prior: majority label of up to 30 nearest training items in order (15 each side),
  5-fold, exact-duplicate groups kept in one fold, seeds 13/29/47. Macro-F1 against the
  same predictor with labels permuted over order, and against the majority class.
- A column is called "order-leaking" if adjacent agreement exceeds every permutation and
  order-prior macro-F1 exceeds the permuted version by at least 5 points in all seeds.

## E2/E3. Date holdout on MOOD (`date_shift.py`), frozen CLIP image + OCR-text features

Model for every arm: the ERM network of `invariance_pilot_20261031/pilot.py`, unchanged
(1536-512-6 MLP, dropout .3, Adam 1e-3, weight decay 1e-4, 40 epochs, batch 512,
train-fold standardisation). Seeds 13/29/47. Nine archive dates with at least 100 rows.
Exact-duplicate groups of evaluated rows are purged from training. Scores use the same
6,883 rows in every arm.

Arms:
1. **Unseen date, ERM.**
2. **Label-and-size-matched control.** Rows of date d are scored in 5 group folds. The
   training pool is every other row, including other date-d rows, subsampled per class to
   exactly the class counts of arm 1's training set. It differs from arm 1 only in that
   the date is represented.
3. **Ordinary folds, ERM** (`StratifiedGroupKFold(5, shuffle=True, random_state=13)`).
4. **Order-prior product of experts (OP-PoE).** Training loss is cross-entropy on
   `f(x) + log b_i`, where `b_i` is the Laplace-smoothed label distribution of up to 30
   order-neighbours of training item i, computed inside the training set with i's
   duplicate group excluded. Weight on `log b` is 1, not tuned. Inference uses `f(x)`
   alone; file order is never a model input at test time. Run under unseen-date and
   ordinary folds.
5. **OP-PoE with the prior permuted within class** (control for generic reweighting).

Diagnostics on arm 1 probabilities, not methods: oracle prior correction with the true
label mix of the held-out date, and label-free EM prior re-estimation (Saerens et al.).

Metrics: pooled macro-F1 (primary), accuracy, class-balanced accuracy, worst-date
accuracy, accuracy on order-conflicting rows (label differs from the order prior fitted
on all training rows) and on order-agreeing rows. Paired row bootstrap, 2,000 resamples,
seed 13, on seed-mean macro-F1 differences.

## Reading the results, decided in advance

- Decomposition: (arm 3 − arm 2) is the part of the unseen-date drop explained by label
  mix and training size; (arm 2 − arm 1) is the part that remains when those are equal.
- OP-PoE is reported as helping only if unseen-date macro-F1 beats ERM in all three seeds,
  the bootstrap interval of the difference excludes zero, and the same holds against the
  permuted-prior control. Otherwise it is reported as a negative result next to the
  earlier GroupDRO and adversary pilots.
- No arm, seed or date is dropped. No hyperparameter is tuned after seeing results.

## Amendment 1 (12 November 2026, after E1, before E4 was run)

E1 was rerun once because the first run matched no Chinese MET-Meme image to its hash
(file-name punctuation differs between labels and archive), so duplicates were not
grouped. Matching is now by language folder and number. First-run output is kept in
`order_audit_first_run.log`; no conclusion changed.

**E4. Does order leakage reach content models on MET-Meme? (`met_block.py`)** Frozen
CLIP ViT-L/14 image embeddings (plus OCR-text embeddings for English), standardised
logistic regression with C=0.01 as in `provenance_audit_20261030/batch_probe.py`.
Labels: sentiment category, intention, offensiveness, metaphor occurrence. Compare
5-fold random exact-group folds with 5-fold contiguous order blocks of 25, 100 and 500
items (duplicates of held-out items purged), seeds 13/29/47, with the order prior as the
control that should collapse. One run, reported whatever it shows.

## Amendment 2 (16 December 2026)

MET-Meme's `E_text.csv` is GB18030-encoded, not UTF-8 (found 17 November 2026 in the
companion study). E4 was rerun once with English caption features re-encoded from the
correctly decoded text, into `met_block_gb18030.csv`; the first run stays in
`met_block.csv`. Only the image + text rows can change; they moved by at most 0.5 points,
and every other row reproduced exactly. Label files decode to the same classes either
way, so E1 is unaffected.
