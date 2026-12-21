# Check a saved classifier on fresh labels

Ask “Check my saved sorter on newly-checked.csv. Don't retrain it.” The assistant calls `assess_saved`. Or use `knack --workspace work assess store newly-checked.csv`. By default this checks the **active** version, not necessarily the newest. For an inactive candidate, use `knack --workspace work assess store newly-checked.csv --version ID`, replacing ID with the candidate's version. If there is no active version you must specify one. Only pass `--review-scope SCOPE` if the confirmed text decisions in that scope apply to this same question. The local report under **Knack Results** includes per-category scores and grouped mistakes. No weights or thresholds change.

This works on compact text, trained Laya and SmolVLM exports made with a private assessment index. For images use `--text-column image` and the correct local base. Matching uses dimensions and decoded RGB pixels. Older 0.1 models still run but cannot be assessed by this command without the index. The separate frozen suggestion workflow has [its own check](recipes.md#suggest-choices-without-training).

## Implementation notes

The workflow handles the following steps for you. For a custom Python integration with compact text models:

1. When saving a fitted model, call `knack.assessment.index_bytes(examples)` with
   the same labeled rows originally passed to `knack.learning.fit`. Include the
   whole input, not just the training split: validation and holdout examples are
   also ineligible for a fresh check. The index accepts 1–100,000 input rows.
2. Save those bytes privately with the corresponding model version. Verify that
   the saved index belongs to that version before assessing. A format check and
   checksum detect corruption, but cannot establish which model the index belongs
   to or whether it includes every fitting example. Do not substitute an
   index made from a different source or snapshot.
3. Call `knack.assessment.assess(model, index, rows)` with the saved model, its
   verified index, and `(text, label_or_none)` pairs. Use model categories and at
   least one new labeled message per category. Fix conflicting labels on the
   same normalized text before retrying, even if that message was seen during fit.

The report's `rows` count includes all input rows. `unlabeled` counts rows without
labels (including blank labels); `seen` counts labeled rows matching any fitting
input; `duplicates` counts additional labeled copies of a new message. The first
labeled copy of each new message is `tested`. These four outcomes do not overlap.

The `test` metrics use the same evaluation as fitting. Accuracy and macro F1
include all tested rows, even those flagged for review. `review_rate` is the share
flagged. The separate `auto_accuracy` is the share correct among unflagged rows
only, or `null` if every row needs review. Read it alongside `auto_sorted` and
`auto_errors` in `test`; high automatic accuracy on a few rows can still mean a
large review burden.

One example per category prevents a class from silently disappearing, but is not
enough for a reliable estimate. Use a larger, representative batch with genuine
labels and examine the per-category counts. Matching uses Knack's text
normalization; it does not detect paraphrases or guarantee that examples are
independent. Don't repeatedly use this batch to tune models or thresholds and
then describe it as fresh evidence.

The index contains versioned, deduplicated hashes, not text or labels. Hashes can
reveal whether a guess appeared in the fitting input, so keep the index private.
The returned report contains no messages, but its category values can be sensitive:
keep the detailed report local, and share only sanitized evidence.
