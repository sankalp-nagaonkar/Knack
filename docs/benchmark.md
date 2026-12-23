# Compare saved models on fresh decisions

Use the same approved local file or [imported text snapshot](datasets.md) and the same genuine labels for every saved model you want to compare. This benchmark does not train a new model, choose a winner, update a default, or write any predictions back to the source.

From a checkout with Knack installed, use `knack --workspace work benchmark fresh-decisions.csv support-sorter support-sorter@VERSION --repeats 3`. Replace VERSION with an ID from `knack --workspace work models support-sorter`. Or call it from Python:

```python
from pathlib import Path

from knack.benchmark import compare
from knack.files import Workspace

result = compare(
    Workspace(Path("my-approved-workspace")),
    "fresh-decisions.csv",
    ["support-sorter", "support-sorter@20260701T120000000000Z-1234abcd"],
    repeats=3,
)
print(result)
```

Replace the example names and version with ones listed in your workspace. Pass one to five references; a bare name resolves its current default once, and the report always records exact versions. For a rerun, copy the pinned references and settings from the report's `spec`. Use `text_column` and `label_column` if the file's headers aren't recognized. Only pass `review_scope` to deliberately reuse human decisions for this exact text file and column selection. Vision comparisons use a local table of image paths, never text corrections, and need the original trusted base configured for the saved adapters.

The benchmark rejects models with different categories, text mixed with vision, or versions without their intact assessment indexes. It excludes examples used at any stage of fitting **any** compared version, including internal holdout examples. It also excludes blank labels and counts just the first occurrence of each fresh normalized message (or oriented image pixels). Conflicting labels on the same normalized input are an error. The shared cohort must contain at least one fresh label for each category. Check that the source is genuinely independent: exact deduplication does not detect paraphrases, nearby images, or correlated examples.

- `tested` is the common denominator. `seen` counts labeled rows in any fitting index; `duplicates` counts additional labeled copies of fresh inputs, and `unlabeled` counts the skipped rows with no label.
- Accuracy and macro F1 score predicted categories before abstention, using the first measured run. Macro F1 weights each category equally. Review rate is the fraction flagged for review. `auto_errors` is the number wrong among `auto_sorted` (not sent for review); `auto_accuracy` is `null` if that group is empty. `model_bytes` counts the compact JSON, the five scratch Laya checkpoint files or the saved adapter files (zero weight bytes for a frozen pretrained version). It excludes Knack's `recipe.json`, indexes, runtime, external base and delivery files. The optional recipes still require their configuration and runtime, and adapters require their original base.
- Timing uses one to five full prediction calls per model (including any worker startup or base load during prediction). It excludes source preparation, index/model-file verification, metrics, and report writing. `median_batch_ms` is the median wall time for a batch; `items_per_second` divides `tested` by that median in seconds. It is not a per-message latency percentile. Cache state, other work on the machine, and batch size can affect timings.

Find the private, versioned JSON under `Knack Results/benchmark-<version>.json`. It records the exact run settings, artifact and index hashes, source fingerprint, a hash of the ordered scored inputs and labels, applied decision revisions, quality details, and measured batch durations. Compare these hashes before treating two reports as measuring the same inputs and models. The Python result has only aggregate scores, model identifiers, counts, timing, and the relative report path; keep the local report private.
