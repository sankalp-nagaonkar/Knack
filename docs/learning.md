# Train and use a compact text classifier

This page covers the explicit compact alternative, not the app’s [pretrained default](pretrained.md).

Give Knack examples of past decisions: the message text and the category you actually assigned it. You need 2–100 categories and at least 10 distinct messages in each. Use more if you can: 10 messages leave only two per category to estimate final quality. No model calls or downloaded weights are needed.

From Python, pass a list of `(text, label)` pairs to `knack.learning.fit`. For example:

```python
import json
from pathlib import Path

from knack.learning import fit

model, evidence = fit(examples, min_f1=0.75, backend="auto")
if model is not None:
    Path("model.json").write_text(json.dumps(model, allow_nan=False), encoding="utf-8")
```

Use `backend="builtin"` for standard-library-only training. It compares two Naive Bayes models: one using whether each word occurs, and another counting words and adjacent pairs. `auto` compares both and adds a native TuiML multinomial Naive Bayes candidate if the optional `tuiml` extra is available. Use `backend="tuiml"` to try only that recipe or get a clear error if it cannot be imported. Vocabulary is learned on training messages only. Terms must occur in at least two training messages; the three recipes cap vocabulary at 256, 1,024 and 512 terms respectively. TuiML builds dense features in batches of at most 512 messages.

## What the evidence means

Knack ignores case and punctuation when identifying duplicate word sequences and normalizes Unicode and whitespace. It trims surrounding whitespace from category names (which remain case-sensitive). Duplicate rows with the same label count only once; conflicting labels must be corrected before training. Each category is split deterministically: one fifth rounded down goes to validation, another fifth to test, the rest to training. Input order does not change the split. This groups normalized duplicates, not paraphrases, conversations or customer histories. Don't treat a small random-style split as evidence about future drift or generalization to unseen groups.

The smallest candidate within 0.02 macro F1 of the best qualifying validation score goes to the holdout test. It must meet the requested minimum on **both** partitions, and each partition must contain at least one prediction not flagged for review. `min_f1` accepts 0 to 1 and defaults to 0.8 in the app (the low-level Python function defaults to 0). Knack tests just one frozen candidate, does not retrain it on the evaluation messages, and does not try a replacement when the holdout fails. `selected` is null if nothing was released; `tested` identifies the candidate that reached holdout, if any. Repeated attempts on the same data are not independent tests; collect fresh labeled examples before retesting a changed recipe.

Evidence includes candidate size (compact UTF-8 JSON export bytes), training time, and validation metrics; if tested, the holdout has the same metrics, including local batch prediction time in milliseconds. Accuracy and macro F1 measure the top guess, even for reviewed predictions; review rate separately tells you how often Knack asked for human judgment. Macro F1 gives each category equal weight. Per-category support, precision, recall, F1, counts, and grouped actual/predicted mistake pairs help you spot weak categories. Evidence contains no example message text. Both reports and models are private: category names appear in both and learned terms appear in the model.

## Predict offline in another process

Copy `src/knack/predict.py` (or the exported runner) and the released JSON model. No Knack installation, training library, network, or external runtime beyond Python is needed:

```sh
python -I -S predict.py model.json "The delivery has not arrived"
```

The JSON result contains `label` (the top guess), `score` (a relative model score, not a calibrated probability or a promise of correctness), and `review`. Check reviewed messages yourself: the top score is below 0.70, fewer than half the distinct words are known, or no feature is at least five times as likely under the chosen class as the strongest alternative. These are conservative heuristics, not a guarantee of accuracy. Unfamiliar text can still be misclassified confidently; use holdout evidence and your own judgment. Keep the versioned JSON and runner together. The runner reads numeric weights and does not deserialize executable models.
