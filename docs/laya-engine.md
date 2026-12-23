# Optional scratch Laya engine

For the pretrained `laya` backend and adapter search, see [pretrained baselines](pretrained.md).

`knack.laya_engine` is a Python backend for one classification question with 2–6 fixed, distinct, human-labeled text categories. It is opt-in via [the system1 recipe](recipes.md#train-a-fixed-choice-text-model), never part of automatic selection. The caller supplies a training partition and separately owns deduplication, dataset splits, consent, evaluation and storage. Do not pass validation or holdout messages to `train` or `fine_tune`.

```python
from knack.laya_engine import fine_tune, predict_batch, train

files, stats = train(training_partition, labels)  # rows are (text, label)
decisions = predict_batch(files, labels, messages)
```

Use Python 3.12 in an environment with Laya 0.6.0, PyTorch 2.16.0 and Transformers 5.27.1 (including their runtime dependencies, locally provisioned). This runtime is not part of Knack's `tuiml` extra. Each call uses a short-lived CPU Python process and temporary checkpoint directory, so dependency logs and random seeds do not change the caller's stdout or RNG. No model weights are downloaded, and no service or Hub is used.

All three calls use Knack's text normalization. In `train`, the encoder starts from scratch, and vocabulary words come only from training messages. The fixed prompt has one `intent` question. The three bundled demo options retain the experiment's keys and descriptions and its 20-epoch, seed-24 recipe. For other tasks, the option descriptions are the human labels verbatim; fixed position keys are structural tokens, making options distinguishable even when category names never appear in messages. There is no caller-supplied prompt. Labels are sorted internally, and the same label set must accompany a saved checkpoint.

Keep all five files together with their relative names: `model.safetensors`, `rl_agent_config.json`, `encoder/config.json`, `tokenizer/tokenizer.json`, and `tokenizer/tokenizer_config.json`. The task and its labels are in the agent configuration. Stats contain aggregate counts, per-epoch loss and elapsed fit time, not examples. The checkpoint is **private**: vocabulary and labels can expose information from the training partition. No pickle files, extra files or alternate paths are accepted. Reload is intended for checkpoints created by this backend, not arbitrary Laya releases or pretrained models.

To continue training a checkpoint created by this backend, keep the complete original category list and supply 1–2,000 labeled examples. The examples may cover only one of the existing categories. Each row needs a usable word that fits in the model's input; blank or punctuation-only text and unknown categories are rejected.

```python
tuned_files, stats = fine_tune(files, labels, new_training_examples, epochs=4)
new_decisions = predict_batch(tuned_files, labels, messages)
```

`fine_tune` runs 1–10 CPU epochs, starting from the saved encoder and decision head weights with a fresh optimizer and a lower learning rate than `train`. New words from supplied training text may be appended to the vocabulary; existing token IDs stay fixed and their weights can keep learning. Category names and prediction text are not used to grow the vocabulary. The original checkpoint is unchanged. The returned stats include the number of added tokens, not the tokens themselves. Fine-tuning can also make old predictions worse, especially if the supplied examples cover only part of the task. Evaluate the original and updated checkpoints separately on untouched examples before switching.

Prediction returns one `{label, score, review}` record per message, in input order. A score is Laya's uncalibrated model output, not a measured chance of correctness. Ask for human review when the message is empty or at least half its tokens are unknown, the score is below 0.70, the lead over the next option is below 0.20, the input was truncated, or options collapsed. The label is only a suggestion even when the review flag is false. Check quality on untouched examples from the actual task before using the model.
