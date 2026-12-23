# Local image classification recipe

For text without image access, use the separate [`smolvlm-text` recipe](pretrained.md). The workflow selects a local training device; direct `VisionModel.fit` defaults to CPU.

Use this engine when each image has **one answer from a fixed list**. For example, ask “Which part is shown?” and offer two to eight part names. It does not write captions or generate new categories. The score is the winning option’s share of the probability **among those choices**, not a calibrated estimate of accuracy. Even an unrelated picture gets a choice.

For the CLI or an assistant use [the vision recipe](recipes.md#fine-tune-an-image-sorter). The following lower-level interface assumes you manage validation and storage yourself.

## Calling the engine

`knack.vision_engine.VisionModel` takes a trusted local directory for `HuggingFaceTB/SmolVLM-256M-Instruct` at revision `d039ab0d4b9311b617e8ffec1d06c8464364aeb3`. The caller must verify the base before use. The engine reads only `config.json`, `tokenizer.json` and `model.safetensors`. It uses the built-in Idefics3 architecture with a Llama text model, not the separate `smolvlm` architecture. It neither fetches weights nor runs code or chat templates from the directory.

```python
from knack.vision_engine import VisionModel

question = "Which part is shown?"
options = ["nut", "bolt"]
model = VisionModel(base_dir, question, options)
evidence = model.fit(training_pairs, epochs=1)
result = model.predict(held_out_image_bytes)  # {"label": str, "score": float}
# Only keep a model if it passes the caller's independent checks.
adapter = model.export()
reopened = VisionModel(base_dir, question, options, adapter)
```

- To compare predictions against the unmodified base, use `VisionModel(base_dir, question, options, frozen=True)` without an adapter. It cannot be trained. To continue training instead, reopen the saved adapter as above and call `fit` with new training images. This starts a fresh optimizer. The higher-level [update workflow](recipes.md#update-without-replacing-a-working-model) compares against the parent and keeps a passing version inactive until selected.
- `base_dir` is a `Path`. Supply a plain, printable question of up to 512 characters and distinct names of up to 128 characters. Neither may contain `<` or line breaks. Keep the **same question, option order and base** when reopening. The caller must store and verify these separately from the adapter.
- `training_pairs` is a nonempty list of `(image_bytes, category_name)` pairs. The caller approves data, limits the batch, removes duplicates, splits examples and measures quality. Supply only training images to `fit`. If training raises `KnackError`, discard that instance; some steps may already have run.
- Use still PNG or JPEG files up to 16 MiB, 16 million pixels and 8192 pixels per edge. `_decode` applies EXIF orientation and returns RGB pixels. The processor uses one square view (512 × 512 for this base), without splitting into tiles. Small details and aspect ratios can be lost.
- `export()` returns only `adapter_config.json` and `adapter_model.safetensors` as bytes. Treat these as private. They do not contain the base weights or optimizer, and are not a standalone model.

## What gets trained

The recipe freezes the float32 base and adds rank-4 LoRA weights to the text attention query and value projections (scale parameter 8). It maps ordered labels to A–H in the prompt and scores one next-token logit per available letter. Cross-entropy uses only those logits and the correct letter; the prompt and image are never prediction targets. AdamW takes one step per image at learning rate 0.0002, clipping the gradient norm to 1. Each call uses a fresh optimizer and seeded shuffle for 1–10 epochs.

Evidence contains `examples`, `epochs`, `steps`, `mean_loss`, `trainable_parameters`, `total_parameters`, `rank` and `learning_rate`. These describe optimization, **not** performance on new data. The optional-dependency tests in `tests/test_vision_engine.py` create a small random checkpoint with a synthetic tokenizer and images. They check real parameter changes, a frozen backbone and reload parity without downloading pretrained weights. They cannot establish pretrained model quality.
