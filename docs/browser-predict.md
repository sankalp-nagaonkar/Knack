# Use your model in a browser

Open **Sort.html** from a trusted compact text model. It contains the trained vocabulary, weights, category names, aggregate test counts and a runner, not the source file or private example rows. The public sample also includes twelve practice messages. Sort at most 500 nonblank lines, up to one million UTF-16 units in the box, up to 16,384 characters per line. Open or append UTF-8 `.txt` files up to 1 MB each. This is not a CSV reader.

Use **Flagged only** to see cases the model wasn't sure about. Mark your choice or leave a row unchecked. **Save CSV** includes *all* rows, even when filtered. Returning to unchanged input preserves choices during the session. Clearing, sorting changed input or closing the page can lose them. Choices do not retrain the model and this export isn't an importable Knack review sheet.

The page makes no automatic web requests. Credit links lead to external sites. Its content security policy permits the embedded scripts and styles by hash, not code in categories or pasted text. It isn't safe to open a modified page from someone you don't trust. Your browser, extensions, downloads and synced folders have their own privacy settings.

## JavaScript inference

Load [`src/knack/web/predict.js`](../src/knack/web/predict.js) as a classic script in a modern JavaScript runtime (ES2022). Pass `predict(model, text)` a trusted Knack `knack-text-v1` export already decoded with `JSON.parse`, and a message string. Both built-in recipes and the optional TuiML recipe use this format. The script does not load the model, change either input, or require a DOM, network access, packages, or a training environment.

```js
const model = JSON.parse(modelJson);
const {label, score, review} = predict(model, "My card still hasn't arrived.");
```

`label` is the leading category; `score` is its softmax score, not a calibrated probability of correctness. When `review` is true, check the message before relying on the suggestion. The model can contain words learned from private messages; keep it private when moving it between devices.

Tokenization follows Python: NFKC normalization, case folding, then runs of Unicode letters and numbers. The small fold table is derived from Python 3.12's Unicode 15.0 `str.casefold()` results for NFKC-stable characters, keyed by their lowercase forms, with Cherokee handled by range. The JavaScript engine supplies normalization, basic casing, and character categories, so Unicode version differences (especially newly assigned characters) can affect tokenization. `Math.exp` and the floating-point sum can differ by a few ulps across platforms, which can affect a score right at the review cutoff.

Run `UV_OFFLINE=1 uv sync --locked --extra tuiml` and `.venv/bin/pytest -q tests/test_browser_predict.py` with Node on `PATH` for classic-script parity checks, including all 455 public texts for each training recipe. For actual offline Chrome interactions, keyboard focus, narrow screens, file import, CSV safety and automated accessibility checks, see [release checks](release.md#browser-check).
