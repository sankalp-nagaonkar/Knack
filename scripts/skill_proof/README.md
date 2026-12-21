# External skill experiment, not a Knack backend

Read the [official Sentence Transformers skill](https://github.com/huggingface/skills/tree/a36995947892afcd42e27f168c9d9962f54ff273/skills/train-sentence-transformers) and its static embedding and bi-encoder templates. This independent adaptation uses the [attributed three-label sample](../../docs/samples.md). It needs a separate, large training environment. Do not install into the normal Knack environment.

From the repository root, after approving installation of the packages:

```sh
uv venv --python 3.12 /tmp/knack-proof
uv pip install --python /tmp/knack-proof/bin/python -r scripts/skill_proof/requirements.txt
/tmp/knack-proof/bin/python -I scripts/skill_proof/check.py
```

Use a fresh, private environment path. The script runs a one-step smoke test, a separate 60-step fit and a fresh reload in a temporary directory. It does **not** use a pretrained model, download weights, send metrics, or train on chat data. We ran it with network access denied on macOS.

With seed 12 the smoke check regressed (nDCG@10 0.8060 → 0.8009). The full run on 313 training messages and separate 65-query and 65-candidate sets went from 0.6101 to 0.9954, with 48 → 65 correct first matches. The 130 × 32 embeddings and six metrics matched after reloading. Relevance means “same one of three categories”, not general semantic quality. There is only one split and similar phrasing can occur across it. The skill helped us write code; it didn't add this trainer to Knack or verify any other recipe.
