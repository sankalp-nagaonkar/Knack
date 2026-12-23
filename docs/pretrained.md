# Start with a pretrained baseline

Ask an assistant:

> Check which local models fit this decision. Use a pretrained model first. Test a concise question and clear choices without changing weights. Tell me how many decisions were wrong without review and how many needed a person. Only try LoRA if the baseline misses the goal. Keep the original, stop on a plateau, and don't change my default.

## Choose a model, not just a name

`knack recipes` (MCP: `local_recipes`) lists supported recipes, dependencies, licenses, base sizes and directory settings without opening weights. Follow [local setup](recipes.md#setup-for-the-person-running-knack) only for the models you approve. Never give a client an arbitrary Hub ID, Python module or path as a backend. No downloads happen during fitting.

For new text tasks, `train`, `train-public`, `fit_and_evaluate` and a plan's `train` step default to **`pretrained`**. This is a selection policy, not a model. It uses the only configured text recipe with available dependencies and suitable limits. If multiple fit, choose explicitly based on language, task, licensing, hardware and evidence. If none fit, check setup or explicitly choose a different approach. Missing, changed or broken bases never trigger scratch training. An environment setting is not proof a checkpoint is valid or good at the task.

| Backend | Setup | Task | If adaptation is needed |
| --- | --- | --- | --- |
| `laya` | `system1` extra, `KNACK_LAYA_DIR` | 2–6 text categories | ModernBERT, last four blocks, attention and MLP projections, rank 8 |
| `smolvlm-text` | `vision` extra, `KNACK_SMOLVLM_DIR` | 2–8 text categories, question + choices + message up to 512 tokens | SmolVLM text attention, query and value, rank 4; no image reads |

Both accept up to 2,000 rows per batch and require at least ten distinct verified examples per category for an initial fit. Use more when possible. Use descriptive labels, not numeric IDs. Include real examples labeled `Other` when ambiguity or unrelated inputs matter. That choice always goes to review. Neither recipe adds a class or invents labels. A top score below 0.70 asks for review. Laya also flags truncated messages and leads below 0.20; it refuses truncated training examples. SmolVLM compares the next-token scores for the offered answer letters, not a free-form completion. These are not calibrated probabilities of correctness.

For **images** choose `vision` explicitly and approve access to the referenced pictures. That existing adapter recipe compares against a frozen base but always fits one adapter. For a portable HTML/JSON model, explicitly choose `builtin`, `tuiml` or legacy `auto` (compact comparison only). `system1` as a **backend** is a different, small CPU model trained from scratch, never an automatic fallback. `train-public` supports the pretrained text options and `builtin`. `demo` and `try_knack` stay lightweight. Existing saved versions keep their own recipe.

## Run and inspect

```sh
# In the environment with your approved extra(s) and base(s) configured:
knack recipes
knack --workspace work train requests history.csv --task 'What work is requested?'
# For an explicit choice, add --backend smolvlm-text or --backend laya to train.
knack --workspace work models requests
knack --workspace work run requests inbox.csv --version VERSION
knack --workspace work assess requests unseen.csv --version VERSION
```

Replace `VERSION` with a passing version ID. Keep `recipe.json`, any adapter files, the private workspace metadata, the runtime and the matching external base. `model_bytes` excludes that base. Only `use-version requests VERSION` selects a pretrained candidate as the default. Use `fine-tune requests corrections.csv --version VERSION` to try **one** continuation on fresh labels, compared against that exact parent. [Update rules](recipes.md#update-without-replacing-a-working-model) apply even when the saved version is frozen.

## How to improve a decision

1. **Define the task first.** Check coverage, class balance and confusing boundaries. Keep a development set for comparing questions or label wording, separate from the final check. For Laya, `decide` supports [explicit descriptions](recipes.md#suggest-choices-without-training); training uses the supplied task and actual class names, not a previously saved `decide` prompt. Don't assume a prompt score transfers.
2. **Measure before fitting.** Knack splits by normalized identity. It scores the frozen model on validation. If macro F1 meets the goal (default 0.80) and at least one decision is unflagged, it skips optimization. A passing frozen version stores the question and label order, base fingerprint and evidence, with zero new weight bytes.
3. **Try small updates.** On a validation miss, train LoRA only on the training partition. Keep all original weights frozen. Each step uses a fresh optimizer, 1–10 passes (`--epochs`, default 1), and half the prior learning rate, starting at 0.0004 for Laya or 0.0002 for SmolVLM. Reload and evaluate the serialized adapter. Continue from the best accepted state, never a rejected update. Require an improvement in macro F1, fewer automatic errors or more correct automatic decisions, with no drop in macro F1 or per-class correct counts, no increase in automatic errors and no loss of correct automatic decisions. Stop at the goal, after two consecutive misses or after three attempts. See `search.trials`, `best_step`, `stop` and `comparison` in the result.
4. **Test one finalist.** Check the goal and regression gates on the holdout. Do not retry another candidate against that holdout. A failure leaves evidence, not a new version. Compare exact passing versions on [fresh common labels](benchmark.md) before switching. Report raw denominators, review burden, automatic errors, class coverage, batch time and bytes. Separately check mixed and out-of-scope requests. Don't reduce the goal to force a save.
5. **Stop and reassess.** Improve labels, scope or prompt before spending more compute. A wider adapter, partial unfreezing or full tuning requires separate evidence, resources and approval; those escalations are not automatic or implemented by this search. Never use predictions as verified corrections.

## Hardware policy for any model

Prefer a supported local CUDA device, then Apple MPS, then CPU. Respect the operator's choice. Check dependencies, memory, supported precision and an actual forward/backward step rather than inferring support from the machine name. Use small microbatches and gradient accumulation before increasing memory use. No remote fallback. If the device cannot run the workload, stop, explain and request a deliberate change rather than silently changing models or retrying on paid compute.

Knack applies that order to LoRA training, including `vision`. Set `KNACK_TRAIN_DEVICE=cpu`, `mps` or `cuda` in the launching process to pin it (`auto` by default). A requested unavailable device is an error. Inference, the legacy scratch worker and compact classifiers remain on CPU. Laya adjusts microbatch size to available memory and input length, accumulates up to 16 examples and uses BF16 autocast only on supporting CUDA devices. SmolVLM uses one example per step. Check the local report's training stats for the actual device. These choices don't guarantee a model will fit.

## Why LoRA first? One development trial, not a universal ranking

A separate local software-task routing experiment compared concise and verbose questions, a compact classifier, scratch Laya, scorer-only updates, decision-layer updates, partial encoder tuning and LoRA. The inputs were **synthetic**, not user labels. The scratch model was weak; scorer-only and decision-layer tuning both left 105/150 validation guesses correct. The interrupted encoder run reached 111/150. Rank-8 LoRA on the last four blocks trained 514,048 parameters on MPS and reached 114/150, macro F1 0.732 versus 0.636 frozen. Full-model training wasn't tested.

On 244 separate synthetic requests, single-role correctness rose from 157/180 to 162/180 and reviews fell from 116 to 42, but unflagged errors rose from 0/64 to 3/138. Mixed requests flagged fell from 31/32 to 16/32; unrelated requests flagged fell from 23/32 to 18/32. This is why fewer reviews alone are not a win. That experiment used 650 training and 150 validation rows, its own question descriptions and checkpoint selection, **not** the shipped search. It missed the 0.80 goal. No trial examples, checkpoints or adapters ship with Knack.
