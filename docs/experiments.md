# Repeat a local experiment

Every successful scripted fit or update is an **inactive candidate**, even when there is no prior default. A later failed step cannot cause a silent switch. Only use `use-version` separately after review.

Put `plan.json` directly inside your chosen workspace, next to your approved input files. Then run:

```sh
knack --workspace FOLDER experiment plan.json
```

For example, fit on labeled history, benchmark on a separate labeled file, then sort a new batch only if the benchmark passes:

```json
{
  "format": "knack-run-v1",
  "steps": [
    {
      "op": "train",
      "id": "fit",
      "name": "support",
      "task": "Sort support messages into our existing categories.",
      "source": "history.csv",
      "backend": "builtin"
    },
    {
      "op": "benchmark",
      "source": "fresh-check.csv",
      "models": ["@fit"],
      "repeats": 2,
      "min_f1": 0.8
    },
    {
      "op": "run",
      "model": "@fit",
      "source": "inbox.csv"
    }
  ]
}
```

Use UTF-8 JSON with no comments, duplicate keys, unknown fields or `null` placeholders. Leave out optional fields you do not need. The plan must be one visible top-level `.json` file, no larger than 64 KiB, with 1–12 steps. Absolute paths, private or reserved paths, symlinks and hard links are not accepted for the plan. It cannot run commands or Python, change settings, fetch a file or a model, or choose a checkpoint path.

## Steps and model pins

Each step needs `op` and `source`. You can also give any step a unique `id` of 1–48 letters, numbers, underscores or hyphens. IDs are case sensitive.

| `op` | Also required | Optional fields |
| --- | --- | --- |
| `train` | `name`, `task` | `backend`, `min_f1`, `epochs`, `text_column`, `label_column`, `review_scope` |
| `fine_tune` | `model` | `check_source`, `min_f1`, `epochs`, `text_column`, `label_column`, `review_scope` |
| `assess` | `model` | `min_f1`, `text_column`, `label_column`, `review_scope` |
| `benchmark` | `models` (1–5 model references) | `repeats`, `min_f1`, `text_column`, `label_column`, `review_scope` |
| `run` | `model` | `text_column` |

Use `@id` for a model produced by an earlier successful `train` or `fine_tune` step, or an exact `name@VERSION` from a saved model. For example, replace `"@fit"` in a benchmark-only plan with an exact pin copied from the preceding run's `models_used` list. A bare name, a forward reference or a reference to an assessment or benchmark is not a pin. New runs never resolve a model through the changing active selection.

- **Train:** `builtin` is the default, requiring only Python. `auto`, `tuiml`, `system1` and `vision` opt into the existing recipe selection or optional local runtimes. An `auto` run can differ if the installed extras change. The default minimum macro F1 is 0.80. Only vision accepts custom training `epochs` (1–10).
- **Fine-tune:** continue a supervised System 1 model or image adapter without altering the parent. Defaults: four passes for System 1, one for vision (1–10 allowed), and the parent's minimum F1. If supplied, `check_source` is a separate labeled check file or other allowed source; the step's column selectors apply but its review scope does not.
- **Assess and benchmark:** use fresh labeled examples. Benchmark requires a local input file, excludes examples seen by any listed model, and accepts 1–5 timing repeats (default 1). If you set `min_f1`, every model in that step must meet it. This is a macro F1 target, not a limit on review rate or automated errors; inspect the recorded counts too.
- **Run:** batch-sort approved inputs using the pinned model. Check rows marked for review. Prediction output does not become training data.

Inputs use Knack's normal workspace rules; use relative paths to visible CSV, TSV, JSONL or TXT files. Outside benchmarks and vision, `demo:history`, `demo:inbox` (prediction only) and `lesson:NAME` work where appropriate. `review_scope` uses confirmed decisions only for an explicitly named matching local file scope, never for vision or demo or lesson inputs. Optional engines still require their local runtime and, for vision, the operator's trusted local base; the plan cannot set or download either.

## Read the evidence

Knack checks the shape and references in **every** step before starting. Invalid plans fail without running a step or writing a report. File availability, model integrity, label quality and recipe requirements are checked when a step runs. After the first failure, including a missed target or too few labeled examples, the run stops. It does not roll back earlier outputs or execute later steps.

Every completed or stopped execution writes a new `Knack Results/experiment-<run-id>.json` report. The summary lists attempted steps, exact versions, aggregate results, links to local outputs and any stop reason. `spec_sha256` identifies the exact UTF-8 plan bytes, including whitespace. The summary includes neither raw messages nor category names from your data. Linked evaluations, models and output CSVs may contain private data; keep the whole results folder private.

Running the same plan again starts from step one and writes new outputs. Retraining produces a new version even if the model bytes match. For a frozen comparison, pin existing versions; keep the input files, decisions, local runtime and any base unchanged. Benchmark timings can vary. The report is evidence, not a resume file, an input snapshot or a guarantee of real-world accuracy.
