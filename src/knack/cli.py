"""Command line for demos, automation and client-independent batch use."""

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

from . import workflow
from .errors import KnackError
from .files import Workspace


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="knack", description="Teach a small model to sort your text."
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=os.environ.get("KNACK_WORKSPACE"),
        help="existing folder for inputs and results; demo defaults to ./Knack Demo",
    )
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    sub = parser.add_subparsers(dest="action", required=True)
    demo = sub.add_parser("demo", help="train and run a model on the included sample")
    preview = sub.add_parser("preview", help="list inputs or check label counts")
    preview.add_argument("source", nargs="?")
    train = sub.add_parser("train", help="compare and save a new model")
    train.add_argument("name")
    train.add_argument("source")
    train.add_argument("--task", required=True)
    train.add_argument("--min-f1", type=float, default=0.8)
    for command in (train, demo):
        command.add_argument("--backend", choices=["auto", "builtin", "tuiml"], default="auto")
    run = sub.add_parser("run", help="sort a new batch with a saved model")
    run.add_argument("name")
    run.add_argument("source")
    run.add_argument("--version")
    for command in (train, run, preview):
        command.add_argument("--text-column")
    for command in (train, preview):
        command.add_argument("--label-column")
    models = sub.add_parser("models", help="list saved models or versions of one model")
    models.add_argument("name", nargs="?")
    if importlib.util.find_spec("knack.server"):
        sub.add_parser("serve", help="start a local MCP server on standard input/output")
    return parser


def _print_demo(result: dict, root: Path) -> None:
    model, batch = result["training"], result["batch"]
    test = model["test"]
    print("Knack  /  Card mail\n")
    print(f"Trained {model['candidates']} small models on public support messages.")
    print(
        f"On {model['split']['test']} held-out messages: {test['accuracy']:.1%} accuracy, "
        f"{test['macro_f1']:.1%} macro F1, {test['review_rate']:.1%} flagged for review."
    )
    print(f"Saved {model['name']} ({model['model_bytes']:,} bytes).")
    print(f"\nSorted {batch['rows']} new messages. Check {batch['needs_review']} by hand.")
    print(f"  Results: {root / batch['file']}")
    print(f"  Model:   {root / model['folder']}\n")
    print(result["note"])


def main() -> int:
    parser = _parser()
    args = vars(parser.parse_args())
    root = args.pop("workspace")
    action = args.pop("action")
    as_json = args.pop("json")
    if root is None:
        if action != "demo":
            parser.error("Choose --workspace FOLDER or set KNACK_WORKSPACE.")
        root = Path.cwd() / "Knack Demo"
        root.mkdir(mode=0o700, exist_ok=True)
    try:
        ws = Workspace(root.absolute())
        if action == "serve":
            from .server import create_server

            create_server(ws).run(transport="stdio")
            return 0
        command = {
            "demo": workflow.demo,
            "preview": workflow.preview,
            "train": workflow.fit_and_evaluate,
            "run": workflow.run_saved,
            "models": workflow.list_models,
        }[action]
        result = command(ws, **args)
        if not as_json and action == "demo" and "batch" in result:
            _print_demo(result, root)
        else:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        status = result.get("training", result).get("status")
        return 1 if status in ("more_labels_needed", "target_missed") else 0
    except KnackError as exc:
        print(f"Knack: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
