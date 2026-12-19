"""Command line for demos, automation and client-independent batch use."""

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

from . import hf_models, hf_skills, sources, system_one, workflow
from .errors import KnackError
from .files import Workspace
from .predict import predict


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="knack",
        description="Teach a small model to repeat a sorting decision.",
        epilog="Start with knack demo, or try knack --workspace . preview history.csv. Use relative input names. For a local file, --workspace FOLDER goes before the command.",
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=os.environ.get("KNACK_WORKSPACE"),
        help="required for local files; use . for this folder. Demo defaults to ./Knack Demo",
    )
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    sub = parser.add_subparsers(dest="action", required=True)
    demo = sub.add_parser("demo", help="train and run a model on the included sample")
    demo.add_argument("--interactive", action="store_true", help="try typing new messages locally")
    preview = sub.add_parser("preview", help="list inputs or check label counts")
    preview.add_argument("source", nargs="?")
    train = sub.add_parser("train", help="compare and save a new model")
    train.add_argument("name", help="short model name, for example store")
    train.add_argument(
        "source",
        help="relative CSV with message,label columns, TSV, JSONL, reviewed text or demo:history",
    )
    train.add_argument(
        "--task", required=True, help="one decision, for example 'Route store questions'"
    )
    train.add_argument(
        "--min-f1",
        type=float,
        default=0.8,
        help="minimum category-balanced score from 0 to 1 (default 0.8); models must also sort some examples without review",
    )
    standard = ["auto", "builtin", "tuiml"]
    train.add_argument("--backend", choices=[*standard, "system1", "vision"], default="auto")
    train.add_argument("--epochs", type=int, default=1, help="vision only, 1 to 10")
    demo.add_argument("--backend", choices=standard, default="auto")
    run = sub.add_parser("run", help="sort a new batch with a saved model")
    run.add_argument("name")
    run.add_argument("source")
    run.add_argument("--version")
    assess = sub.add_parser("assess", help="check frozen weights on fresh verified examples")
    assess.add_argument("name")
    assess.add_argument("source")
    assess.add_argument("--version")
    review = sub.add_parser("review", help="write a private review sheet")
    review.add_argument("source")
    review.add_argument("categories", nargs="+")
    review.add_argument("--count", type=int, default=12)
    for command in (train, preview, review, assess):
        command.add_argument(
            "--review-scope",
            help="use the review_scope from review or guided-review for this decision",
        )
    sub.add_parser("import-review", help="read only your filled decision cells").add_argument(
        "review_id"
    )
    decide = sub.add_parser("decide", help="use frozen local Laya without fitting")
    decide.add_argument("--evaluate", action="store_true")
    guided = sub.add_parser("guided-review", help="choose rows for human review using Laya")
    guided.add_argument("--count", type=int, default=12)
    for command in (decide, guided):
        command.add_argument("name")
        command.add_argument("source")
        command.add_argument("--task")
        command.add_argument("--choice", action="append", nargs=2, metavar=("NAME", "DESCRIPTION"))
    for command in (train, run, preview, assess, review, decide, guided):
        command.add_argument("--text-column", help="message or image path column")
        if command != run:
            command.add_argument("--label-column")
    sub.add_parser("recipes", help="show optional local engines and download sizes")
    fetch = sub.add_parser("fetch", help="download a pinned public checkpoint into a new directory")
    fetch.add_argument("engine", choices=["laya", "smolvlm"])
    fetch.add_argument("destination", type=Path)
    fetch.add_argument("--approve-download", dest="approved", action="store_true")
    skills = sub.add_parser("skills", help="search the pinned Hugging Face catalog offline")
    skills.add_argument("query", nargs="?", default="")
    export = sub.add_parser("export-skills", help="download original skill folders for manual use")
    export.add_argument("destination", type=Path)
    export.add_argument("names", nargs="+")
    export.add_argument("--approve-download", action="store_true")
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
    print(f"\nProcessed {batch['rows']} new messages. Check {batch['needs_review']} by hand.")
    print(f"  Results: {root / batch['file']}")
    print(f"  Model:   {root / model['folder']}")
    print(f"  Open in a browser: {root / model['browser']}\n")
    print(result["note"])


def _try_messages(ws: Workspace, trained: dict) -> None:
    _, model = workflow.load_model(ws, trained["name"], trained["version"])
    print("\nTry the saved model. Categories: " + ", ".join(model["labels"]))
    print('For example: "How can I change my PIN?"')
    print("Use made-up messages, not account details. Press Return on a blank line to finish.")
    while True:
        try:
            message = input("\nMessage: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not message:
            return
        decision = predict(model, message)
        if decision["review"]:
            print("Check by hand. There isn't enough evidence to sort this one.")
        else:
            print("Suggested category: " + decision["label"])


def main() -> int:
    parser = _parser()
    args = vars(parser.parse_args())
    root = args.pop("workspace")
    action = args.pop("action")
    as_json = args.pop("json")
    interactive = args.pop("interactive", False)
    if interactive and as_json:
        parser.error("Use either --json or --interactive, not both.")
    if action in ("recipes", "skills", "fetch", "export-skills"):
        if action == "export-skills" and not args.pop("approve_download"):
            parser.error("Inspect the catalog first, then add --approve-download to export.")
        operation = {
            "recipes": hf_models.catalog,
            "skills": hf_skills.catalog,
            "fetch": hf_models.fetch,
            "export-skills": hf_skills.export_skills,
        }[action]
        try:
            print(json.dumps(operation(**args), ensure_ascii=False, indent=2))
            return 0
        except KnackError as exc:
            print(f"Knack: {exc}", file=sys.stderr)
            return 2
    if choices := args.pop("choice", None):
        if len(dict(choices)) != len(choices):
            parser.error("Give every choice a different name.")
        args["criteria"] = dict(choices)
    if root is None:
        if action != "demo":
            parser.error("Choose --workspace FOLDER or set KNACK_WORKSPACE.")
        root = Path.cwd() / "Knack Demo"
        try:
            root.mkdir(mode=0o700, exist_ok=True)
        except OSError:
            parser.error("Choose a writable folder for the demo with --workspace FOLDER.")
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
            "assess": workflow.assess_saved,
            "review": sources.prepare_review,
            "import-review": sources.import_review,
            "decide": system_one.decide,
            "guided-review": system_one.review,
        }[action]
        result = command(ws, **args)
        if action in ("review", "guided-review"):
            result["next"] = (
                "Open the review file relative to your workspace. Fill only decision cells and "
                f"save in place. Then use import-review {result['review_id']} in the same workspace."
            )
        if action in ("review", "guided-review", "import-review"):
            result["next"] += (
                f" For this decision, use --review-scope {result['review_scope']} "
                "on subsequent review, preview, train or assess commands."
            )
        training = result.get("training", result)
        if training.get("status") == "saved":
            training["next"] = (
                f"In this workspace, use run {training['name']} NEW_FILE with a different file. "
                "Check flagged rows yourself."
            )
        if not as_json and action == "demo" and "batch" in result:
            _print_demo(result, root)
            if interactive:
                _try_messages(ws, result["training"])
        else:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        status = training.get("status")
        return 1 if status in ("more_labels_needed", "target_missed") else 0
    except KnackError as exc:
        print(f"Knack: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
