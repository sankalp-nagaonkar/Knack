"""Command line for demos, automation and client-independent batch use."""

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

from . import (
    benchmark,
    datasets,
    experiments,
    hf_models,
    hf_skills,
    recipes,
    sources,
    system_one,
    tuning,
    workflow,
)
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
    train.add_argument(
        "--backend",
        choices=recipes.BACKENDS,
        default=recipes.DEFAULT,
        help="default: pretrained (frozen first, then LoRA if needed); auto is compact only",
    )
    train.add_argument(
        "--epochs", type=int, default=1, help="adapter passes; see recipes for limits"
    )
    demo.add_argument("--backend", choices=recipes.COMPACT, default="auto")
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
    tune = sub.add_parser("fine-tune", help="continue a saved model or adapter; keep the original")
    tune.add_argument("name")
    tune.add_argument("source", help="new verified labels for the same categories")
    tune.add_argument("--version", help="pin the parent version (otherwise active)")
    tune.add_argument("--epochs", type=int, help="passes; see recipes for defaults and limits")
    tune.add_argument(
        "--min-f1", type=float, help="default: inherit parent goal; 0.8 on 0.2 models"
    )
    tune.add_argument(
        "--check-source",
        help="separate representative verified examples, 10 fresh per category; required for small or single-category updates",
    )
    compare = sub.add_parser("benchmark", help="measure frozen models on the same new examples")
    compare.add_argument("source")
    compare.add_argument("models", nargs="+", help="one to five names or name@VERSION")
    compare.add_argument("--repeats", type=int, default=1, help="1 to 5 timed batch runs")
    use = sub.add_parser("use-version", help="select an earlier default without deleting anything")
    use.add_argument("name")
    use.add_argument("version")
    for command in (train, preview, review, assess, tune, compare):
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
        command.add_argument("--version", help="reuse a pinned prompt instead of the latest")
        command.add_argument("--choice", action="append", nargs=2, metavar=("NAME", "DESCRIPTION"))
    for command in (train, run, preview, assess, review, decide, guided, tune, compare):
        command.add_argument("--text-column", help="message or image path column")
        if command != run:
            command.add_argument("--label-column")
    sub.add_parser(
        "experiment", help="run a reviewed local JSON plan and log evidence"
    ).add_argument("plan")
    sub.add_parser("recipes", help="show optional local engines and download sizes")
    fetch = sub.add_parser("fetch", help="download a pinned public checkpoint into a new directory")
    fetch.add_argument("engine", choices=tuple(hf_models.ENV))
    fetch.add_argument("destination", type=Path)
    fetch.add_argument("--approve-download", dest="approved", action="store_true")
    skills = sub.add_parser("skills", help="search the pinned Hugging Face catalog offline")
    skills.add_argument("query", nargs="?", default="")
    export = sub.add_parser("export-skills", help="download original skill folders for manual use")
    export.add_argument("destination", type=Path)
    export.add_argument("names", nargs="+")
    export.add_argument("--approve-download", action="store_true")
    find = sub.add_parser(
        "datasets", help="suggest data locally, or search public Hub metadata with --online"
    )
    find.add_argument("query")
    find.add_argument(
        "--online", action="store_true", help="send this public phrase to Hugging Face"
    )
    find.add_argument("--limit", type=int, default=5)
    inspect = sub.add_parser(
        "inspect-dataset", help="check the license, classes and pinned file sizes online"
    )
    inspect.add_argument("--online", action="store_true", dest="approved")
    download = sub.add_parser("import-dataset", help="verify and import one approved Hub split")
    for command in (inspect, download):
        command.add_argument("repo")
        command.add_argument("revision", help="full commit from datasets --online")
    for command in (find, inspect, download):
        command.add_argument(
            "--use-hf-token",
            action="store_true",
            help="opt into a read-only HF_TOKEN or hidden local prompt for restricted access; never paste in chat",
        )
    download.add_argument("path", help="file path from inspect-dataset")
    download.add_argument(
        "--license",
        dest="license_id",
        required=True,
        help="confirm permission for your use; exact license from metadata, or unlisted after separate verification",
    )
    download.add_argument(
        "--usage",
        choices=("train", "evaluate"),
        default="evaluate",
        help="train only for a training split with verified labels",
    )
    download.add_argument("--text-column", default="text")
    download.add_argument("--label-column", default="label")
    download.add_argument(
        "--select",
        nargs=2,
        action="append",
        metavar=("ORIGINAL", "NAME"),
        help="keep and rename one original category; repeat for each",
    )
    download.add_argument("--approve-download", action="store_true", dest="approved")
    public = sub.add_parser(
        "train-public", help="import approved public labels and test a candidate locally"
    )
    public.add_argument("name", help="short model name")
    public.add_argument("dataset", help="pinned public dataset key from knack datasets")
    public.add_argument(
        "--license", dest="license_id", required=True, help="confirm the listed license"
    )
    selection = public.add_mutually_exclusive_group(required=True)
    selection.add_argument("--labels", nargs="+", help="keep just these exact original class names")
    selection.add_argument(
        "--all-labels", action="store_true", help="use the complete list of classes"
    )
    public.add_argument(
        "--backend",
        choices=(recipes.DEFAULT, *recipes.pretrained_text(), "builtin"),
        default=recipes.DEFAULT,
    )
    public.add_argument("--min-f1", type=float, default=0.8)
    public.add_argument(
        "--with-test",
        action="store_true",
        help="also download and check the pinned independent split if the internal test passes",
    )
    public.add_argument("--approve-download", action="store_true", dest="approved")
    sub.add_parser("decisions", help="list saved frozen prompt versions").add_argument(
        "name", nargs="?"
    )
    models = sub.add_parser("models", help="list active models or versions of one model")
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
    if model["activation"] == "candidate":
        print(f"No default changed. To reuse this demo, specify --version {model['version']}.")
    print(f"\nProcessed {batch['rows']} new messages. Check {batch['needs_review']} by hand.")
    print(f"  Results: {root / batch['file']}")
    print(f"  Model:   {root / model['folder']}")
    print(f"  Open in a browser: {root / model['browser']}\n")
    print(result["note"])


def _print_public(result: dict, root: Path) -> None:
    fit = result["training"]
    data = result["import"]
    print(f"{result['dataset']} ({result['license']}) · {data['rows']} rows · {data['source']}")
    if fit["status"] != "saved":
        print("No model saved.", fit.get("reason", ""), fit["next"])
        if "report" in fit:
            print("Report:", root / fit["report"])
        return
    print(f"Candidate: {fit['name']}@{fit['version']}. No default changed.")
    for title, count, score in [("Internal test", fit["split"]["test"], fit["test"])] + (
        [("Independent test", result["assessment"]["tested"], result["assessment"]["test"])]
        if "assessment" in result
        else []
    ):
        auto = score["auto_sorted"]
        print(
            f"{title}: {round(count * score['accuracy'])}/{count} correct, "
            f"macro F1 {score['macro_f1']:.3f}. Review {count - auto}; "
            f"{score['auto_errors']} mistakes among {auto} automatic decisions."
        )
    if "assessment" in result:
        print("Independent report:", root / result["assessment"]["report"])
    if result["independent_check"] == "target_missed":
        print("Independent check failed. Do not switch to this candidate.")
    elif "assessment" not in result:
        print(
            "No independent score.", result.get("reason", "Check on representative new examples.")
        )
    if "browser" in fit:
        print("Open offline:", root / fit["browser"])
    else:
        print("Local model folder:", root / fit["folder"])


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


def _read_token() -> str:
    import getpass

    token = os.environ.get("HF_TOKEN")
    if not token and sys.stdin.isatty():
        import warnings

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", getpass.GetPassWarning)
                token = getpass.getpass(
                    "Local Hugging Face read token (hidden, never send in chat): "
                )
        except (getpass.GetPassWarning, OSError, EOFError, KeyboardInterrupt):
            token = None
    if not token:
        raise KnackError(datasets._AUTH)
    return token


def main() -> int:
    parser = _parser()
    args = vars(parser.parse_args())
    root = args.pop("workspace")
    action = args.pop("action")
    as_json = args.pop("json")
    interactive = args.pop("interactive", False)
    if interactive and as_json:
        parser.error("Use either --json or --interactive, not both.")
    if args.pop("use_hf_token", False):
        if not (args.get("online") or args.get("approved")):
            parser.error("Approve the online request before opting into authentication.")
        try:
            args["token"] = _read_token()
        except KnackError as exc:
            parser.error(str(exc))
    if action in ("recipes", "skills", "fetch", "export-skills", "datasets", "inspect-dataset"):
        if action == "export-skills" and not args.pop("approve_download"):
            parser.error("Inspect the catalog first, then add --approve-download to export.")
        operation = {
            "datasets": datasets.find,
            "inspect-dataset": datasets.inspect,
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
            "fine-tune": tuning.fine_tune,
            "use-version": workflow.use_version,
            "benchmark": benchmark.compare,
            "experiment": experiments.run,
            "import-dataset": datasets.import_dataset,
            "train-public": datasets.train_public,
            "run": workflow.run_saved,
            "decisions": system_one.list_decisions,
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
        if training.get("activation") == "candidate":
            training["next"] += (
                f" To try it once, use run {training['name']} NEW_FILE --version {training['version']}."
            )
        elif training.get("status") == "saved":
            training["next"] = (
                f"In this workspace, use run {training['name']} NEW_FILE with a different file. "
                "Check flagged rows yourself."
            )
        if not as_json and action == "train-public":
            _print_public(result, root)
        elif not as_json and action == "demo" and "batch" in result:
            _print_demo(result, root)
            if interactive:
                _try_messages(ws, result["training"])
        else:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        if result.get("independent_check") in ("target_missed", "unavailable"):
            return 1
        status = training.get("status")
        return 1 if status in ("more_labels_needed", "target_missed", "stopped") else 0
    except KnackError as exc:
        print(f"Knack: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
