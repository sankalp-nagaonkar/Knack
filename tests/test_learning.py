import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from knack import learning
from knack.errors import KnackError
from knack.learning import fit
from knack.predict import _features, predict


def examples(labels=("parcel", "refund"), count=12):
    return [
        (f"{label} {label} request item{label}{i}", label) for label in labels for i in range(count)
    ]


def test_builtin_binary_selects_smallest_and_keeps_deterministic_splits():
    rows = examples()
    repeated = ("  ＰＡＲＣＥＬ, parcel\nREQUEST ITEMPARCEL0!  ", " parcel ")
    model, report = fit(rows + [repeated], backend="builtin", min_f1=1.0)
    again, rerun = fit(list(reversed(rows)), backend="builtin", min_f1=1.0)
    assert model == again
    assert model is not None
    assert model["labels"] == ["parcel", "refund"]
    assert report["selected"] == rerun["selected"] == "builtin-binary"
    assert report["split"] == {"train": 16, "validation": 4, "test": 4}
    assert report["duplicates"] == 1
    assert report["test"]["macro_f1"] == report["test"]["accuracy"] == 1.0
    assert report["test"]["predict_ms"] >= 0
    assert len(report["candidates"]) == 2
    selected = report["candidates"][0]
    assert selected["size_bytes"] == len(json.dumps(model, separators=(",", ":")))
    assert selected["size_bytes"] < report["candidates"][1]["size_bytes"]
    assert all(item["fit_ms"] >= 0 for item in report["candidates"])
    serialized = json.dumps(report, allow_nan=False)
    assert "request" not in serialized and "itemparcel0" not in serialized
    assert "itemparcel0" not in model["weights"]
    assert predict(model, "refund refund") == predict(model, "REFUND, refund!")
    assert predict(model, "refund refund")["label"] == "refund"
    assert not predict(model, "refund refund")["review"]
    assert predict(model, "refund parcel")["review"]
    assert predict(model, "unseen tokens")["review"]
    assert predict(model, "")["review"]


def test_reported_size_matches_compact_utf8_export():
    model, report = fit(examples(("factură", "配送")), backend="builtin", min_f1=1.0)
    assert model is not None
    candidate = next(c for c in report["candidates"] if c["name"] == report["selected"])
    artifact = json.dumps(
        model, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()
    assert "配送".encode() in artifact
    assert len(artifact) == candidate["size_bytes"]
    assert len(json.dumps(model, separators=(",", ":")).encode()) > candidate["size_bytes"]


def test_review_even_on_high_scores_from_weak_or_unfamiliar_language():
    model = {
        "format": "knack-text-v1",
        "labels": ["a", "b"],
        "features": "binary",
        "bias": [0, 0],
        "weights": {"clear": [-0.1, -3], **{k: [-1, -2] for k in ("one", "two", "three")}},
    }
    assert not predict(model, "clear")["review"]
    for text in ["one two three", "clear unfamiliar topic"]:
        prediction = predict(model, text)
        assert prediction["score"] > 0.9 and prediction["review"]


def test_real_models_disagree_when_word_order_is_predictive():
    rows = [(f"lumen orbit serial{i}", "forward") for i in range(12)] + [
        (f"orbit lumen serial{i}", "reverse") for i in range(12)
    ]
    model, report = fit(rows, backend="builtin", min_f1=0.9)
    assert model is not None
    assert report["selected"] == "builtin-ngrams"
    scores = [c["validation"]["macro_f1"] for c in report["candidates"]]
    assert scores[0] < 0.9 and scores[1] == 1.0
    assert predict(model, "orbit lumen")["label"] == "reverse"


def test_multiclass_stratification_and_evidence():
    rows = examples(("parcel", "refund", "billing")) + [
        (f"billing billing extra{i}", "billing") for i in range(9)
    ]
    grouped, _ = learning._prepare(rows)
    train, validation, test = learning._split(grouped)
    assert Counter(label for _, label in train) == {"parcel": 8, "refund": 8, "billing": 13}
    texts = [{text for text, _ in part} for part in (train, validation, test)]
    assert len(set.union(*texts)) == sum(map(len, texts)) == len(rows)
    model, report = fit(rows, backend="builtin", min_f1=0.9)
    assert model is not None
    assert report["split"] == {"train": 29, "validation": 8, "test": 8}
    assert report["test"]["per_label"]["billing"]["support"] == 4
    for label in model["labels"]:
        assert report["test"]["per_label"][label]["recall"] == 1.0
        assert predict(model, f"{label} {label}")["label"] == label
    assert predict(model, "unknown")["review"]


def test_metrics_count_top_choice_errors_and_reviews_separately():
    model = {
        "format": "knack-text-v1",
        "labels": ["a", "b", "c"],
        "features": "binary",
        "bias": [0.0, 0.0, 0.0],
        "weights": {"cue": [-3.0, -0.1, -3.0]},
    }
    rows = [("unseen", "a"), ("cue", "a"), ("cue", "b"), ("unseen", "c")]
    metrics = learning._evaluate(model, rows)
    assert metrics["accuracy"] == metrics["review_rate"] == 0.5
    assert metrics["macro_f1"] == pytest.approx((0.5 + 2 / 3) / 3)
    assert metrics["per_label"]["a"]["recall"] == 0.5
    assert metrics["per_label"]["b"]["recall"] == 1.0
    assert metrics["per_label"]["c"]["precision"] == 0.0
    assert metrics["per_label"]["a"]["mistakes"] == metrics["per_label"]["a"]["reviewed"] == 1
    assert metrics["mistakes"] == [
        {"actual": "a", "predicted": "b", "count": 1},
        {"actual": "c", "predicted": "a", "count": 1},
    ]


@pytest.mark.parametrize("bad_partition", ["validation", "test"])
def test_minimum_blocks_release_without_a_second_holdout_attempt(monkeypatch, bad_partition):
    train = examples(count=6)

    def partition(tag):
        return [
            (f"{label} {label} {tag}{i}", other if tag == bad_partition else label)
            for label, other in [("parcel", "refund"), ("refund", "parcel")]
            for i in range(2)
        ]

    validation = partition("validation")
    test = partition("test")
    monkeypatch.setattr(learning, "_split", lambda _: (train, validation, test))
    evaluate = learning._evaluate
    tested = []

    def track(model, rows):
        if rows is test:
            tested.append(model["features"])
        return evaluate(model, rows)

    monkeypatch.setattr(learning, "_evaluate", track)
    model, report = fit(examples(), backend="builtin", min_f1=0.9)
    assert model is report["selected"] is None
    if bad_partition == "validation":
        assert report["test"] is None
        assert tested == []
    else:
        assert tested == ["binary"]
        assert report["test"]["macro_f1"] == 0.0
        assert report["test"]["per_label"]["parcel"]["recall"] == 0.0


def test_no_signal_is_not_released_even_at_zero_minimum():
    rows = [(f"unique{i}", "a" if i < 10 else "b") for i in range(20)]
    model, report = fit(rows, backend="builtin")
    assert model is report["selected"] is report["test"] is None
    assert all(c["validation"]["review_rate"] == 1.0 for c in report["candidates"])


@pytest.mark.parametrize("threshold", [-0.01, 1.01, float("nan"), True, "0.4"])
def test_invalid_threshold(threshold):
    with pytest.raises(KnackError, match="between 0 and 1"):
        fit(examples(), min_f1=threshold)


def test_invalid_examples_and_conflicts_are_reported_without_values():
    with pytest.raises(KnackError, match="2 to 100"):
        fit(examples(("parcel",)), backend="builtin")
    with pytest.raises(KnackError, match="10 unique"):
        fit(examples(count=9) * 2, backend="builtin")
    with pytest.raises(KnackError, match="nonblank"):
        fit([(" ", "a")], backend="builtin")
    with pytest.raises(KnackError, match="different labels") as error:
        fit(examples() + [("PARCEL parcel request itemparcel0.", "secret")], backend="builtin")
    assert "secret" not in str(error.value)
    with pytest.raises(KnackError, match="auto, builtin or tuiml"):
        fit(examples(), backend="unknown")
    with pytest.raises(KnackError, match="valid Unicode"):
        fit([("text", "\ud800")], backend="builtin")


def test_optional_backend_missing_falls_back_only_for_auto(monkeypatch):
    calls = []

    def missing():
        calls.append(True)
        raise ImportError("internal path")

    monkeypatch.setattr(learning, "_load_tuiml", missing)
    model, _ = fit(examples(), backend="builtin")
    assert model is not None and not calls
    model, report = fit(examples(), backend="auto")
    assert model is not None and calls
    assert {c["backend"] for c in report["candidates"]} == {"builtin"}
    with pytest.raises(KnackError, match="Install the tuiml extra") as error:
        fit(examples(), backend="tuiml")
    assert "internal path" not in str(error.value)


def _check_standalone(model, tmp_path):
    runner = tmp_path / "predict.py"
    runner.write_bytes((Path(learning.__file__).with_name("predict.py")).read_bytes())
    artifact = tmp_path / "model.json"
    artifact.write_text(json.dumps(model, allow_nan=False), encoding="utf-8")
    text = "refund refund"
    cmd = [sys.executable, "-I", "-S", str(runner), str(artifact), text]
    completed = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True, check=True)
    assert json.loads(completed.stdout) == predict(model, text)
    artifact.write_text('{"format":"unsupported"}', encoding="utf-8")
    rejected = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True, check=False)
    assert rejected.returncode != 0 and "Invalid or unsupported model" in rejected.stderr
    assert "Traceback" not in rejected.stderr


def test_portable_builtin(tmp_path):
    model, _ = fit(examples(), backend="builtin")
    _check_standalone(model, tmp_path)
    with pytest.raises(KnackError, match="unsupported model"):
        predict({}, "text")
    with pytest.raises(KnackError, match="message as text"):
        predict(model, None)


def test_actual_tuiml_export_matches_native_scores_and_runs_standalone(monkeypatch, tmp_path):
    np = pytest.importorskip("numpy")
    bayesian = pytest.importorskip("tuiml.algorithms.bayesian")
    trained = []

    class Observed(bayesian.NaiveBayesMultinomialClassifier):
        def fit(self, features, labels):
            trained.append(self)
            return super().fit(features, labels)

    monkeypatch.setattr(learning, "_load_tuiml", lambda: (np, Observed))
    model, report = fit(examples(("parcel", "refund", "billing")), backend="tuiml", min_f1=0.9)
    assert model is not None
    assert report["selected"] == "tuiml-ngrams"
    assert trained[0].class_count_.tolist() == [8, 8, 8]
    for text in ("parcel parcel", "refund refund", "billing request", "nonsense"):
        counts = _features(text, model["features"])
        features = np.array([[counts[term] for term in model["weights"]]])
        native = trained[0].predict_proba(features)[0]
        portable = predict(model, text)
        assert portable["label"] == model["labels"][int(native.argmax())]
        assert portable["score"] == pytest.approx(float(native.max()), abs=1e-9)
    _check_standalone(model, tmp_path)
    _, combined = fit(examples(), backend="auto")
    assert [c["backend"] for c in combined["candidates"]] == ["builtin", "builtin", "tuiml"]


def test_actual_tuiml_trains_across_multiple_bounded_batches(monkeypatch):
    np = pytest.importorskip("numpy")
    bayesian = pytest.importorskip("tuiml.algorithms.bayesian")
    trained = []
    batch_sizes = []

    class Observed(bayesian.NaiveBayesMultinomialClassifier):
        def fit(self, features, labels):
            trained.append(self)
            batch_sizes.append(len(features))
            return super().fit(features, labels)

        def partial_fit(self, features, labels):
            batch_sizes.append(len(features))
            return super().partial_fit(features, labels)

    monkeypatch.setattr(learning, "_load_tuiml", lambda: (np, Observed))
    model, report = fit(examples(count=430), backend="tuiml", min_f1=1.0)
    assert model is not None
    assert report["split"]["train"] == 516
    assert batch_sizes == [2, 512, 2]
    assert trained[0].class_count_.tolist() == [258, 258]
