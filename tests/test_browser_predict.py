import csv
import importlib.util
import json
import math
import shutil
import subprocess
import sys
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from knack import learning
from knack.errors import KnackError
from knack.predict import _features, predict

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "knack"
SCRIPT = PACKAGE / "web" / "predict.js"
NODE_RUNNER = """
const fs = require("node:fs");
const vm = require("node:vm");
const code = fs.readFileSync(process.argv[1], "utf8");
const context = {input: fs.readFileSync(0, "utf8")};
new vm.Script(code).runInNewContext(context);
const results = new vm.Script(`
  "use strict";
  JSON.parse(input).map(([model, texts]) => {
    Object.freeze(model.labels);
    Object.freeze(model.bias);
    Object.values(model.weights).forEach(Object.freeze);
    Object.freeze(model.weights);
    Object.freeze(model);
    return texts.map(text => {
      try {
        return predict(model, text);
      } catch (error) {
        if (!(error instanceof TypeError)) throw error;
        return {error: error.message};
      }
    });
  });
`).runInContext(context);
process.stdout.write(JSON.stringify(results));
"""


@pytest.fixture(scope="module")
def node() -> str:
    path = shutil.which("node")
    if path is None:
        pytest.skip("Node is required to run the classic-script parity checks")
    return path


def _run(node: str, cases: Sequence[tuple[dict, Sequence[str | None]]]) -> list[list[dict]]:
    result = subprocess.run(
        [node, "-e", NODE_RUNNER, str(SCRIPT)],
        input=json.dumps(cases, allow_nan=False),
        capture_output=True,
        encoding="utf-8",
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _check_parity(node: str, cases: list[tuple[dict, list[str]]]) -> list[list[dict]]:
    batches = _run(node, cases)
    for (model, texts), batch in zip(cases, batches, strict=True):
        for text, actual in zip(texts, batch, strict=True):
            expected = predict(model, text)
            assert actual.keys() == expected.keys()
            assert actual["label"] == expected["label"], (text, actual, expected)
            assert actual["review"] is expected["review"], (text, actual, expected)
            assert actual["score"] == pytest.approx(expected["score"], rel=0, abs=2e-15), text
    return batches


def _sample_rows(name: str) -> list[dict[str, str]]:
    with (PACKAGE / "samples" / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_every_public_sample_matches_each_recipe(
    node: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    history, inbox = _sample_rows("history.csv"), _sample_rows("inbox.csv")
    assert (len(history), len(inbox)) == (443, 12)
    models: list[dict] = []
    evaluate = learning._evaluate

    def record(model: dict, rows: list[tuple[str, str]]) -> dict:
        models.append(model)
        return evaluate(model, rows)

    # Each candidate goes through validation before the winning model goes to test.
    monkeypatch.setattr(learning, "_evaluate", record)
    _, report = learning.fit([(row["text"], row["label"]) for row in history])
    recipes = ["builtin-binary", "builtin-ngrams"]
    if importlib.util.find_spec("tuiml") is not None:
        recipes.append("tuiml-ngrams")
    assert [candidate["name"] for candidate in report["candidates"]] == recipes
    texts = [row["text"] for row in history + inbox]
    _check_parity(node, [(model, texts) for model in models[: len(recipes)]])


def _model(weights: dict[str, list[float]], **overrides: Any) -> dict:
    return {
        "format": "knack-text-v1",
        "labels": ["__proto__", "constructor"],
        "features": "binary",
        "bias": [0, 0],
        "weights": weights,
        **overrides,
    }


def test_normalization_casefold_and_word_runs(node: str) -> None:
    texts = [
        "cafe\u0301_Café ＡＢＣ ﬃ Straße STRAẞE İIı K Ⅷ",
        "λέξη ΜΆΪΟΣ ΟΣ ος ᾈ ᾷ ᾶ ῒ Α\u0345 \u0345",
        "Ꭰꭰ ᏸᏰ ᲀᲃ Ꙋ 𐐀𐐨 𞠁",
        "العَرَبِيَّة １２３ ١٢٣ ½ ㊿ 一二 日本語",
        "हिन्दी ไทย naïve_Ĉa 🍉\u200d🦉 a\u200cb\nB \u0301",
        "A\x00B A\ud800B \udfff \u2028 你好",
    ]
    # Check every fold where lower() differs after NFKC, not just common ones.
    for cp in range(sys.maxunicode + 1):
        char = chr(cp)
        if char.lower() != char.casefold() and unicodedata.normalize("NFKC", char) == char:
            texts.append(f"start:{char}:end")
    cases = []
    for text in texts:
        counts = _features(text, "ngrams")
        # Make every expected unigram and ordered bigram affect the score.
        divisor = counts.total() * (len(counts) + 1)
        weights = {term: [2 * i / divisor, 0] for i, term in enumerate(counts, 1)}
        cases.append((_model(weights, features="ngrams"), [text]))
    _check_parity(node, cases)


def test_unknowns_own_weights_ties_and_feature_counts(node: str) -> None:
    weights = {"constructor": [-2, 0], "proto": [0, -2], "7 7": [-3, 0], "7": [0, -2]}
    texts = ["", "_!😀", "unseen unseen", "constructor", "__proto__", "7 7", "7 7 7"]
    cases = [(_model(weights, features=mode), texts) for mode in ("binary", "ngrams")]
    # Object.prototype.constructor is not a vocabulary entry in this model.
    cases.append((_model({}, bias=[-30, 0]), ["constructor", "CONSTRUCTOR __proto__"]))
    # Insertion order matters: numeric-looking keys would be reordered in a plain object.
    cases.append((_model({"2": [0, 1e6], "3": [0, -1e6], "1": [0, 5e-11]}), ["2 3 1"]))
    binary, ngrams, missing, ordered = _check_parity(node, cases)
    assert binary[0] == {"label": "__proto__", "score": 0.5, "review": True}
    assert binary[3]["label"] == "constructor" and not binary[3]["review"]
    assert binary[4]["label"] == "__proto__" and not binary[4]["review"]
    assert ngrams[-1]["score"] < ngrams[-2]["score"] < binary[-1]["score"]
    assert all(item["score"] > 0.99 and item["review"] for item in missing)
    assert ordered[0]["label"] == "constructor"


def test_reports_invalid_inputs_like_python(node: str) -> None:
    cases = [
        (_model({}, format="unsupported"), ["cue"]),
        (_model({"cue": [0, 1e7]}), ["cue"]),
        (_model({}), [None]),
    ]
    for (model, [text]), [result] in zip(cases, _run(node, cases), strict=True):
        with pytest.raises(KnackError) as error:
            predict(model, text)
        assert result == {"error": str(error.value)}


def test_review_thresholds(node: str) -> None:
    margin = math.log(5)
    log_odds = math.log(0.70 / 0.30)
    cases = [(_model({"cue": [0, -2]}), ["cue", "cue unseen unseen", "cue unseen another"])]
    cases.extend(
        (_model({"cue": [difference, 0]}), ["cue"])
        for difference in (math.nextafter(margin, 0), margin, math.nextafter(margin, math.inf))
    )
    cases.extend(
        (_model({"cue": [0, -2]}, bias=[log_odds + offset, 2]), ["cue"])
        for offset in (-1e-12, 0, 1e-12)
    )
    # A strong bigram supports the winner without counting toward word coverage.
    cases.append(
        (
            _model({"red blue": [0, -2], "red": [0, 0]}, features="ngrams"),
            ["red blue", "red blue green"],
        )
    )
    batches = _check_parity(node, cases)
    assert [[item["review"] for item in batch] for batch in batches] == [
        [False, False, True],
        [True],
        [False],
        [False],
        [True],
        [False],
        [False],
        [False, True],
    ]
