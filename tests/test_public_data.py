"""Public catalogs are vocabulary hints. Only an explicit, verified download can train."""

import asyncio
import hashlib
import json
import sys
from copy import deepcopy

import pytest
from test_mcp import call, connect

from knack import cli, datasets, hf_datasets, public_data, sources, workflow
from knack.errors import KnackError
from knack.files import Workspace


def test_plain_requests_suggest_labels_but_never_choose_them(monkeypatch):
    monkeypatch.setattr(hf_datasets, "_get", lambda *a, **kw: pytest.fail("network"))
    for query, key, labels in [
        (
            "Sort pending transfers, declined transfers and transfer fees",
            "banking77",
            {"declined_transfer", "pending_transfer", "transfer_fee_charged"},
        ),
        (
            "Separate declined bank transfers, card payments and cash withdrawals",
            "banking77",
            {"declined_card_payment", "declined_transfer", "declined_cash_withdrawal"},
        ),
        (
            "Directions, rides, traffic, weather and booking a restaurant",
            "snips_built_in_intents",
            {
                "GetDirections",
                "RequestRide",
                "GetTrafficInformation",
                "GetWeather",
                "BookRestaurant",
            },
        ),
        (
            "Sort poetry into neutral, positive, negative or mixed",
            "poem_sentiment",
            {"positive", "negative", "no_impact", "mixed"},
        ),
    ]:
        result = datasets.find("CONFIDENTIAL " + query)
        match = result["public_datasets"][0]
        assert match["key"] == key and result["suggested_queries"][0] == key
        assert set(match["matching_labels"]) == labels <= set(match["available_labels"])
        assert not match["scope_warning"] and "CONFIDENTIAL" not in json.dumps(result)
    assert not datasets.find("pending transfers")["bundled"]
    assert not datasets.find("SMS spam")["public_datasets"]
    assert not datasets.find("estimate paint drying time")["public_datasets"]
    policy = datasets.find("Which card refunds are eligible under my policy?")
    assert not policy["bundled"] and "banking77" not in policy["suggested_queries"]
    warning = policy["public_datasets"][0]
    assert warning["scope_warning"] and not warning["matching_labels"]
    assert datasets.find("classify audio recordings of voice requests")["public_datasets"][0][
        "scope_warning"
    ]


@pytest.mark.parametrize(
    "overrides",
    [
        {"approved": "yes"},
        {"approved": False},
        {"license_id": "unlisted"},
        {"dataset": "user/repo"},
        {"labels": None},
        {"labels": ["declined_transfer"] * 2},
        {"labels": ["declined_transfer", "not_real"]},
        {"labels": ["declined_transfer"]},
        {"all_labels": True},
        {"with_test": 1},
        {"min_f1": float("nan")},
        {"name": "../outside"},
        {"dataset": "poem_sentiment", "labels": ["mixed", "positive"], "with_test": True},
        {
            "dataset": "snips_built_in_intents",
            "license_id": "cc0-1.0",
            "labels": ["GetDirections", "BookRestaurant"],
            "with_test": True,
        },
    ],
)
def test_all_public_choices_are_explicit_before_contact(tmp_path, overrides, monkeypatch):
    monkeypatch.setattr(hf_datasets, "_get", lambda *a, **kw: pytest.fail("network"))
    options = {
        "name": "sort",
        "dataset": "banking77",
        "license_id": "cc-by-4.0",
        "labels": ["declined_transfer", "pending_transfer"],
        "approved": True,
    }
    with pytest.raises(KnackError):
        datasets.train_public(Workspace(tmp_path), **(options | overrides))
    assert not list(tmp_path.iterdir())


def test_public_default_requires_pretrained_setup_before_downloading(tmp_path, monkeypatch):
    monkeypatch.delenv("KNACK_LAYA_DIR", raising=False)
    monkeypatch.delenv("KNACK_SMOLVLM_DIR", raising=False)
    monkeypatch.setattr(hf_datasets, "_get", lambda *a, **kw: pytest.fail("network"))
    with pytest.raises(KnackError, match="No configured pretrained"):
        datasets.train_public(
            Workspace(tmp_path),
            "sort",
            "banking77",
            license_id="cc-by-4.0",
            labels=["declined_transfer", "pending_transfer"],
            approved=True,
        )
    assert not list(tmp_path.iterdir())


@pytest.fixture
def hub(monkeypatch):
    # Substitute a small local JSONL hub at the HTTP boundary. Real metadata parser,
    # digest verification, label projection, training and fresh assessment.
    def make(*, bad_train=False, reverse_test=False):
        files = {}
        names = ["fruit", "tools", "cars"]
        words = ["sunny orange orchard", "hammer saw drill", "minivan sedan wheels"]
        for part in ("train", "test"):
            rows = []
            for label, word in enumerate(words):
                for i in range(20):
                    text = f"{word} {part} {i}"
                    if bad_train and part == "train":
                        text = f"unknown {label * 20 + i}"
                    if reverse_test and part == "test" and label < 2:
                        text = f"{words[1 - label]} {part} {i}"
                    rows.append(json.dumps({"text": text, "label": label}) + "\n")
            files[part] = "".join(rows).encode()
        entry = {
            "id": "example/intents",
            "revision": "a" * 40,
            "license": "cc0-1.0",
            "scope": "test",
            "labels": names,
            "text_column": "text",
            "label_column": "label",
            "files": {
                part: {
                    "path": part + ".jsonl",
                    "bytes": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }
                for part, raw in files.items()
            },
        }
        meta = {
            "id": entry["id"],
            "sha": entry["revision"],
            "license": entry["license"],
            "cardData": {
                "dataset_info": {
                    "features": [
                        {"name": "text", "dtype": "string"},
                        {"name": "label", "dtype": {"class_label": {"names": names.copy()}}},
                    ]
                }
            },
            "siblings": [
                {
                    "rfilename": info["path"],
                    "size": info["bytes"],
                    "lfs": {"sha256": info["sha256"]},
                }
                for info in entry["files"].values()
            ],
        }
        requested = []

        def get(target, token, *, limit, cache_path=None):
            assert token is None and "CONFIDENTIAL" not in target
            if target.startswith("/api/"):
                assert (
                    target
                    == f"/api/datasets/example/intents/revision/{entry['revision']}?blobs=true"
                )
                return sources.encode(meta)
            part = target.split("/")[-1].split(".")[0]
            assert target == f"/datasets/example/intents/resolve/{entry['revision']}/{part}.jsonl"
            assert limit == entry["files"][part]["bytes"]
            requested.append(part)
            return files[part]

        monkeypatch.setenv("HF_TOKEN", "CONFIDENTIAL")
        monkeypatch.setattr(hf_datasets, "_get", get)
        monkeypatch.setattr(public_data, "catalog", lambda: {"fixture": deepcopy(entry)})
        return meta, files, requested

    return make


def run_public(tmp_path, monkeypatch, *args):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "knack",
            "--workspace",
            str(tmp_path),
            "--json",
            "train-public",
            "CONFIDENTIAL",
            "fixture",
            "--backend",
            "builtin",
            "--license",
            "cc0-1.0",
            "--approve-download",
            "--labels",
            "fruit",
            "tools",
            *args,
        ],
    )
    return cli.main()


def test_one_step_filters_before_training_and_assesses_only_passing_candidates(
    hub, tmp_path, monkeypatch, capsys
):
    _, _, requested = hub()
    assert run_public(tmp_path, monkeypatch, "--with-test") == 0
    result = json.loads(capsys.readouterr().out)
    assert requested == ["train", "test"] and result["independent_check"] == "passed"
    assert result["import"]["original_rows"] == 60 and result["import"]["rows"] == 40
    assert result["test_import"]["usage"] == "evaluate"
    fit = result["training"]
    assert fit["activation"] == "candidate" and fit["min_f1"] == 0.8
    assert (tmp_path / fit["browser"]).is_file()
    assert result["assessment"]["version"] == fit["version"]
    assert result["assessment"]["tested"] == 40
    ws = Workspace(tmp_path)
    assert not workflow.list_models(ws)["models"][0]["active"]
    _, model = workflow.load_model(ws, fit["name"], fit["version"])
    assert model["labels"] == ["fruit", "tools"]
    with pytest.raises(KnackError, match="training split"):
        workflow.fit_and_evaluate(ws, "bad", "Test", result["test_import"]["source"])
    report = json.loads(ws.load(fit["report"]))
    assert report["public_dataset"]["original_labels"] == model["labels"]
    assert json.loads(ws.load(result["assessment"]["report"]))["public_dataset"]["split"] == "test"


def test_failed_gate_never_requests_separate_file(hub, tmp_path, monkeypatch, capsys):
    _, _, requested = hub(bad_train=True)
    assert run_public(tmp_path, monkeypatch, "--with-test") == 1
    result = json.loads(capsys.readouterr().out)
    assert result["training"]["status"] == "target_missed"
    assert result["independent_check"] == "not_run" and requested == ["train"]
    assert not workflow.list_models(Workspace(tmp_path))["models"]


def test_no_implicit_external_check_or_activation(hub, tmp_path):
    _, _, requested = hub()
    result = datasets.train_public(
        Workspace(tmp_path),
        "pilot",
        "fixture",
        backend="builtin",
        license_id="cc0-1.0",
        all_labels=True,
        approved=True,
    )
    assert requested == ["train"] and result["independent_check"] == "not_requested"
    assert result["training"]["activation"] == "candidate" and len(result["labels"]) == 3


@pytest.mark.parametrize("corrupt", [False, True])
def test_independent_failure_is_visible_and_never_switches(
    hub, tmp_path, monkeypatch, capsys, corrupt
):
    _, files, _ = hub(reverse_test=True)
    if corrupt:
        files["test"] += b"corrupt"
    ws = Workspace(tmp_path)
    active = workflow.fit_and_evaluate(
        ws, "confidential", "Keep me", sources.HISTORY, backend="builtin"
    )
    assert run_public(tmp_path, monkeypatch, "--with-test") == 1
    result = json.loads(capsys.readouterr().out)
    assert result["training"]["status"] == "saved"
    assert result["independent_check"] == ("unavailable" if corrupt else "target_missed")
    assert workflow.list_models(ws)["models"][0]["version"] == active["version"]


@pytest.mark.parametrize("mutation", ["classes", "bytes", "sha", "gated", "changed", "payload"])
def test_pins_enforced_before_use(hub, tmp_path, monkeypatch, mutation):
    meta, files, requested = hub()
    if mutation == "classes":
        meta["cardData"]["dataset_info"]["features"][1]["dtype"]["class_label"]["names"].reverse()
    elif mutation == "bytes":
        meta["siblings"][0]["size"] += 1
    elif mutation == "gated":
        meta["gated"] = True
    elif mutation == "sha":
        meta["siblings"][0]["lfs"]["sha256"] = "b" * 64
    elif mutation == "changed":
        get = hf_datasets._get

        def swap(*args, **kwargs):
            data = get(*args, **kwargs)
            meta["license"] = "other"
            return data

        monkeypatch.setattr(hf_datasets, "_get", swap)
    else:
        files["train"] = b"wrong bytes"
    assert run_public(tmp_path, monkeypatch) == 2
    assert requested == (["train"] if mutation == "payload" else [])
    assert not list(tmp_path.iterdir())


def test_real_mcp_catalog_only_discloses_pinned_originals(tmp_path):
    ws = Workspace(tmp_path)
    entry = public_data.catalog()["banking77"]
    original = ["declined_transfer", "pending_transfer"]
    mapping = {label: f"CONFIDENTIAL {j}" for j, label in enumerate(original)}
    payload = b"".join(
        json.dumps({"text": f"CONFIDENTIAL {j}", "label": value}).encode() + b"\n"
        for j, value in enumerate(mapping.values())
    )
    # Synthetic saved snapshots exercise the MCP read boundary, not Hub acquisition.
    record = {
        "repo": entry["id"],
        "revision": entry["revision"],
        "license": entry["license"],
        "usage": "train",
        "text_column": "text",
        "label_column": "label",
        "label_map": mapping,
        **entry["files"]["train"],
        "class_names": entry["labels"],
        "snapshot_sha256": hashlib.sha256(payload).hexdigest(),
    }

    async def exercise():
        async with connect(tmp_path) as client:
            for changes in [
                {},
                {"repo": "CONFIDENTIAL"},
                {"sha256": "wrong"},
                {"label_map": {"CONFIDENTIAL": "CONFIDENTIAL"}},
                {"class_names": ["CONFIDENTIAL"]},
            ]:
                version = sources.stamp()
                folder = f".knack/datasets/{version}"
                ws.save(f"{folder}/rows.jsonl", payload)
                ws.save(f"{folder}/source.json", sources.encode(record | changes))
                result = await call(client, "preview", source="dataset:" + version)
                assert set(result["labels"]) == {"Category 1", "Category 2"}
                if changes:
                    assert "public_dataset" not in result
                else:
                    info = result["public_dataset"]
                    assert info["original_labels"] == original and info["renamed"]
                    assert info["id"] == entry["id"] and info["license"] == "cc-by-4.0"

    asyncio.run(exercise())
