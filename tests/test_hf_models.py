import hashlib
import io
import json
import urllib.request

import pytest

from knack import hf_models
from knack.errors import KnackError


def test_catalog_is_offline_and_omits_local_paths(monkeypatch):
    monkeypatch.setenv("KNACK_LAYA_DIR", "/private/token-name")
    result = hf_models.catalog()
    assert "token-name" not in json.dumps(result)
    assert {row["name"]: row["download_bytes"] for row in result["engines"]} == {
        "laya": 846195734,
        "smolvlm": 517886820,
    }
    assert result["engines"][0]["directory_configured"]


@pytest.mark.parametrize("payload", [b"toy", b"bad", b"too long", b"t"])
def test_anonymous_download_consent_limits_and_integrity(tmp_path, monkeypatch, payload):
    path = tmp_path / "base"
    recipe = {
        "files": {
            "encoder/config.json": {"bytes": 3, "sha256": hashlib.sha256(b"toy").hexdigest()}
        },
        "revision": "0" * 40,
        "repo": "owner/model",
    }
    monkeypatch.setattr(hf_models, "_recipes", lambda: {"laya": recipe})
    calls = []

    class Response(io.BytesIO):
        def geturl(self):
            return "https://huggingface.co/file"

    class PublicOnly:
        def open(self, url, timeout):
            calls.append(url)
            assert timeout
            return Response(payload)

    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: PublicOnly())
    with pytest.raises(KnackError, match="approve"):
        hf_models.fetch("laya", path)
    assert not calls and not path.exists()
    if payload == b"toy":
        assert hf_models.fetch("laya", path, approved=True)["verified"]
        with pytest.raises(KnackError, match="new checkpoint"):
            hf_models.fetch("laya", path, approved=True)
        assert (path / "encoder/config.json").read_bytes() == payload
    else:
        with pytest.raises(KnackError):
            hf_models.fetch("laya", path, approved=True)
        assert not path.exists()
    assert calls == [
        "https://huggingface.co/owner/model/resolve/" + ("0" * 40) + "/encoder/config.json"
    ]


def test_no_unapproved_redirect_target_or_credential(monkeypatch):
    redirect = hf_models._HubRedirect()
    request = urllib.request.Request("https://huggingface.co/public")
    for url in (
        "http://huggingface.co/thing",
        "https://hf.co.evil.invalid",
        "https://x@cdn.hf.co",
        "https://cdn.hf.co:4321",
        "file:///tmp/thing",
    ):
        with pytest.raises(KnackError, match="redirect"):
            redirect.redirect_request(request, None, 302, "", {}, url)
    approved = "https://cas-bridge.xethub.hf.co/public"
    assert redirect.redirect_request(request, None, 302, "", {}, approved).full_url == approved


def test_checkpoint_requires_local_directory_and_detects_changes(tmp_path, monkeypatch):
    monkeypatch.delenv("KNACK_SMOLVLM_DIR", raising=False)
    with pytest.raises(KnackError, match="No download"):
        hf_models.checkpoint("smolvlm")
    monkeypatch.setenv("KNACK_SMOLVLM_DIR", str(tmp_path))
    for name in ("config.json", "model.safetensors", "tokenizer.json"):
        (tmp_path / name).write_bytes(b"fixture")
    _, digest = hf_models.checkpoint("smolvlm")
    file = tmp_path / "model.safetensors"
    file.write_bytes(b"changed")
    assert hf_models.checkpoint("smolvlm")[1] != digest
    file.unlink()
    file.symlink_to(tmp_path / "tokenizer.json")
    with pytest.raises(KnackError, match="unlinked"):
        hf_models.checkpoint("smolvlm")
