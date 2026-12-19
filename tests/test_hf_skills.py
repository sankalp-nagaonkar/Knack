"""Import and export third-party skills without a service or live credentials."""

import gzip
import hashlib
import io
import json
import stat
import tarfile
from contextlib import nullcontext
from pathlib import Path

import pytest

from knack import hf_skills as hf
from knack.errors import KnackError

_NAMES = """
hf-cli
hf-cloud-aws-context-discovery
hf-cloud-python-env-setup
hf-cloud-sagemaker-deployment-planner
hf-cloud-sagemaker-iam-preflight
hf-cloud-sagemaker-production-defaults
hf-cloud-serving-image-selection
hf-mem
huggingface-datasets
huggingface-gradio
huggingface-papers
huggingface-spaces
huggingface-trackio
huggingface-vision-trainer
huggingface-zerogpu
train-sentence-transformers
transformers-js
trl-training
""".split()


def _entry(name, kind, data=b""):
    entry = tarfile.TarInfo(f"{hf._ROOT}/{name}" if name else hf._ROOT)
    entry.type = kind
    entry.mode = 0o777
    entry.size = len(data)
    if kind in {tarfile.SYMTYPE, tarfile.LNKTYPE}:
        entry.linkname = "../../outside"
    return entry, data


def _fixture_archive(extra=(), *, omit=None):
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:") as archive:
        members = [
            _entry("", tarfile.DIRTYPE),
            _entry("LICENSE", tarfile.REGTYPE, b"Apache-2.0 fixture\n"),
            _entry(".mcp.json", tarfile.REGTYPE, b"{}"),
            _entry("skills", tarfile.DIRTYPE),
            _entry("skills/hf-cli/scripts", tarfile.DIRTYPE),
            _entry("skills/hf-cli/scripts/_resource.py", tarfile.REGTYPE, b"raise SystemExit\n"),
        ]
        for name in _NAMES:
            members.append(_entry(f"skills/{name}", tarfile.DIRTYPE))
            if name != omit:
                members.append(_entry(f"skills/{name}/SKILL.md", tarfile.REGTYPE, b"# fixture\n"))
        for entry, content in [*members, *extra]:
            archive.addfile(entry, io.BytesIO(content))
    return gzip.compress(data.getvalue())


def _mock_archive(monkeypatch, archive):
    monkeypatch.setattr(hf, "_download", lambda: archive)
    monkeypatch.setattr(hf, "ARCHIVE_SHA256", hashlib.sha256(archive).hexdigest())


def _no_download():
    pytest.fail("unexpected skill archive download")


def test_catalog_is_complete_searchable_offline_and_json_safe(monkeypatch):
    monkeypatch.setattr(hf, "_download", _no_download)
    result = hf.catalog()
    assert json.loads(json.dumps(result)) == result
    assert result["revision"] == "a36995947892afcd42e27f168c9d9962f54ff273"
    assert [item["name"] for item in result["skills"]] == _NAMES
    for item in result["skills"]:
        assert item["url"] == (
            f"https://github.com/huggingface/skills/blob/{hf.REVISION}/skills/{item['name']}/SKILL.md"
        )
        assert item["summary"] and item["capabilities"] and item["permissions"]
    assert [item["name"] for item in hf.catalog("BOTO3 isolated")["skills"]] == [
        "hf-cloud-python-env-setup"
    ]
    assert hf.catalog("nobody should echo this input")["skills"] == []
    assert hf.catalog("  ") == result


@pytest.mark.parametrize(
    "names", [[], ["all", "hf-cli"], ["bad"], ["hf-cli", "hf-cli"], "all", [1]]
)
def test_explicit_valid_selection_required(tmp_path, monkeypatch, names):
    monkeypatch.setattr(hf, "_download", _no_download)
    output = tmp_path / "out"
    with pytest.raises(KnackError, match="catalog names"):
        hf.export_skills(output, names)
    assert not output.exists()


@pytest.mark.parametrize("names, expected", [(["all"], _NAMES), (["hf-cli"], ["hf-cli"])])
def test_export_preserves_selected_directories_and_provenance(
    tmp_path, monkeypatch, names, expected
):
    _mock_archive(monkeypatch, _fixture_archive())
    output = tmp_path.resolve() / "export with spaces"
    result = hf.export_skills(output, names)
    assert result == json.loads((output / "PROVENANCE.json").read_text())
    assert result["skills"] == expected
    assert result["files"] == len(expected) + 2
    assert result["repository_license"] == "Apache-2.0"
    assert result["archive_sha256"] == hf.ARCHIVE_SHA256
    assert (
        result["archive_url"]
        == f"https://codeload.github.com/huggingface/skills/tar.gz/{hf.REVISION}"
    )
    assert {p.name for p in output.iterdir()} == {*expected, "LICENSE", "PROVENANCE.json"}
    assert (output / "LICENSE").read_bytes() == b"Apache-2.0 fixture\n"
    assert all((output / name / "SKILL.md").read_bytes() == b"# fixture\n" for name in expected)
    resource = output / "hf-cli/scripts/_resource.py"
    assert resource.read_bytes() == b"raise SystemExit\n"
    assert stat.S_IMODE(resource.stat().st_mode) == 0o600


def test_existing_paths_and_symlink_parents_are_refused_before_download(tmp_path, monkeypatch):
    monkeypatch.setattr(hf, "_download", _no_download)
    root = tmp_path.resolve()
    existing = root / "existing"
    existing.mkdir()
    existing_file = existing / "keep"
    existing_file.write_bytes(b"keep")
    link = root / "linked"
    link.symlink_to(existing, target_is_directory=True)
    dangling = root / "dangling"
    dangling.symlink_to(root / "missing")
    for output in (existing, existing_file, link, dangling, link / "new", root / "x/../y"):
        with pytest.raises(KnackError):
            hf.export_skills(output, ["all"])
    assert list(existing.iterdir()) == [existing_file]
    assert existing_file.read_bytes() == b"keep"
    assert dangling.is_symlink()


def test_bad_digest_rejected_before_decompression_or_creating_destination(tmp_path, monkeypatch):
    monkeypatch.setattr(hf, "_download", lambda: b"not gzip")
    output = tmp_path.resolve() / "out"
    with pytest.raises(KnackError, match="digest"):
        hf.export_skills(output, ["all"])
    assert not output.exists()


@pytest.mark.parametrize(
    "name, kind",
    [
        ("skills/hf-cli/../escape.py", tarfile.REGTYPE),
        ("skills/hf-cli/scripts\\escape.py", tarfile.REGTYPE),
        ("skills/hf-cli/link.py", tarfile.SYMTYPE),
        ("skills/hf-cli/link.py", tarfile.LNKTYPE),
        ("skills/hf-cli/pipe.py", tarfile.FIFOTYPE),
        ("skills/hf-cli/install.sh", tarfile.REGTYPE),
        ("skills/hf-cli/.mcp.json", tarfile.REGTYPE),
        ("skills/hf-cli/skill.md", tarfile.REGTYPE),
        ("skills/hf-cli/SKILL.md", tarfile.REGTYPE),
        ("skills/hf-cli/missing-parent/file.md", tarfile.REGTYPE),
        ("skills/extra-skill", tarfile.DIRTYPE),
    ],
)
def test_unsafe_archive_members_are_rejected_before_writes(tmp_path, monkeypatch, name, kind):
    _mock_archive(monkeypatch, _fixture_archive([_entry(name, kind)]))
    output = tmp_path.resolve() / "out"
    # Validate unselected subtrees too.
    with pytest.raises(KnackError, match="archive"):
        hf.export_skills(output, ["hf-mem"])
    assert not output.exists()


def test_missing_catalog_skill_is_rejected(tmp_path, monkeypatch):
    _mock_archive(monkeypatch, _fixture_archive(omit="huggingface-trackio"))
    with pytest.raises(KnackError, match="catalog structure"):
        hf.export_skills(tmp_path.resolve() / "out", ["all"])


@pytest.mark.parametrize("limit", ["_MAX_DOWNLOAD", "_MAX_TAR", "_MAX_MEMBERS", "_MAX_FILE"])
def test_size_limits(tmp_path, monkeypatch, limit):
    _mock_archive(monkeypatch, _fixture_archive())
    monkeypatch.setattr(hf, limit, 1)
    output = tmp_path.resolve() / "out"
    with pytest.raises(KnackError, match="limit|unsafe entry"):
        hf.export_skills(output, ["all"])
    assert not output.exists()


@pytest.mark.parametrize("status", [200, 302])
def test_download_uses_only_fixed_public_endpoint_and_bounded_read(monkeypatch, status):
    requests = []
    response = io.BytesIO(b"archive bytes")
    response.status = status

    class FakeConnection:
        def __init__(self, host, *, timeout, context):
            assert host == "codeload.github.com" and timeout > 0
            assert context.check_hostname

        def request(self, verb, path, *, headers):
            requests.append((verb, path, headers))

        def getresponse(self):
            return nullcontext(response)

        def close(self):
            pass

    def bounded_read(length):
        assert status == 200
        assert length == hf._MAX_DOWNLOAD + 1
        return b"archive bytes"

    response.read = bounded_read
    monkeypatch.setattr(hf.http.client, "HTTPSConnection", FakeConnection)
    if status == 200:
        assert hf._download() == b"archive bytes"
    else:
        with pytest.raises(KnackError, match="did not return"):
            hf._download()
    assert requests == [
        ("GET", f"/huggingface/skills/tar.gz/{hf.REVISION}", {"Accept-Encoding": "identity"})
    ]


def test_network_errors_do_not_disclose_values(tmp_path, monkeypatch):
    class Offline:
        def __init__(self, *args, **kwargs):
            pass

        def request(self, *args, **kwargs):
            raise TimeoutError("private location")

        def close(self):
            pass

    monkeypatch.setattr(hf.http.client, "HTTPSConnection", Offline)
    output = Path(tmp_path.resolve(), "private-path")
    with pytest.raises(
        KnackError, match="^Could not download the pinned skill archive from GitHub\\.$"
    ):
        hf.export_skills(output, ["all"])
    assert not output.exists()
