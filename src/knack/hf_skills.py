"""Offline discovery and explicit, download-only export of Hugging Face Skills."""

import gzip
import hashlib
import http.client
import io
import json
import os
import re
import ssl
import tarfile
import zlib
from pathlib import Path

from knack.errors import KnackError
from knack.files import _directory, _directory_flags

REVISION = "a36995947892afcd42e27f168c9d9962f54ff273"
ARCHIVE_SHA256 = "72ed1df1f95d11c9a80d2c4dc83a1b02305b03d438cd33b8f068c0a80f842713"
REPOSITORY = "https://github.com/huggingface/skills"
_HOST = "codeload.github.com"
_ARCHIVE_PATH = f"/huggingface/skills/tar.gz/{REVISION}"
_ROOT = f"skills-{REVISION}"
_MAX_DOWNLOAD = 1024 * 1024
_MAX_TAR = 4 * 1024 * 1024
_MAX_FILE = 256 * 1024
_MAX_MEMBERS = 512
_COMPONENT = re.compile(r"[a-zA-Z0-9_.-]{1,128}")
_SUFFIXES = {".md", ".py", ".json", ".txt"}

# Names match the pinned skills/*/SKILL.md inventory. Descriptions are Knack's
# summaries, not upstream instructions. Permissions are potential needs after export.
_INDEX = {
    "hf-cli": (
        "Manage Hugging Face Hub models, datasets, Spaces, buckets and Jobs with the CLI.",
        "hub cli,artifact management,jobs",
        "network,local-shell,package-install,account-access,remote-write,paid-compute",
    ),
    "hf-cloud-aws-context-discovery": (
        "Identify the AWS profile, region, account and caller identity for cloud tasks.",
        "aws context,region discovery,identity",
        "network,local-shell,credential-config-read,account-access",
    ),
    "hf-cloud-python-env-setup": (
        "Prepare an isolated Python environment with boto3 for AWS and SageMaker.",
        "python environment,aws tooling,boto3",
        "network,local-shell,local-write,package-install",
    ),
    "hf-cloud-sagemaker-deployment-planner": (
        "Plan SageMaker model deployment and choose between real-time and asynchronous serving.",
        "aws deployment planning,inference,serving",
        "network,local-shell,account-access,remote-write,paid-compute",
    ),
    "hf-cloud-sagemaker-iam-preflight": (
        "Check or prepare AWS IAM execution roles for SageMaker training and deployment.",
        "aws iam,execution roles,permission checks",
        "network,local-shell,account-access,remote-write,iam-write",
    ),
    "hf-cloud-sagemaker-production-defaults": (
        "Deploy SageMaker endpoints with autoscaling, CloudWatch alarms and tags.",
        "aws deployment,autoscaling,monitoring",
        "network,local-shell,account-access,remote-write,paid-compute",
    ),
    "hf-cloud-serving-image-selection": (
        "Select a SageMaker serving container image and look up or mirror its registry URI.",
        "aws container selection,vllm,tei,ecr",
        "network,local-shell,account-access,remote-write",
    ),
    "hf-mem": (
        "Estimate GPU VRAM for model weights, KV cache and inference without downloading weights.",
        "gpu sizing,quantization,memory estimation",
        "network,local-shell,package-install",
    ),
    "huggingface-datasets": (
        "Inspect dataset splits, search or filter rows and locate Parquet via Dataset Viewer.",
        "dataset viewer,metadata,search,parquet",
        "network,local-shell,account-access,downloads",
    ),
    "huggingface-gradio": (
        "Build and debug Python web demos using Gradio layouts, components and events.",
        "gradio,web ui,interactive demos",
        "local-shell,local-write,network,package-install",
    ),
    "huggingface-papers": (
        "Read research papers and find their authors, project pages and linked Hub artifacts.",
        "paper discovery,arxiv,research metadata",
        "network,local-shell",
    ),
    "huggingface-spaces": (
        "Build, deploy and maintain Gradio, Docker or static apps on Hugging Face Spaces.",
        "app deployment,spaces,hosting",
        "network,local-shell,local-write,package-install,account-access,remote-write,paid-compute",
    ),
    "huggingface-trackio": (
        "Log and visualize ML experiments with Trackio and optionally sync or send alerts.",
        "experiment tracking,metrics,dashboards,webhooks",
        "local-shell,local-write,network,package-install,account-access,remote-write,data-transfer",
    ),
    "huggingface-vision-trainer": (
        "Fine-tune object detection, image classification and segmentation on Hugging Face Jobs.",
        "vision training,object detection,classification,segmentation",
        "network,local-shell,package-install,account-access,remote-write,paid-compute,data-transfer",
    ),
    "huggingface-zerogpu": (
        "Adapt and debug Gradio apps for Hugging Face Spaces ZeroGPU.",
        "gpu inference,spaces,gradio,hosting",
        "network,local-shell,local-write,package-install,account-access,remote-write,paid-compute",
    ),
    "train-sentence-transformers": (
        "Train embedding, reranking, sparse and multi-vector sentence-transformers models.",
        "embeddings,retrieval,reranking,training",
        "network,local-shell,package-install,account-access,remote-write,paid-compute,data-transfer",
    ),
    "transformers-js": (
        "Run pretrained models in JavaScript or TypeScript using WebGPU or WASM.",
        "browser inference,javascript,typescript,webgpu,wasm",
        "network,local-shell,local-write,package-install,downloads",
    ),
    "trl-training": (
        "Post-train language models with TRL using SFT, DPO, GRPO, KTO or reward modeling.",
        "llm training,fine tuning,preference optimization,reinforcement learning",
        "network,local-shell,package-install,account-access,remote-write,paid-compute,data-transfer",
    ),
}


def catalog(query: str = "") -> dict:
    """Find skills offline by case-insensitive terms; do not echo the query."""
    if not isinstance(query, str):
        raise KnackError("Use text to search the skill catalog.")
    terms = query.casefold().split()
    skills = []
    for name, (summary, capabilities, permissions) in _INDEX.items():
        haystack = f"{name.replace('-', ' ')} {name} {summary} {capabilities} {permissions}"
        if all(term in haystack.casefold() for term in terms):
            skills.append(
                {
                    "name": name,
                    "summary": summary,
                    "url": f"{REPOSITORY}/blob/{REVISION}/skills/{name}/SKILL.md",
                    "capabilities": capabilities.split(","),
                    "permissions": permissions.split(","),
                }
            )
    return {"repository": REPOSITORY, "revision": REVISION, "skills": skills}


def _selection(names: list[str]) -> tuple[str, ...]:
    if names == ["all"]:
        return tuple(_INDEX)
    if (
        not isinstance(names, list)
        or not 0 < len(names) <= len(_INDEX)
        or any(not isinstance(name, str) or name not in _INDEX for name in names)
        or len(names) != len(set(names))
    ):
        raise KnackError('Choose distinct catalog names or use ["all"] by itself.')
    return tuple(name for name in _INDEX if name in names)


def _download() -> bytes:
    # No opener, redirect, proxy, account auth, cookies or SSL key logging.
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.load_default_certs()
    connection = http.client.HTTPSConnection(_HOST, timeout=10, context=context)
    try:
        connection.request("GET", _ARCHIVE_PATH, headers={"Accept-Encoding": "identity"})
        with connection.getresponse() as response:
            if response.status != 200:
                raise KnackError("GitHub did not return the pinned skill archive.")
            data = response.read(_MAX_DOWNLOAD + 1)
    except (OSError, http.client.HTTPException):
        raise KnackError("Could not download the pinned skill archive from GitHub.") from None
    finally:
        connection.close()
    return data


def _archive_files(
    compressed: bytes, selected: tuple[str, ...]
) -> tuple[list[tuple[str, ...]], dict[tuple[str, ...], bytes]]:
    if len(compressed) > _MAX_DOWNLOAD:
        raise KnackError("The skill download exceeds its size limit.")
    if hashlib.sha256(compressed).hexdigest() != ARCHIVE_SHA256:
        raise KnackError("The skill archive digest did not match the pinned release.")
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as stream:
            raw = stream.read(_MAX_TAR + 1)
        if len(raw) > _MAX_TAR:
            raise KnackError("The expanded skill archive exceeds its size limit.")
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as archive:
            return _collect(archive, selected)
    except (tarfile.TarError, OSError, EOFError, ValueError, zlib.error):
        raise KnackError("Could not read the skill archive.") from None


def _collect(
    archive: tarfile.TarFile, selected: tuple[str, ...]
) -> tuple[list[tuple[str, ...]], dict[tuple[str, ...], bytes]]:
    entries: dict[tuple[str, ...], bool] = {}
    seen = set()
    dirs = []
    files = {}
    for count, member in enumerate(archive, 1):
        full = tuple(member.name.split("/"))
        key = member.name.casefold()
        directory = member.type == tarfile.DIRTYPE
        if (
            count > _MAX_MEMBERS
            or full[0] != _ROOT
            or len(full) > 8
            or any(part in {".", ".."} or not _COMPONENT.fullmatch(part) for part in full)
            or key in seen
            or member.type not in {tarfile.DIRTYPE, tarfile.REGTYPE, tarfile.AREGTYPE}
            or member.issparse()
            or not 0 <= member.size <= (_MAX_FILE if not directory else 0)
        ):
            raise KnackError("The skill archive contains an unsafe entry.")
        seen.add(key)
        relative = full[1:]
        entries[relative] = directory
        if relative == ("LICENSE",):
            if directory:
                raise KnackError("The skill archive has no license file.")
        elif len(relative) >= 2 and relative[0] == "skills":
            _, name, *parts = relative
            if (
                name not in _INDEX
                or any(part.startswith(".") or part.endswith(".") for part in parts)
                or (not directory and (not parts or Path(parts[-1]).suffix not in _SUFFIXES))
            ):
                raise KnackError("The skill archive contains an unexpected skill path.")
            if name not in selected:
                continue
            relative = relative[1:]
        else:
            continue  # Repository metadata and files outside the skill trees are never written.
        if directory:
            dirs.append(relative)
        else:
            stream = archive.extractfile(member)
            if stream is None:
                raise KnackError("The skill archive contains an unreadable file.")
            with stream:
                files[relative] = stream.read()
    if (
        ("LICENSE",) not in files
        or any(entries.get(path[:-1]) is not True for path in entries if path)
        or any(entries.get(("skills", name, "SKILL.md")) is not False for name in _INDEX)
    ):
        raise KnackError("The skill archive does not match the pinned catalog structure.")
    return sorted(dirs), files


def export_skills(destination: Path, names: list[str]) -> dict:
    """Download the verified archive and create a new, manually usable skill folder."""
    selected = _selection(names)
    if not (
        os.name == "posix"
        and hasattr(os, "O_DIRECTORY")
        and hasattr(os, "O_NOFOLLOW")
        and {os.open, os.mkdir, os.stat} <= os.supports_dir_fd
        and os.stat in os.supports_follow_symlinks
    ):
        raise KnackError("Secure skill export is not supported on this platform.")
    try:
        anchor, *parts = destination.absolute().parts
        if not parts or ".." in parts:
            raise KnackError("Choose a new export folder without parent steps.")
        root_fd = os.open(anchor, _directory_flags())
        try:
            with _directory(root_fd, parts[:-1]) as parent:
                result = _export_into(parent, parts[-1], selected)
        finally:
            os.close(root_fd)
    except FileExistsError:
        raise KnackError("The export destination already exists; choose a new folder.") from None
    except (OSError, ValueError):
        raise KnackError(
            "Could not export skills; check folder access, symlinks and free space."
        ) from None
    return result


def _export_into(parent: int, name: str, selected: tuple[str, ...]) -> dict:
    try:
        os.stat(name, dir_fd=parent, follow_symlinks=False)
    except FileNotFoundError:
        pass
    else:
        raise FileExistsError
    dirs, files = _archive_files(_download(), selected)
    provenance = {
        "repository": REPOSITORY,
        "revision": REVISION,
        "archive_url": f"https://{_HOST}{_ARCHIVE_PATH}",
        "archive_sha256": ARCHIVE_SHA256,
        "repository_license": "Apache-2.0",
        "skills": list(selected),
        "files": len(files),
    }
    os.mkdir(name, mode=0o700, dir_fd=parent)
    with _directory(parent, [name]) as output:
        for *prefix, leaf in dirs:
            with _directory(output, prefix) as folder:
                os.mkdir(leaf, mode=0o700, dir_fd=folder)
        # Write the completion record last; do not preserve archive modes or metadata.
        files[("PROVENANCE.json",)] = (json.dumps(provenance, indent=2) + "\n").encode()
        for (*prefix, leaf), data in files.items():
            with _directory(output, prefix) as folder:
                fd = os.open(
                    leaf,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                    0o600,
                    dir_fd=folder,
                )
                with os.fdopen(fd, "wb") as stream:
                    stream.write(data)
    return provenance
