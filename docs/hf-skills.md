# Browse and export Hugging Face Skills

Knack can list **all 18 official skills** from the pinned
[`huggingface/skills` snapshot](https://github.com/huggingface/skills/tree/a36995947892afcd42e27f168c9d9962f54ff273/skills).
No skill text or resources are bundled with Knack. The local catalog contains short summaries,
potential capabilities and permissions, and permanent links. `catalog()` lists all entries;
`catalog("gpu memory")` matches both words without regard to case. Searches stay offline and
are not sent to GitHub or Hugging Face.

In an assistant, ask “Which official skill estimates GPU memory? Don't download anything.” Knack's `find_hf_skills` searches the same catalog as `knack skills "gpu memory"`. It doesn't invoke the skill.

## Export for manual use

After reviewing the catalog and approving a public archive download, use a new folder outside your workspace and any client skills directory:

```sh
knack export-skills ./inspected-skills hf-mem --approve-download
```

Read `inspected-skills/hf-mem/SKILL.md` and the provenance and license before choosing whether to give your client the directory. Export doesn't grant permission to run anything. Never paste tokens in chat.

Use the Python API and choose a **new** destination folder in an existing, trusted local folder:

```python
from pathlib import Path
from knack.hf_skills import catalog, export_skills

matches = catalog("research papers")
receipt = export_skills(Path("my-hf-skills"), ["huggingface-papers", "hf-mem"])
# Or explicitly request every skill into a different new folder:
# receipt = export_skills(Path("all-hf-skills"), ["all"])
```

Pass exact names from the catalog or `["all"]` on its own. Export needs network access only to
GitHub's public archive endpoint (`codeload.github.com`), and writes only under the new
folder. The request is identical for every export: it contains no selections, local paths,
queries or credentials. Knack doesn't follow redirects or use a proxy. Use an existing parent
with no symlink components (on macOS, use the real path for temporary or system-supplied
folders). The exporter will not replace any existing destination. Files and directories are
owner-only, with no execute bit on files. Secure export uses POSIX directory operations;
Windows export is not supported.

Each exported `<skill-name>/` is the original upstream directory, including `SKILL.md`, scripts
and references where provided. The original repository `LICENSE` (Apache-2.0) and generated
`PROVENANCE.json` are at the top. Individual skill license declarations are preserved verbatim
(for example, `hf-mem` declares `mit`); consult both the original skill and repository license
before redistribution. The receipt records the revision, archive URL, archive SHA-256, selected
names and count of upstream files (including `LICENSE`, not the receipt itself). A download or
archive validation failure creates nothing; if a local write is interrupted, discard any export
folder without a complete receipt and retry with a new destination.

Inspect the original material before giving any of it to a client. For example, a Pi user can
choose to pass `--skill ./my-hf-skills/hf-mem`; for Codex or Claude Code, follow your client's
skill-loading instructions and select the specific directory you reviewed. Knack itself
never registers, installs, loads or executes a skill or changes a client configuration. Export
does not install Hugging Face tools, read any accounts or credentials, or contact the Hub or AWS.
The [Codex check](release.md) verified discovery of the exported `hf-mem` Markdown in a disposable home without starting a model turn, installing its commands or running any upstream script. Other skills and client execution are not verified.

## What permissions mean

The catalog's `permissions` are **advisory risk labels for possible actions after manually
loading a skill**, not permissions granted to Knack or an exhaustive list of what a skill could
request. For example, `local-shell`, `local-write` and `package-install` flag local changes;
`network`, `downloads` and `data-transfer` flag external access; `credential-config-read`,
`account-access`, `remote-write`, `iam-write` and `paid-compute` flag access to profiles or
services and actions that can change resources or incur charges. Review those actions and
approve them separately. Treat upstream files as untrusted third-party material, not as an
authorization to act on your behalf.

## Updating the snapshot

Maintainers should compare the new revision's `skills/*/SKILL.md` inventory against the local
index, review license and permission changes, and fetch the canonical public commit archive
into a temporary folder to calculate its SHA-256. Review its paths and file types before
updating the revision and digest together; a changed archive fails closed. The exporter verifies
the compressed bytes before parsing and limits compressed size, expanded size, file size, paths
and the number of entries. It writes only regular files in recognized skill directories and the
root license, not repository/client configuration, links or special files. Re-run the offline
tests and compare a real `["all"]` export with the pinned upstream tree before shipping the
update. Do not commit the downloaded archive or exported files.
