# Local workspace files

Choose an existing dedicated folder for Knack to use, not your home or the system root. Refer to files inside it by relative names
such as `support/week1/history.csv`, using `/` between folders. Names with nonprintable
characters, such as newlines or terminal escapes, are rejected and not listed.
A workspace needs a physical directory path: symbolic links, including in the chosen
folder path, are not followed. This workspace implementation requires POSIX no-follow directory operations;
it fails closed on platforms that lack them. Use a folder you control rather than one
being changed by other users or processes while Knack is running.

## Prepare your messages

- **CSV or TSV:** Use a header row with a message column and, optionally, a label column.
  Knack recognizes text names such as `text`, `message`, `content`, `body`, and
  `message_body`, and label names such as `label`, `category`, `class`, and `intent`.
  You can specify `text_column` and `label_column` for other or ambiguous headers.
  Quote messages containing delimiters, quotes, or line breaks, as a spreadsheet's
  CSV export does. Each nonblank row must have the same number of fields as the header.
- **JSONL:** Put one JSON object per line, for example
  `{"message":"Please reset my password","label":"account"}`. Use `\n` to represent a
  line break inside a message. The same field names and overrides apply. A label can be
  absent when inferred; if you explicitly choose a label field, include it in every
  object and use `null` or an empty string for unlabeled messages.
- **TXT:** Put one message per line. These messages are always unlabeled.

Save files as UTF-8; a UTF-8 byte-order mark is accepted. Wholly blank lines between
records are ignored. A blank or whitespace-only label becomes unlabeled; other labels
are trimmed. Blank text in a structured record and other malformed nonblank records
fail the read instead of producing a partial training set. Errors include line numbers
when useful, not your messages, labels, or paths.

## Imported datasets

Use [the explicit dataset import](datasets.md) for a Hub file, not ordinary file discovery. CSV, TSV, JSONL and optional flat Parquet imports are limited to 16 MiB per file, 100,000 rows and a 16 MiB projected snapshot. Parquet needs the optional local reader; it isn't a general workspace input format. Knack keeps the selected text and labels under `.knack/datasets/ID/rows.jsonl` and the source, revision, usage, columns, label map and hashes in `source.json`. Treat both as private. Use `dataset:ID` without column flags. Reserved evaluation splits cannot be used for training, updates or update checks.

## Images and reviews

For the [optional vision recipe](recipes.md#fine-tune-an-image-sorter), use an approved local file with workspace-relative PNG or JPEG paths as the text field. Set `text_column` for a heading like `image`. File discovery and ordinary text previews do not open the referenced images. Use a separate verified label column for training and assessment; text corrections are never applied to images.

A [text review](review.md) applies only to the exact bytes, relative name, selected columns and decision scope used when preparing it. Different line endings or even changing from inferred to explicit field names requires a fresh review. Plain reads don't include those decisions.

## Discovery and outputs

`discover()` searches subfolders and returns sorted relative names for supported visible
inputs. Hidden files and folders, `.knack/`, and `Knack Results/` are never input
sources. `load()` and `save()` can access explicitly named artifacts under these private
paths. For example, `save("Knack Results/models/sorter/v1/model.json", data)` creates
missing folders and a new file; it never replaces an existing entry. New folders and
files are created with owner-only permissions. If saving is interrupted or fails during
writing, a partial file may remain; check it or choose a new name before retrying.
`children("Knack Results/models")` lists immediate real subfolders by name, not files
or links, and returns an empty list when the named folder is missing. This also works
under `.knack/`.

`csv_bytes()` produces UTF-8 CSV and adds an apostrophe to cells that could be read as
spreadsheet formulas, including headers. This is intentional: exported values are not a
byte-for-byte copy of the input. Spreadsheet behavior varies; do not remove the prefix
and reimport untrusted values as formulas.

The workflow accepts messages up to 16,384 characters. Limits are 16 MiB and
100,000 records per input, 64 MiB per artifact,
and 16 relative path components. CSV and TSV fields are also subject to Python's CSV
field-size limit (128 Ki characters by default). Discovery does not descend past the
path-depth limit and fails rather than returning a partial list if it scans over 10,000
entries or finds more than 1,000 inputs. `children()` checks at most 10,000 entries.
