"""Decode a bounded two-column projection in a short-lived, credential-free worker."""

import io
import json
import sys


def convert(raw: bytes, text: str, label: str) -> bytes:
    import pyarrow as pa
    import pyarrow.parquet as pq

    if len(raw) > 16 * 1024 * 1024 or text == label:
        raise ValueError
    table = pq.ParquetFile(
        pa.BufferReader(raw),
        thrift_string_size_limit=512_000,
        thrift_container_size_limit=64_000,
        schema_depth_limit=4,
        pre_buffer=False,
        page_checksum_verification=True,
        arrow_extensions_enabled=False,
    )
    meta = table.metadata
    if not (
        1 <= meta.num_rows <= 100_000
        and 2 <= meta.num_columns <= 64
        and meta.num_row_groups <= 1024
    ):
        raise ValueError
    schema = table.schema_arrow
    if len(set(schema.names)) != len(schema) or any(pa.types.is_nested(col.type) for col in schema):
        raise ValueError
    for name in (text, label):
        kind = schema.field(name).type
        if not (
            pa.types.is_string(kind)
            or pa.types.is_large_string(kind)
            or (name == label and pa.types.is_integer(kind))
        ):
            raise ValueError
    size = 0
    for i in range(meta.num_row_groups):
        group = meta.row_group(i)
        for j in range(group.num_columns):
            column = group.column(j)
            if column.file_path or column.total_uncompressed_size < 0:
                raise ValueError
            size += column.total_uncompressed_size
            if size > 64 * 1024 * 1024:
                raise ValueError
    output = io.BytesIO()
    total = 0
    for batch in table.iter_batches(256, columns=[text, label], use_threads=False):
        if batch.nbytes > 16 * 1024 * 1024:
            raise ValueError
        for row in batch.to_pylist():
            message, target = row[text], row[label]
            if not isinstance(message, str) or len(message) > 16384 or len(str(target)) > 128:
                raise ValueError
            output.write(
                json.dumps({"text": message, "label": target}, ensure_ascii=False).encode() + b"\n"
            )
            total += 1
            if output.tell() > 16 * 1024 * 1024:
                raise ValueError
    if total != meta.num_rows:
        raise ValueError
    return output.getvalue()


if __name__ == "__main__":
    sys.stdout.buffer.write(convert(sys.stdin.buffer.read(16 * 1024 * 1024 + 1), *sys.argv[1:]))
