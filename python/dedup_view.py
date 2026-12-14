"""Add a source-local dedup_view to OpenAI chat Parquet or JSONL files."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re

import pyarrow as pa
import pyarrow.parquet as pq


REMINDER = re.compile(r"<system-reminder\b[^>]*>.*?(?:</system-reminder\s*>|$)", re.I | re.S)


def lines(messages):
    """Retain text, tool invocations and results, excluding definitions and harness messages."""
    if isinstance(messages, str):
        messages = json.loads(messages)
    if isinstance(messages, dict):
        messages = messages["messages"]
    if not isinstance(messages, list):
        raise ValueError("expected a messages list or a serialized chat")
    for message in messages:
        if message["role"] in {"system", "developer"}:
            continue
        content = message.get("content")
        pieces = [message.get("reasoning_content")]
        if isinstance(content, list):
            pieces.extend(p if isinstance(p, str) else p.get("text") for p in content)
        else:
            pieces.append(content)
        for call in message.get("tool_calls") or []:
            fn = call.get("function") or call
            pieces.extend((fn.get("name"), fn.get("arguments")))
        if message.get("function_call"):
            pieces.append(message["function_call"])
        parts = [x if isinstance(x, str) else json.dumps(x, ensure_ascii=False, sort_keys=True)
                 for x in pieces if x is not None]
        for line in REMINDER.sub("", "\n".join(parts)).splitlines():
            if line.strip():
                yield line.strip()


def key(line):
    return hashlib.blake2b(line.encode(), digest_size=16).digest()


def batches(path):
    if path.suffix == ".parquet":
        yield from pq.ParquetFile(path).iter_batches(batch_size=1024)
    else:
        with path.open(encoding="utf8") as f:
            for line in f:
                if line.strip():
                    yield [json.loads(line)]


def documents(batch, column, source):
    if isinstance(batch, list):
        for row in batch:
            yield row[source] if source else None, list(lines(row[column]))
    else:
        for i, value in enumerate(batch.column(column)):
            yield batch.column(source)[i].as_py() if source else None, list(lines(value.as_py()))


def build(inputs, output, column="messages", source=None):
    # All input shards belong to one source unless a source column is given.
    out = Path(output)
    if len(inputs) > 1:
        out.mkdir(parents=True, exist_ok=True)
    targets = [out / path.name if out.is_dir() else out for path in inputs]
    if (len(set(targets)) != len(inputs) or
            {p.resolve() for p in targets} & {p.resolve() for p in inputs}):
        raise ValueError("use distinct output paths and unique input basenames")
    counts, df = Counter(), defaultdict(Counter)
    for path in inputs:
        for batch in batches(path):
            for src, doc in documents(batch, column, source):
                counts[src] += 1
                df[src].update(set(map(key, doc)))
    cut = {s: max(5, math.ceil(n / 200)) for s, n in counts.items()}
    for path, dest in zip(inputs, targets):
        dest.parent.mkdir(parents=True, exist_ok=True)
        parquet = path.suffix == ".parquet"
        if parquet:
            schema = pq.ParquetFile(path).schema_arrow
            if "dedup_view" in schema.names:
                raise ValueError("dedup_view already present")
            writer = pq.ParquetWriter(dest, schema.append(pa.field("dedup_view", pa.large_string())), compression="zstd")
        else:
            writer = dest.open("w", encoding="utf8")
        with writer:
            for batch in batches(path):
                views = ["\n".join(s for s in doc if df[src][key(s)] < cut[src])
                         for src, doc in documents(batch, column, source)]
                if parquet:
                    writer.write_batch(batch.append_column("dedup_view", pa.array(views, type=pa.large_string())))
                else:
                    for row, view in zip(batch, views):
                        if "dedup_view" in row:
                            raise ValueError("dedup_view already present")
                        row["dedup_view"] = view
                        print(json.dumps(row, ensure_ascii=False), file=writer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, help="output file, or directory for multiple shards")
    parser.add_argument("--messages-col", default="messages")
    parser.add_argument("--source-col")
    args = parser.parse_args()
    build(args.inputs, args.output, args.messages_col, args.source_col)
