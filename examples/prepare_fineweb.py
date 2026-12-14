"""Convert a FineWeb viewer response or local FineWeb Parquet shards to a paired export pool."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

COLUMNS = ["id", "text", "language", "dump", "token_count"]


def batches(path, manifest):
    if path.suffix == ".json":
        raw = path.read_bytes()
        data = json.loads(raw)
        if (data["dataset"], data["config"], data["split"]) != ("HuggingFaceFW/fineweb", "sample-10BT", "train"):
            raise ValueError("Expected the FineWeb sample-10BT train viewer response")
        manifest["sha256"] = sha256(raw).hexdigest()
        rows = [r["row"] for r in data["rows"] if not r["truncated_cells"]]
        manifest["skipped_truncated"] = len(data["rows"]) - len(rows)
        if rows:
            yield pa.Table.from_pylist(rows).select(COLUMNS)
    else:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=2048, columns=COLUMNS):
            yield pa.Table.from_batches([batch])


def convert(table):
    for key in COLUMNS:
        if table[key].null_count:
            raise ValueError(f"Null FineWeb field: {key}")
    lang = table["language"].cast(pa.string())
    text = table["text"].cast(pa.large_string())
    return pa.table({
        "id": table["id"].cast(pa.string()), "text": text, "lang": lang,
        "source_id": table["dump"].cast(pa.string()),
        "bucket": pc.binary_join_element_wise("web/fineweb/", lang, ""),
        "split": pa.array(["train"] * len(table)),
        "chars": pc.utf8_length(text).cast(pa.int64()),
        "est_tokens": table["token_count"].cast(pa.int64()),
    })


def prepare(source, output):
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    files = sorted(source.rglob("*.parquet")) if source.is_dir() else [source]
    if not files:
        raise ValueError("No FineWeb Parquet files found")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        pool = Path(tmp) / "pool"
        pool.mkdir()
        manifest = []
        for i, path in enumerate(files):
            name = f"part-{i:05d}.parquet"
            item = dict(source=str(path.resolve()), part=name, rows=0)
            iterator = batches(path, item)
            first = next(iterator, None)
            if first is None:
                raise ValueError(f"No complete records in {path}")
            first = convert(first)
            with pq.ParquetWriter(pool / name, first.schema, compression="zstd") as writer:
                writer.write_table(first)
                item["rows"] += len(first)
                for table in iterator:
                    writer.write_table(convert(table))
                    item["rows"] += len(table)
            manifest.append(item)
        (pool / "sources.manifest").write_text(json.dumps(manifest, indent=2) + "\n")
        pool.rename(output)
    print(f"{sum(r['rows'] for r in manifest)} rows in {len(files)} shards under {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Viewer .json, a Parquet file or a directory of shards")
    parser.add_argument("output", type=Path, help="New pool directory")
    args = parser.parse_args()
    prepare(args.source, args.output)
