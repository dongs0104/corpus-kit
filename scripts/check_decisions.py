"""Compare FineWeb pool IDs with decision IDs before paired export."""
import argparse
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def check(pool, decisions):
    parts = sorted(p.name for p in pool.glob("part-*.parquet"))
    if not parts or parts != sorted(p.name for p in decisions.glob("part-*.parquet")):
        raise ValueError("Missing or mismatched part files")
    total = 0
    for name in parts:
        readers = [pq.ParquetFile(root / name) for root in (pool, decisions)]
        if any("id" not in reader.schema_arrow.names for reader in readers):
            raise ValueError(f"{name}: missing id, run dedup with --id-col id")
        if readers[0].metadata.num_rows != readers[1].metadata.num_rows:
            raise ValueError(f"{name}: row counts differ")
        streams = [reader.iter_batches(batch_size=8192, columns=["id"]) for reader in readers]
        offset = 0
        for a, b in zip(*streams, strict=True):
            left, right = (batch.column(0).cast(pa.large_string()) for batch in (a, b))
            if left.null_count or not left.equals(right):
                raise ValueError(f"{name}: null or mismatched IDs in batch starting at row {offset}")
            offset += len(left)
        total += offset
    print(f"Matched {total} IDs across {len(parts)} parts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", type=Path)
    parser.add_argument("decisions", type=Path)
    args = parser.parse_args()
    check(args.pool, args.decisions)
