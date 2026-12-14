"""Check Rust export against export_kept.py or compare the removal audit with decontam scan."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path

import pyarrow.parquet as pq


def compare(reference, output, workers):
    def parts(root):
        return sorted(p.relative_to(root) for p in root.glob("data/*/part-*.parquet"))

    paths = parts(reference)
    assert paths and paths == parts(output), "missing or extra domain files"

    def check(rel):
        readers = [pq.ParquetFile(root/rel) for root in (reference, output)]
        assert readers[0].schema_arrow.equals(readers[1].schema_arrow), rel
        # Match row positions regardless of row-group boundaries.
        streams = [r.iter_batches(batch_size=2048, use_threads=False) for r in readers]
        count = 0
        for a, b in zip(*streams, strict=True):
            assert a.equals(b), (rel, count, [c for c in a.schema.names if not a.column(c).equals(b.column(c))])
            count += a.num_rows
        return count

    with ThreadPoolExecutor(workers) as pool:
        rows = sum(pool.map(check, paths))
    done = sorted((reference/"_done").glob("*.json"))
    assert len(done) == len(list((output/"_done").glob("*.json")))
    for p in done:
        ref = json.loads(p.read_text())
        result = json.loads((output/"_done"/p.name).read_text())
        for key in ("batch", "files", "rows_in", "rows_kept", "domains"):
            assert ref[key] == result[key], (p, key)
    print("identical batches, domain files, rows", len(done), len(paths), rows)


def audit(root, scan):
    manifest = json.loads((root/"export.json").read_text())
    batches = math.ceil(manifest["inputs"] / manifest["batch"])
    assert batches == len(list((root/"_done").glob("*.json")))
    keys = ("rows_in", "rows_kept", "input_bytes", "output_bytes", "audit_bytes", "seq_like", "df_common", "df_local")
    totals = Counter()
    removed = Counter()
    for batch in range(batches):
        job = json.loads((root/f"_done/{batch:05d}.json").read_text())
        assert job["batch"] == batch
        n = job["rows_in"]
        totals.update({k: job[k] for k in keys})
        for domain, stats in job["domains"].items():
            data = root / "data" / domain / f"part-{batch:05d}.parquet"
            pf = pq.ParquetFile(data)
            assert pf.metadata.num_rows == stats["rows"]
            assert ("seq_like" in pf.schema_arrow.names) == (manifest["seq_guard"] == "tag")
        assert sum(s["rows"] for s in job["domains"].values()) == job["rows_kept"]
        for key in ("sources", "by_domain"):
            records = job[key].values()
            assert sum(v["rows_in"] for v in records) == n
            assert sum(v["rows_kept"] for v in records) == job["rows_kept"]
            assert all(v["rows_in"] == v["rows_kept"] + sum(v["dropped"].values()) for v in records)
            assert sum((Counter(v["dropped"]) for v in records), Counter()) == job["dropped"]
        assert job["rows_kept"] + sum(job["dropped"].values()) == n
        path = root / "drops" / f"part-{job['batch']:05d}.parquet"
        assert pq.ParquetFile(path).metadata.num_rows == n - job["rows_kept"]
        removed.update(job["dropped"])
    if scan:
        def matches(paths, filtered):
            hits = Counter()
            for path in paths:
                for r in pq.read_table(path).to_pylist():
                    if not filtered or r["filter"] == "decontam":
                        hits[r["id"], r["source"], r["score"]] += 1
            return hits

        expected = matches(scan.glob("part-*.parquet"), False)
        actual = matches((root/"drops").glob("part-*.parquet"), True)
        assert expected == actual, (len(expected-actual), len(actual-expected))
        print("matching decontam flags", sum(actual.values()))
    for key in keys:
        print(key, totals[key])
    print("dropped", dict(removed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--scan", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    audit(args.output, args.scan)
    if args.reference:
        compare(args.reference, args.output, args.workers)
