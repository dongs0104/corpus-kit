"""Parallel Parquet scan with one deterministic DF prefix per dataset across all ranks."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import dedup_decontam as dc


def source(bucket):
    # Normalized pool buckets are domain/dataset/language/quality/...
    return "/".join(bucket.split("/", 2)[:2])


def batches(unit, columns):
    path, group = unit
    return pq.ParquetFile(path).iter_batches(row_groups=None if group is None else [group],
                                             columns=columns, batch_size=512, use_threads=False)


def counts(unit):
    result = Counter()
    for b in batches(unit, ["bucket"]):
        result.update(map(source, b.column(0).to_pylist()))
    return result


def prefixes(pool, units, positions):
    for unit, totals in zip(units, pool.imap(counts, units)):
        start = {s: positions[s] for s in totals if positions[s] < dc.GLOBAL_SAMPLE}
        positions.update(totals)
        if start:
            yield unit, start


def sample(job):
    unit, pos = job
    n = Counter()
    local, total = defaultdict(Counter), defaultdict(Counter)
    for b in batches(unit, ["text", "bucket"]):
        for bucket, value in zip(b.column("bucket").to_pylist(), b.column("text")):
            s = source(bucket)
            if s not in pos or pos[s] >= dc.GLOBAL_SAMPLE:
                continue
            pos[s] += 1
            text = value.as_py()
            if not text:
                continue
            matched = set(bloom.batch(dc.features(text)))
            total[s].update(matched)
            if pos[s] <= dc.LOCAL_SAMPLE:
                n[s] += 1
                local[s].update(matched)
    return n, local, total


def prepare(pool, units):
    n = Counter()
    local, total = defaultdict(Counter), defaultdict(Counter)
    positions = Counter()
    # Bound the queue of completed shards behind a slow input.
    for i in range(0, len(units), 512):
        jobs = list(prefixes(pool, units[i:i+512], positions))
        for sizes, first, all_counts in pool.imap(sample, jobs):
            n.update(sizes)
            for s, c in first.items():
                local[s].update(c)
            for s, c in all_counts.items():
                total[s].update(c)
    print("sources", len(positions), "DF rows", sum(min(dc.GLOBAL_SAMPLE, v) for v in positions.values()),
          "source-feature pairs", sum(map(len, total.values())), flush=True)
    docs, sources = Counter(), Counter()
    for c in total.values():
        docs.update(c)
        sources.update(c.keys())
    return dict(common=sorted(h for h in docs if docs[h] >= 50 and sources[h] >= 3),
                local={s: sorted(h for h in c if c[h] >= max(5, int(.005*n[s]))) for s, c in local.items()})


def scan(unit):
    flagged = []
    count = 0
    for b in batches(unit, ["id", "text", "bucket"]):
        ids = b.column("id")
        for i, (bucket, value) in enumerate(zip(b.column("bucket").to_pylist(), b.column("text"))):
            count += 1
            if dc.contaminated(value.as_py() or "", bloom, excluded.get(source(bucket), common)):
                doc_id = ids[i].as_py()
                if doc_id is None or not str(doc_id) or set("\r\n").intersection(str(doc_id)):
                    raise ValueError("invalid ID")
                flagged.append(str(doc_id))
    return count, flagged


def ordered_scan(pool, units):
    for i in range(0, len(units), 512):
        yield from pool.imap(scan, units[i:i+512])


def main():
    global bloom, common, excluded
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path)
    ap.add_argument("--index", required=True, type=Path)
    ap.add_argument("--df", required=True, type=Path)
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--nodes", type=int, default=1)
    ap.add_argument("--native", type=Path)
    args = ap.parse_args()
    if not 0 <= args.rank < args.nodes or not (args.prepare or args.output) or (args.prepare and args.rank):
        ap.error("prepare once on rank zero, then scan on ranks 0..nodes-1")
    if args.workers < 1:
        ap.error("workers must be positive")
    if args.native:
        dc.native(args.native)
    inventory = json.loads(Path(str(args.index)+".json").read_text())
    bloom = dc.Bloom(inventory["capacity"])
    with args.index.open("rb") as f:
        if f.readinto(bloom.data) != len(bloom.data) or f.read(1):
            raise ValueError("invalid Bloom size")
    digest = hashlib.sha256(bloom.data).hexdigest()
    if digest != inventory["index_sha256"]:
        raise ValueError("wrong Bloom checksum")
    if args.input.is_file():
        units = [(args.input, i) for i in range(pq.ParquetFile(args.input).num_row_groups)]
    else:
        units = [(p, None) for p in sorted(args.input.glob("*/part-*.parquet"))]
    if not units:
        ap.error("no Parquet inputs")
    outputs = [args.df] + ([args.output] if args.output else [])
    paths = {p.resolve() for p, _ in units}
    paths.update([args.index.resolve(), Path(str(args.index)+".json").resolve()])
    for out in outputs:
        if out.resolve() in paths:
            ap.error("output, DF, index and data paths must differ")
        paths.add(out.resolve())
    fingerprint = hashlib.sha256()
    for p, group in units:
        st = p.stat()
        fingerprint.update(f"{p}:{group}:{st.st_size}:{st.st_mtime_ns}\n".encode())
    signature = dict(index=digest, files=fingerprint.hexdigest())
    ctx = mp.get_context("fork")
    if args.prepare:
        start = time.monotonic()
        with ctx.Pool(args.workers) as pool:
            df = prepare(pool, units)
        tmp = Path(str(args.df)+".partial")
        tmp.write_text(json.dumps(dict(**signature, **df)))
        tmp.replace(args.df)
        print("DF seconds", time.monotonic()-start, "global", len(df["common"]),
              "local", sum(map(len, df["local"].values())), flush=True)
    if args.output:
        start = time.monotonic()
        df = json.loads(args.df.read_text())
        if any(df[k] != v for k, v in signature.items()):
            raise ValueError("DF inputs changed")
        common = set(df["common"])
        excluded = {s: set(v) | common for s, v in df["local"].items()}
        count = hits = 0
        tmp = Path(str(args.output)+".partial")
        with ctx.Pool(args.workers) as pool, tmp.open("w") as f:
            for size, flagged in ordered_scan(pool, units[args.rank::args.nodes]):
                count += size
                hits += len(flagged)
                for doc_id in flagged:
                    print(doc_id, file=f)
        tmp.replace(args.output)
        print("scan seconds", time.monotonic()-start, "docs", count, "flagged", hits)


if __name__ == "__main__":
    main()
