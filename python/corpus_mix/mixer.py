"""Apply policies to verified attributes without modifying the source Parquet."""
from collections import Counter
import json
import sqlite3

import pyarrow as pa
import pyarrow.parquet as pq

from .attributes import fingerprint
from .common import digest, files, fresh, write


def merge(ranges):
    merged = []
    for start, end in sorted(ranges):
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return merged


def edit(row, attr, seen, args):
    text = row["text"]
    if str(row["id"]) != attr["id"] or fingerprint(text) != attr["text_sha256"]:
        raise ValueError("Attribute alignment error")
    if args.min_quality is not None and attr["quality"] < args.min_quality:
        return "quality", [], []
    matched, cuts, pending = [], [], {}
    for region in attr["regions"]:
        kind = region["kind"]
        key = kind, region["key"]
        start, end = region["start"], region["end"]
        if not 0 <= start < end <= len(text):
            raise ValueError("Invalid attribute offsets")
        action = getattr(args, kind)
        if action == "keep" or region["frequency"] < args.min_frequency:
            continue
        if key not in pending and not seen.execute("SELECT 1 FROM seen WHERE kind=? AND key=?", key).fetchone():
            pending[key] = start, end
            continue
        # A sliding window must not erase the first occurrence through self-overlap.
        if key in pending and pending[key][1] > start:
            continue
        matched.append(region)
        if action == "drop":
            return kind, matched, []
        if action == "remove":
            cuts.append((start, end))
    cuts = merge(cuts)
    if cuts:
        pieces, cursor = [], 0
        for start, end in cuts:
            pieces.append(text[cursor:start])
            cursor = end
        pieces.append(text[cursor:])
        text = args.replacement.join(pieces).strip()
    if len(text.strip()) < args.min_remaining:
        return "short", matched, cuts
    surviving = [k for k, (a, b) in pending.items() if not any(a < d and b > c for c, d in cuts)]
    seen.executemany("INSERT INTO seen VALUES (?,?)", surviving)
    if cuts:
        row["text"] = text
        if "chars" in row:
            row["chars"] = len(text)
        for key in ("est_tokens", "token_count"):
            if key in row:
                row[key] = None
    return "edited" if cuts else "kept", matched, cuts


def build(args):
    if args.min_quality is not None and not 0 <= args.min_quality <= 1:
        raise ValueError("min-quality must be in [0,1]")
    if args.min_remaining < 1 or args.min_frequency < 2:
        raise ValueError("Require min-remaining >= 1 and min-frequency >= 2")
    meta = args.attributes / "attributes.json"
    config = json.loads(meta.read_text())
    if args.min_quality is not None and not config["model_sha256"]:
        raise ValueError("Quality filtering requires scored attributes")
    if args.span != "keep" and not config["span_words"]:
        raise ValueError("Run annotate with --span-words first")
    paths = files(args.input)
    if [str(p.relative_to(args.input)) for p in paths] != [r["file"] for r in config["files"]]:
        raise ValueError("Input shard set changed")
    totals = Counter()
    score_sum = 0.
    outputs = {}
    with fresh(args.out) as stage, (stage / "audit.jsonl").open("w") as audit:
        db = sqlite3.connect(stage.parent / "seen.sqlite")
        db.execute("CREATE TABLE seen(kind TEXT,key TEXT,PRIMARY KEY(kind,key)) WITHOUT ROWID")
        for path, record in zip(paths, config["files"]):
            side = args.attributes / "parts" / record["file"]
            if digest(path) != record["sha256"] or digest(side) != record["attributes_sha256"]:
                raise ValueError(f"Input or attributes changed: {path}")
            src, attrs = pq.ParquetFile(path), pq.ParquetFile(side)
            target = stage / "data" / record["file"]
            target.parent.mkdir(parents=True, exist_ok=True)
            schema = pa.schema([f.with_nullable(True) if f.name in ("est_tokens", "token_count") else f
                                for f in src.schema_arrow])
            with pq.ParquetWriter(target, schema, compression="zstd") as writer:
                offset = 0
                for data, info in zip(src.iter_batches(256), attrs.iter_batches(256), strict=True):
                    kept = []
                    with db:
                        for row, attr in zip(data.to_pylist(), info.to_pylist(), strict=True):
                            result, hits, cuts = edit(row, attr, db, args)
                            totals[result] += 1
                            if hits or result != "kept":
                                print(json.dumps(dict(part=record["file"], row=offset, id=attr["id"],
                                      result=result, hits=hits, removed=cuts, score=attr["quality"])), file=audit)
                            if result in ("kept", "edited"):
                                kept.append(row)
                                score_sum += attr["quality"] or 0.
                            offset += 1
                    if kept:
                        writer.write_table(pa.Table.from_pylist(kept, schema=schema))
            outputs[record["file"]] = dict(size=target.stat().st_size, rows=pq.ParquetFile(target).metadata.num_rows)
        db.close()
        n = totals["kept"] + totals["edited"]
        summary = dict(outputs=outputs, rows_in=sum(totals.values()), rows_kept=n, outcomes=dict(totals),
                       attributes_sha256=digest(meta), model_sha256=config["model_sha256"],
                       mean_quality=score_sum/n if n and config["model_sha256"] else None,
                       policy={k: getattr(args, k) for k in ("min_quality", "paragraph", "span",
                                                            "min_remaining", "min_frequency", "replacement")})
        write(stage / "mix.json", summary)
        print(json.dumps(summary))
