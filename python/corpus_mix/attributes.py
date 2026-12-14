"""Two-pass, single-writer annotation. Original Unicode offsets survive normalization."""
from contextlib import ExitStack, closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3

import pyarrow as pa
import pyarrow.parquet as pq

from .common import digest, files, fresh, write

REGION = pa.struct([("kind", pa.string()), ("start", pa.int64()), ("end", pa.int64()),
                    ("key", pa.string()), ("frequency", pa.int64())])
ATTRS = pa.schema([("id", pa.string()), ("text_sha256", pa.string()),
                   ("quality", pa.float64()), ("regions", pa.list_(REGION))])


def train(args):
    import fasttext
    with fresh(args.out) as stage:
        model = fasttext.train_supervised(input=str(args.input), epoch=args.epochs,
                                          thread=1, verbose=0, dim=32, minCount=1)
        if len(model.labels) < 2:
            raise ValueError("Use at least two __label__ classes")
        model.save_model(str(stage / "model.bin"))
        write(stage / "training.json", dict(labels=model.labels, epochs=args.epochs,
                                            input_sha256=digest(args.input)))


def fingerprint(text):
    return hashlib.sha256(text.encode()).hexdigest()


def regions(text, min_chars, width):
    for paragraph in re.finditer(r"[^\r\n]+", text):
        value = paragraph.group()
        if len(value.strip()) >= min_chars:
            yield "paragraph", *paragraph.span(), fingerprint(" ".join(value.casefold().split()))
        if width:
            words = list(re.finditer(r"\S+", value))
            for i in range(len(words) - width + 1):
                a, b = words[i].start(), words[i + width - 1].end()
                key = fingerprint(" ".join(value[a:b].casefold().split()))
                yield "span", paragraph.start() + a, paragraph.start() + b, key


def batches(path):
    f = pq.ParquetFile(path)
    if not {"id", "text"} <= set(f.schema_arrow.names):
        raise ValueError(f"{path}: expected id and text")
    for batch in f.iter_batches(batch_size=256, columns=["id", "text"]):
        rows = batch.to_pylist()
        for row in rows:
            if row["id"] is None or not isinstance(row["text"], str):
                raise ValueError(f"{path}: null id or missing text")
        yield rows


def annotate(args):
    root = args.input.resolve()
    paths = files(root)
    model = None
    if args.model:
        import fasttext
        model = fasttext.load_model(str(args.model))
        if args.label not in model.labels:
            raise ValueError(f"Unknown quality label. Available: {model.labels}")
    if args.span_words < 0 or args.min_chars < 1:
        raise ValueError("Invalid span width or paragraph length")
    with fresh(args.out) as stage, ExitStack() as stack:
        index = None
        schema = ATTRS
        if args.index:
            from .region_index import Index
            index = Index(args.index, [str(p.relative_to(root)) for p in paths], stack)
            args.min_chars, args.span_words = index.config["min_chars"], index.config["span_words"]
            counts, records = index.counts, index.records
            region = pa.struct([*REGION, ("slot", pa.int64())])
            schema = ATTRS.set(3, pa.field("regions", pa.list_(region)))
        else:
            db = stack.enter_context(closing(sqlite3.connect(stage / "counts.sqlite")))
            db.execute("CREATE TABLE counts(kind TEXT, key TEXT, n INTEGER, PRIMARY KEY(kind,key)) WITHOUT ROWID")
            records = []
            for path in paths:
                records.append(dict(file=str(path.relative_to(root)), sha256=digest(path)))
                for batch in batches(path):
                    with db:
                        db.executemany("INSERT INTO counts VALUES (?,?,1) ON CONFLICT DO UPDATE SET n=n+1",
                                       ((kind, key) for row in batch for kind, _, _, key in
                                        regions(row["text"], args.min_chars, args.span_words)))
            counts = {kind: dict(unique=n, occurrences=total, repeated_keys=dup)
                      for kind, n, total, dup in db.execute(
                          "SELECT kind,count(*),sum(n),sum(n>1) FROM counts GROUP BY kind")}
        for path, record in zip(paths, records):
            target = stage / "parts" / record["file"]
            target.parent.mkdir(parents=True, exist_ok=True)
            with pq.ParquetWriter(target, schema, compression="zstd") as writer:
                for batch in batches(path):
                    scores = [None] * len(batch)
                    if model is not None:
                        # Request native (probability, label) pairs. Some wheels return
                        # repeated top scores in the batched NumPy array on NumPy 2.
                        scores = []
                        for r in batch:
                            line = " ".join(r["text"].split()) + "\n"
                            pairs = model.f.predict(line, -1, 0., "strict")
                            prob = next((p for p, label in pairs if label == args.label), 0.)
                            scores.append(min(1., max(0., prob)))
                    attrs = []
                    for row, score in zip(batch, scores):
                        matched = []
                        for kind, start, end, key in regions(row["text"], args.min_chars, args.span_words):
                            if index:
                                n, slot = index.lookup(kind, key)
                            else:
                                n, = db.execute("SELECT n FROM counts WHERE kind=? AND key=?", (kind, key)).fetchone()
                            if n > 1:
                                matched.append(dict(kind=kind, start=start, end=end, key=key, frequency=n))
                                if index:
                                    matched[-1]["slot"] = slot
                        attrs.append(dict(id=str(row["id"]), text_sha256=fingerprint(row["text"]),
                                          quality=score, regions=matched))
                    writer.write_table(pa.Table.from_pylist(attrs, schema=schema))
            if digest(path) != record["sha256"]:
                raise ValueError(f"Input changed during annotation: {path}")
            record["attributes_sha256"] = digest(target)
        write(stage / "attributes.json", dict(files=records, counts=counts, slots=index.size if index else None, span_words=args.span_words,
              min_chars=args.min_chars, model_sha256=digest(args.model) if model else None,
              label=args.label if model else None))
        print(json.dumps(counts))
