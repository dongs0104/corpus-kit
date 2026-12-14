"""Route existing topic labels or supervised fastText predictions into mixer sources."""
from collections import Counter
import json
from pathlib import Path
import re

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from .common import digest, files, fresh, write


def labels(paths, args):
    if not args.pairs:
        return {}
    result = {}
    for line in args.pairs.read_text().splitlines():
        spec = json.loads(line)
        path = Path(spec["input"]).resolve()
        if path in result:
            raise ValueError("Duplicate label mapping")
        result[path] = [Path(name).resolve() for name in spec["labels"]]
        if not result[path] or len(set(result[path])) != len(result[path]):
            raise ValueError("Expected distinct label shards")
    if set(paths) != result.keys():
        raise ValueError("Expected labels for exactly the input files")
    return result


def aligned(paths, column):
    expected = 0
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(columns=["row", column], batch_size=8192):
            for row in batch.to_pylist():
                if type(row.get("row")) is not int or row["row"] != expected:
                    raise ValueError(f"Label row mismatch at {path}, expected {expected}")
                expected += 1
                yield row[column]


def route(args):
    if args.pairs and not args.column:
        raise ValueError("--pairs requires --column")
    paths = files(args.input.resolve())
    mapping = labels(paths, args)
    model = None
    if args.model:
        import fasttext
        model = fasttext.load_model(str(args.model))
    field = "_corpus_route"
    schema = pq.ParquetFile(paths[0]).schema_arrow
    if field in schema.names:
        raise ValueError(f"Reserved column {field}")
    counts = Counter()
    inputs = []
    label_types = set()

    def batches():
        for path in paths:
            source = pq.ParquetFile(path)
            if not source.schema_arrow.equals(schema):
                raise ValueError("Route one uniform schema at a time")
            side = mapping.get(path, [])
            iterator = aligned(side, args.column) if side else None
            hashes = [digest(p) for p in [path, *side]]
            for batch in source.iter_batches(batch_size=4096):
                if iterator is not None:
                    values = [next(iterator, None) for _ in range(len(batch))]
                elif model:
                    values = []
                    for text in batch.column("text").to_pylist():
                        if not isinstance(text, str) or not text.strip():
                            raise ValueError("Expected nonempty text")
                        prediction = model.f.predict(" ".join(text.split())+"\n", 1, 0., "strict")
                        values.append(prediction[0][1].removeprefix("__label__") if prediction else None)
                else:
                    values = batch.column(args.column).to_pylist()
                names = []
                for v in values:
                    if type(v) not in (int, str) or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,79}", str(v)):
                        raise ValueError("Expected one safe topic label per input row")
                    label_types.add(type(v))
                    if len(label_types) > 1:
                        raise ValueError("Inconsistent topic label types")
                    names.append("topic_" + str(v))
                counts.update(names)
                if len(counts) > args.max_topics:
                    raise ValueError("Too many topics, check the routing column")
                yield batch.append_column(field, pa.array(names))
            if iterator is not None and next(iterator, ...) is not ...:
                raise ValueError("Extra label rows")
            if hashes != [digest(p) for p in [path, *side]]:
                raise ValueError("Input changed during routing")
            inputs.append(dict(file=str(path.relative_to(args.input.resolve())), sha256=hashes[0], labels=hashes[1:]))

    with fresh(args.out) as out:
        ds.write_dataset(batches(), out/"data", format=ds.ParquetFileFormat(),
                         file_options=ds.ParquetFileFormat().make_write_options(compression="zstd"),
                         schema=schema.append(pa.field(field, pa.string())), partitioning=[field],
                         max_open_files=64, max_partitions=args.max_topics, use_threads=False,
                         max_rows_per_file=250000, max_rows_per_group=8192)
        if not counts:
            raise ValueError("No rows")
        sources = {k: dict(input="data/"+k, tokens="tokens/"+k, max_epochs=1) for k in sorted(counts)}
        write(out/"sources.json", dict(sources=sources))
        write(out/"routing.json", dict(inputs=inputs, counts=counts, column=args.column,
              model_sha256=digest(args.model) if model else None))
        print(f"Routed {sum(counts.values())} rows into {len(counts)} sources")
