"""Render the offline eval catalog to text Parquet for tierdata-rs decontam build."""
import argparse
import csv
import hashlib
import json
from itertools import chain
from pathlib import Path
import sys

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from dedup_decontam import CATALOG, local_evals, records


def supplements(gpqa, hle, report):
    if gpqa:
        paths = sorted(p for p in gpqa.rglob("*") if p.suffix.lower() == ".csv")
        if not paths:
            raise ValueError("no GPQA CSV files")
        for path in paths:
            with path.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                fields = CATALOG["aa"]["gpqa_diamond"]["text_fields"]
                if path.stem == "gpqa_experts":
                    fields = ("Description of Expertise", "Qualifications")
                if not set(fields).issubset(reader.fieldnames or []):
                    raise ValueError(f"unrecognized GPQA CSV columns in {path}")
                name = "local/" + path.stem
                report.setdefault("sha256", {})[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
                yield name, path, ("\n\n".join(r[k] for k in fields if r[k] and r[k].strip()) for r in reader)
    if hle:
        yield "local/hle", hle, (r["text"] for r in records(hle, ["text"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gpqa", type=Path, help="directory containing local GPQA CSVs")
    parser.add_argument("--hle", type=Path, help="optional prepared HLE text shard")
    args = parser.parse_args()
    report = {"missing": [], "revision_differences": {}, "loaded": {}}
    tmp = args.output.with_suffix(".tmp")
    with pq.ParquetWriter(tmp, pa.schema([("text", pa.string())]), compression="zstd") as writer:
        batch = []
        for name, path, rows in chain(local_evals(args.root, report), supplements(args.gpqa, args.hle, report)):
            report["loaded"].setdefault(name, []).append(str(path))
            for text in rows:
                if text:
                    counts = report.setdefault("rows", {})
                    counts[name] = counts.get(name, 0) + 1
                    batch.append(text)
                if len(batch) == 8192:
                    writer.write_table(pa.table({"text": batch}))
                    batch.clear()
        if batch:
            writer.write_table(pa.table({"text": batch}))
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2))
    tmp.replace(args.output)
