"""Run from the checkout root with a new output directory and no external datasets."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess

import pyarrow as pa
import pyarrow.parquet as pq


def run(*args):
    binary = os.getenv("TIERDATA_RS", "tierdata-rs/target/release/tierdata-rs")
    subprocess.run([binary, *args, "--threads", "2"], check=True)


def main(root):
    pool = root / "pool"
    decisions = root / "dedup"
    index = root / "index"
    output = root / "final"
    root.mkdir(parents=True, exist_ok=False)
    pool.mkdir(parents=True)
    question = " ".join(f"question{i}" for i in range(19))
    article = "The library opens its reading room to local students every Saturday morning."
    docs = [article, article, question, "ACGT" * 100, "This document was withdrawn."]
    table = pa.table({
        "id": ["a", "b", "exam", "sequence", "withdrawn"],
        "text": docs, "lang": ["en"] * 5, "source_id": ["demo"] * 5,
        "bucket": ["web/demo/en"] * 5, "split": ["train"] * 5,
        "chars": list(map(len, docs)), "est_tokens": [len(t.split()) for t in docs],
    })
    pq.write_table(table, pool / "part-00000.parquet")
    evaluation = root / "eval.jsonl"
    evaluation.write_text(json.dumps({"text": question}) + "\n")
    blocklist = root / "drop.txt"
    blocklist.write_text("withdrawn\n")

    run("dedup", "all", "--sources", f"pool={pool}", "--run", decisions,
        "--profile", "v6", "--partitions", "4", "--id-col", "id")
    run("decontam", "build", "--input", pool, "--eval", evaluation, "--index", index,
        "--capacity", "1000")
    run("export", "--pool", pool, "--decisions", decisions / "out/pool",
        "--decontam-index", index, "--seq-guard", "tag", "--drop-ids", blocklist,
        "--batch", "1", "--out", output)

    kept = pq.read_table(output / "data/web/part-00000.parquet").to_pylist()
    drops = pq.read_table(output / "drops/part-00000.parquet").to_pylist()
    assert Counter(r["filter"] for r in drops) == {"dedup": 1, "decontam": 1, "drop_ids": 1}
    assert [(r["text"], r["seq_like"]) for r in kept] == [(article, False), (docs[3], True)]
    for row in drops:
        print(f"{row['id']} removed by {row['filter']}")
    print(f"Verified 5 inputs, 2 kept, 1 tagged. See {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
