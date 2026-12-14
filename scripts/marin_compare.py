"""Compare a single-shard run to the independent reference and optionally a default run."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def load(run):
    (path,) = (run / "out").glob("*/*.parquet")
    table = pq.ParquetFile(path)
    original = Path(table.metadata.metadata[b"dedup.input"].decode())
    t = table.read()
    keep = np.asarray(t["keep"])
    summary = json.loads((run / "summary.json").read_text())
    assert summary["kept"] == keep.sum()
    print(run.name, len(keep), "removed", (~keep).sum(), f"{100*(~keep).mean():.4f}%",
          "kept chars", summary["chars_kept"], "stage seconds",
          {s["stage"]: round(s["wall_s"], 3) for s in summary["stages"]})
    return original, keep, np.asarray(t["cluster_id"])


def compare(run, reference, default):
    path, keep, rep = load(run)
    ref = np.load(reference)
    assert ref.shape == keep.shape
    print("Rust-only removals", np.flatnonzero(~keep & ref).tolist(),
          "reference-only removals", np.flatnonzero(keep & ~ref).tolist())
    if default:
        other, base, base_rep = load(default)
        assert other == path
        buckets = pq.read_table(path, columns=["bucket"])["bucket"].to_pylist()
        # Language is optional. Category and dataset are the first two fields.
        sources = ["/".join(x.split("/")[:2]) for x in buckets]
        print("both removed", (~keep & ~base).sum())
        wanted = set()
        for label, mask, reps in [("Marin only", ~keep & base, rep), ("default only", keep & ~base, base_rep)]:
            ids = np.flatnonzero(mask)
            print(label, len(ids), Counter(sources[i] for i in ids).most_common(10))
            for i in ids[:6]:
                print(label, i, "->", reps[i], sources[i])
                wanted.update((int(i), int(reps[i])))
        offset = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=2048, columns=["text"]):
            for i in sorted(wanted):
                if offset <= i < offset + len(batch):
                    s = batch.column(0)[i-offset].as_py()
                    print(i, len(s), repr(s[:100]))
            offset += len(batch)
    return int(np.any(ref != keep))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--default", type=Path)
    raise SystemExit(compare(**vars(parser.parse_args())))
