"""Exercise each built-in profile on the same small controlled corpus."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq


def compare(worker, directory):
    original = "The library reading room opens on Saturday mornings for local students and teachers."
    records = dict(original=original, copy=original,
                   year_a="Report 2024 for 125 students in class 12 at school 31 with score 90",
                   year_b="Report 2025 for 210 students in class 18 at school 47 with score 83",
                   short_a="Hello   World", short_b="hello world",
                   blank="   ", korean="서울 도서관은 주말에도 문을 엽니다.",
                   korean_copy="서울 도서관은 주말에도 문을 엽니다.")
    records["study"] = " ".join(f"measurement{n}" for n in range(100))
    records["study_plus"] = records["study"] + " appendix"
    buckets = ["science/marin-hero::biocorpus/en" if name.startswith("study") else "web/example/en"
               for name in records]
    path = directory / "part-00000.parquet"
    pq.write_table(pa.table(dict(id=list(records), text=list(records.values()), bucket=buckets)), path)
    expected = {"default": ["copy", "year_b", "short_b", "korean_copy"],
                "marin": ["copy", "short_b", "blank", "korean_copy", "study"],
                "v6": ["copy", "short_b", "blank", "korean_copy"]}
    for profile in ("default", "marin", "v6"):
        run = directory / profile
        subprocess.run([worker, "dedup", "all", "--profile", profile, "--run", run,
                        "--sources", f"fixture={path}", "--id-col", "id",
                        "--threads", "2", "--partitions", "4"], check=True, stdout=subprocess.DEVNULL)
        stats = json.loads((run / "summary.json").read_text())
        decisions = pq.read_table(run / "out/fixture" / path.name).to_pylist()
        removed = [row["id"] for row in decisions if not row["keep"]]
        if removed != expected[profile]:
            raise ValueError(f"Unexpected {profile} decisions: {removed}")
        print(f"{profile:8} kept {stats['kept']}/{len(records)}  removed {', '.join(removed)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", default=os.environ.get("TIERDATA_RS", "tierdata-rs/target/release/tierdata-rs"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        compare(args.worker, Path(temp))
