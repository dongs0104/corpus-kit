"""Summarize completed stage attempts without requiring Python data packages."""
import argparse
from collections import defaultdict
import json
from pathlib import Path


def report(run):
    groups = defaultdict(list)
    records = (run / "stages.jsonl").read_bytes().splitlines(keepends=True)
    for raw in records:
        if not raw.endswith(b"\n"):
            continue  # last record still being appended
        record = json.loads(raw)
        groups[record["stage"], record["host"]].append(record)
    rows = []
    for (stage, host), attempts in groups.items():
        rows.append(dict(stage=stage, host=host, attempts=len(attempts),
                         tasks=sum(a["tasks_done"] for a in attempts),
                         failed=sum(a["failed"] for a in attempts),
                         worker_seconds=round(sum(a["wall"] for a in attempts), 3),
                         max_rss_mb=round(max(a["peak_rss_mb"] for a in attempts), 1)))
    return dict(hosts_with_work=sorted({row["host"] for row in rows if row["tasks"]}),
                summary_present=(run / "summary.json").is_file(), stages=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--min-hosts", type=int, default=0)
    args = parser.parse_args()
    if not (args.run / "stages.jsonl").exists():
        parser.error("no stage reports yet; use dedup status to inspect live claims")
    result = report(args.run)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print("Hosts reporting completed tasks:", len(result["hosts_with_work"]))
        print("Summary present:", result["summary_present"])
        print("stage      host                 attempts    tasks   failed   worker_s  max_rss_mb")
        for row in result["stages"]:
            print("{stage:10} {host:20} {attempts:8} {tasks:8} {failed:8} "
                  "{worker_seconds:10.3f} {max_rss_mb:11.1f}".format(**row))
    if len(result["hosts_with_work"]) < args.min_hosts:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
