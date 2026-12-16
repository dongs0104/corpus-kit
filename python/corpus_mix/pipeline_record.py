"""Numeric run summaries. Match flags to decisions by file and row, not ID."""
from collections import Counter
from contextlib import closing
import gzip
import json
from pathlib import Path
import sqlite3
import tempfile

import yaml

from .pipeline_worker import atomic


def timing(root, stage):
    attempts = sorted((root / "attempts" / stage).glob("*/*.json"))
    reports = [json.loads(p.read_text()) for p in attempts]
    start = min(r["start"] for r in reports)
    end = max(r["end"] for r in reports if "end" in r)
    hosts = {f'{r["host"]}#{p.stem}': r["threads"] for p, r in zip(attempts, reports)}
    return dict(start=start, end=end, wall_seconds=end-start, hosts_used=len(hosts),
                threads_per_host=hosts, cpu_seconds=sum(r.get("cpu", 0) for r in reports))


def reference(path):
    data = json.loads(Path(path).read_text())
    raw = data["reason_counts"]
    # Marin writes a list indexed by mask. A mapping keyed by decimal mask is also accepted.
    counts = dict(enumerate(raw)) if isinstance(raw, list) else {int(k): v for k, v in raw.items()}
    result = dict(input_rows=data["input_rows"], surviving_rows=data["surviving_rows"])
    result["excluded"] = result["input_rows"] - result["surviving_rows"]
    for key, bit in (("exact_any", 4), ("fuzzy_any", 2), ("decon_any", 1)):
        result[key] = sum(n for mask, n in counts.items() if mask & bit)
    return result


def compare_ids(root, values, path):
    # Large ID lists can exceed head memory. Keep unique keys on local disk.
    with tempfile.TemporaryDirectory(dir=root) as tmp, closing(sqlite3.connect(Path(tmp) / "ids")) as db:
        db.execute("create table ids (id text primary key, bits integer) without rowid")
        insert = "insert into ids values (?,?) on conflict(id) do update set bits=bits|excluded.bits"
        db.executemany(insert, ((str(v), 1) for v in values))
        if path:
            with (gzip.open if path.endswith(".gz") else open)(path, "rt") as f:
                db.executemany(insert, ((line.rstrip("\r\n").split("\t", 1)[0], 2)
                                        for line in f if line.strip()))
        counts = dict(db.execute("select bits,count(*) from ids group by bits"))
    return dict(both=counts.get(3, 0), ours_only=counts.get(1, 0), reference_only=counts.get(2, 0))


def dropped_ids(folder, dedup):
    import pyarrow.parquet as pq
    for path in folder.rglob("*.parquet"):
        for batch in pq.ParquetFile(path).iter_batches(columns=["id", "keep"] if dedup else ["id"]):
            ids = batch.column(0)
            if dedup:
                import pyarrow.compute as pc
                ids = pc.filter(ids, pc.invert(batch.column(1)))
            yield from ids.to_pylist()


def flags(root, counts):
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    files = json.loads((root / "index/files.json").read_text())
    for i, src in enumerate(files):
        hits = pq.ParquetFile(root / f"scan/part-{i:08}.parquet")
        if not hits.metadata.num_rows:
            continue
        rel = Path(src["path"]).relative_to(counts["pool"])
        decisions = root / "dedup/out/pool" / rel
        keep = pq.ParquetFile(decisions).read(columns=["keep"]).column(0)
        for batch in hits.iter_batches(columns=["id", "row"]):
            counts["flagged_rows"] += len(batch)
            counts["removed"] += pc.sum(pc.take(keep, batch.column(1))).as_py()
            yield from batch.column(0).to_pylist()


def record(cfg, state, cache=None):
    if cache is None:
        cache = {}
    root = Path(cfg["run_dir"])
    stages, overlaps = {}, {}
    totals = Counter(exact=0, fuzzy=0, decontam=0, other=0)
    ref = cfg.get("reference", {})
    lists = ref.get("ids", {})
    if not state["completed"]:
        raise ValueError("no completed stages")
    src = json.loads((root / "dedup/summary.json").read_text())["sources"][0]
    rows = src["input"]
    for stage in state["completed"]:
        info = timing(root, stage)
        removed = dict.fromkeys(totals, 0)
        if stage == "dedup":
            removed["exact"] = src["removed_with_exact_copy"]
            removed["other"] = src["dropped_blank"]
            removed["fuzzy"] = src["removed"] - sum(removed.values())
        elif stage == "decontam":
            pool = root / "pool" if (root / "pool").exists() else Path(cfg["input"]["path"])
            counts = dict(pool=pool, flagged_rows=0, removed=0)
            if stage not in cache:
                cache[stage] = counts, compare_ids(root, flags(root, counts), lists.get(stage))
            counts, overlap = cache[stage]
            info.update(flagged_rows=counts["flagged_rows"], distinct_ids=overlap["both"] + overlap["ours_only"])
            removed["decontam"] = counts["removed"]
            if stage in lists:
                overlaps[stage] = overlap
        elif stage == "export":
            drops = Counter()
            kept = 0
            for path in (Path(state["out"]) / "_done").glob("*.json"):
                batch = json.loads(path.read_text())
                kept += batch["rows_kept"]
                drops.update(batch["dropped"])
            if (drops.pop("dedup", 0) != src["removed"] or
                    drops.pop("decontam", 0) != totals["decontam"] or kept + sum(drops.values()) != rows):
                raise ValueError("export counters disagree with dedup or scan")
            removed["other"] = sum(drops.values())
        if stage in lists and stage != "decontam":
            folder = root / "dedup/out/pool" if stage == "dedup" else Path(state["out"]) / "drops"
            if stage not in cache:
                cache[stage] = compare_ids(root, dropped_ids(folder, stage == "dedup"), lists[stage])
            overlaps[stage] = cache[stage]
        totals.update(removed)
        info.update(rows_in=rows, removed=removed)
        rows -= sum(removed.values())
        info.update(rows_out=rows)
        stages[stage] = info

    result = dict(stages=stages, totals=dict(input_rows=src["input"], removed=dict(totals),
                  surviving_rows=rows, wall_seconds=info["end"] - stages["dedup"]["start"],
                  cpu_hours=sum(s["cpu_seconds"] for s in stages.values()) / 3600))
    if ref:
        baseline = reference(ref["complete_json"])
        ours = dict(input_rows=src["input"], surviving_rows=rows, excluded=src["input"] - rows,
                    exact_any=totals["exact"], fuzzy_any=totals["fuzzy"],
                    decon_any=stages.get("decontam", {}).get("flagged_rows", 0))
        result["compare"] = dict(reference=baseline, ours=ours,
                                 difference={k: v - baseline[k] for k, v in ours.items()}, ids=overlaps)
    atomic(root / "record.yaml", yaml.safe_dump(result, sort_keys=False))
