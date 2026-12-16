"""One foreground command on a shared filesystem. Also invoked directly via SSH."""
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time


def atomic(path, content):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(content)
    tmp.replace(path)


def auto_threads():
    cores = len(os.sched_getaffinity(0))
    quota = Path("/sys/fs/cgroup/cpu.max")
    if quota.exists():
        limit, period = quota.read_text().split()
        if limit != "max":
            cores = min(cores, int(limit) // int(period))
    return max(1, cores - 4)


def supervise(marker, host, threads, *args):
    stop = False

    def cancel(*_):
        nonlocal stop
        stop = True

    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sig, cancel)
    marker = Path(marker)
    threads = auto_threads() if threads == "auto" else int(threads)
    command = [str(threads) if a == "{threads}" else a for a in args]
    info = dict(host=host, threads=threads, start=time.time())
    atomic(marker, json.dumps(info))
    if stop or (marker.parent / "stop").exists():
        atomic(marker, json.dumps(dict(info, code=1, end=time.time(), cpu=0)))
        return 1
    proc = subprocess.Popen(command, start_new_session=True)
    deadline = None
    while proc.poll() is None:
        if deadline is None and (stop or (marker.parent / "stop").exists()):
            os.killpg(proc.pid, signal.SIGTERM)
            deadline = time.monotonic() + 30
        if deadline and time.monotonic() > deadline:
            os.killpg(proc.pid, signal.SIGKILL)
        try:
            proc.wait(timeout=0.2)
        except subprocess.TimeoutExpired:
            pass
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    info.update(end=time.time(), cpu=usage.ru_utime + usage.ru_stime,
                code=proc.returncode if deadline is None else 1)
    atomic(marker, json.dumps(info))
    return info["code"]


def normalize(src, out, id_col, text_col):
    """Adapt simple Parquet corpora to the normalized pool schema, in batches."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    src, out = Path(src), Path(out)
    out.mkdir(exist_ok=True)
    files = [src] if src.is_file() else sorted(src.rglob("*.parquet"))
    for i, path in enumerate(files):
        target = out / f"part-{i:08}.parquet"
        if target.exists():
            continue
        tmp = target.with_suffix(".tmp")
        writer = None
        try:
            for batch in pq.ParquetFile(path).iter_batches(batch_size=8192):
                cols = dict(zip(batch.schema.names, batch.columns))
                cols["id"] = cols[id_col]
                cols["text"] = cols[text_col]
                for key, default in dict(lang="und", source_id="pool", bucket="pool", split="train").items():
                    if key not in cols:
                        cols[key] = pa.repeat(default, len(batch))
                if "chars" not in cols:
                    cols["chars"] = pc.cast(pc.utf8_length(cols["text"]), pa.int64())
                if "est_tokens" not in cols:
                    cols["est_tokens"] = pa.repeat(0, len(batch))
                table = pa.table(cols)
                if writer is None:
                    writer = pq.ParquetWriter(tmp, table.schema)
                writer.write_table(table)
        finally:
            if writer:
                writer.close()
        if writer:
            tmp.replace(target)


if __name__ == "__main__":
    if sys.argv[1] == "normalize":
        normalize(*sys.argv[2:])
    else:
        sys.exit(supervise(*sys.argv[1:]))
