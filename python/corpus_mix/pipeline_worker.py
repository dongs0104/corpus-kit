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
    return max(1, min(cores, cpu_quota() or cores) - 4)


def cpu_quota():
    """CPUs granted by the cgroup quota, or None without a quota."""
    quota = Path("/sys/fs/cgroup/cpu.max")
    if quota.exists():
        limit, period = quota.read_text().split()
        if limit != "max":
            return max(1, int(limit) // int(period))
    return None


def pin_to_quota():
    """With a CPU quota below the CPUs this process may use, keep to the first quota-many CPUs.

    Idle-priority work (decontam next to dedup) only runs on a CPU that normal work leaves idle, but on extra CPUs
    beyond the quota it would still spend the shared quota and throttle the normal work. Every job of the host picks
    the same CPUs, so idle work can only fill gaps."""
    cpus = sorted(os.sched_getaffinity(0))
    quota = cpu_quota()
    if quota and quota < len(cpus):
        os.sched_setaffinity(0, cpus[:quota])


def supervise(marker, host, threads, *args):
    """Run args, or several commands separated by --then one after another, until one fails or a stop arrives."""
    stop = False

    def cancel(*_):
        nonlocal stop
        stop = True

    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sig, cancel)
    marker = Path(marker)
    pin_to_quota()
    # No core files: a crashed worker with hundreds of GB resident would write them into the pod's disk.
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    threads = auto_threads() if threads == "auto" else int(threads)
    commands, current = [], []
    for a in args:
        if a == "--then":
            commands.append(current)
            current = []
        else:
            current.append(str(threads) if a == "{threads}" else a)
    commands.append(current)
    info = dict(host=host, threads=threads, start=time.time())
    atomic(marker, json.dumps(info))
    code = 0
    for command in commands:
        if stop or (marker.parent / "stop").exists():
            code = 1
            break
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
        code = proc.returncode if deadline is None else 1
        if code:
            break
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    info.update(end=time.time(), cpu=usage.ru_utime + usage.ru_stime, code=code)
    atomic(marker, json.dumps(info))
    return code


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
