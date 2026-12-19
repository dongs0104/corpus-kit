"""Plan and supervise a shared-filesystem curation run."""
import argparse
import fcntl
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time

import yaml

from .pipeline_worker import atomic
from .pipeline_record import record

WORKER = Path(__file__).with_name("pipeline_worker.py").resolve()
KIT = Path(os.environ.get("CORPUS_KIT", WORKER.parents[2] / "scripts/corpus-kit"))
BIN = Path(os.environ.get("TIERDATA_RS", KIT.parent / "tierdata-rs")).resolve()
LAUNCH = KIT.with_name("dedup_multinode.sh")
if not LAUNCH.exists():
    LAUNCH = KIT.parents[1] / "tierdata-rs/scripts/dedup_multinode.sh"


def check(obj, label, required, optional=""):
    if not isinstance(obj, dict):
        raise ValueError(f"{label} must be a mapping")
    for key in obj:
        if key not in (required + " " + optional).split():
            raise ValueError(f"unknown key {label}.{key}")
    for key in required.split():
        if key not in obj:
            raise ValueError(f"missing {label}.{key}")


def config(path):
    cfg = yaml.safe_load(path.read_text())
    check(cfg, "pipeline", "name run_dir input stages", "hosts threads reference")
    inp, stages = cfg["input"], cfg["stages"]
    check(inp, "input", "path", "id_col text_col source_col normalize")
    check(stages, "stages", "dedup decontam export", "mix")
    ded, dec, exp = (stages[k] for k in ("dedup", "decontam", "export"))
    check(ded, "dedup", "", "profile exempt_col exempt_values partitions")
    check(dec, "decontam", "eval", "source_col source_map capacity")
    check(exp, "export", "out", "filters batch seq_guard drop_ids")
    if ("exempt_col" in ded) != ("exempt_values" in ded):
        raise ValueError("set exempt_col and exempt_values together")
    if exp.get("filters", ["dedup", "decontam"]) != ["dedup", "decontam"]:
        raise ValueError("export.filters must be [dedup, decontam] in this order")
    if "mix" in stages:
        check(stages["mix"], "mix", "config", "tokenize")
    if "reference" in cfg:
        ref = cfg["reference"]
        check(ref, "reference", "complete_json", "name ids")
        check(ref.get("ids", {}), "reference.ids", "", "dedup decontam export")
    hosts = cfg.setdefault("hosts", "auto")
    if isinstance(hosts, dict):
        check(hosts, "hosts", "hostfile")
    elif hosts != "auto" and not isinstance(hosts, list):
        raise ValueError("hosts must be auto, a list or {hostfile: path}")
    cfg.setdefault("threads", "auto")
    inp.setdefault("id_col", "id")
    inp.setdefault("text_col", "text")

    ref = cfg.get("reference", {})
    fields = [
        (cfg, "run_dir", "input stages reference hosts"),
        (inp, "path", ""), (ded, "exempt_values", ""), (dec, "eval source_map", ""),
        (exp, "out drop_ids", "filters"), (stages.get("mix", {}), "config", ""),
        (ref, "complete_json", "ids"), (ref.get("ids", {}), "dedup decontam export", ""),
    ]
    if isinstance(hosts, dict):
        fields.append((hosts, "hostfile", ""))
    for obj, paths, nested in fields:
        for key, v in obj.items():
            if key in nested.split() or (key == "threads" and v == "auto"):
                continue
            if key in ("threads", "partitions", "capacity", "batch"):
                if type(v) != int or v < 1:
                    raise ValueError(f"{key} must be a positive integer")
            elif key in ("normalize", "tokenize"):
                if type(v) != bool:
                    raise ValueError(f"{key} must be boolean")
            elif not isinstance(v, str) or not v:
                raise ValueError(f"{key} must be a nonempty string")
            elif key in paths.split():
                obj[key] = str((path.parent / v).resolve())

    root, out, src = map(Path, [cfg["run_dir"], exp["out"], inp["path"]])
    if (root.is_relative_to(src) or out.is_relative_to(src) or root.is_relative_to(out)
            or src.is_relative_to(root) or src.is_relative_to(out)):
        raise ValueError("keep run and export outputs separate from input and run_dir outside export.out")
    if out.is_relative_to(root) and out.relative_to(root).parts[0] in (
            "dedup", "index", "scan", "pool", "mix", "attempts", "record.yaml", "state.json"):
        raise ValueError("export.out overlaps pipeline files")
    return cfg


def hosts(spec):
    if spec == "auto":
        default = Path("/horovod/generated/hostfile")
        if default.exists():
            spec = {"hostfile": default}
        elif os.getenv("SLURM_JOB_NODELIST"):
            spec = subprocess.check_output(["scontrol", "show", "hostnames",
                                            os.environ["SLURM_JOB_NODELIST"]], text=True).split()
        else:
            spec = ["localhost"]
    if isinstance(spec, dict):
        spec = [words[0] for line in Path(spec["hostfile"]).read_text().splitlines()
                if (words := line.partition("#")[0].split())]
    ips = subprocess.run(["hostname", "-I"], capture_output=True, text=True).stdout.split()
    local = {ipaddress.ip_address(ip) for ip in ips}
    found = []
    for name in spec:
        if not isinstance(name, str) or not re.fullmatch(r"[\w.:][\w.:-]*", name, re.ASCII):
            raise ValueError(f"invalid host {name!r}")
        result = subprocess.run(["getent", "hosts", name], capture_output=True, text=True)
        addresses = [ipaddress.ip_address(line.split()[0]) for line in result.stdout.splitlines() if line.strip()]
        if result.returncode or not addresses:
            print(f"skipping unresolved host {name}", file=sys.stderr)
            continue
        found.append((name, any(ip.is_loopback or ip in local for ip in addresses)))
    if not found:
        raise ValueError("no resolvable hosts")
    return sorted(found, key=lambda h: not h[1])


def commands(cfg, nodes):
    """Phases in order; the steps of one phase run at the same time."""
    root = Path(cfg["run_dir"])
    inp, stages = cfg["input"], cfg["stages"]
    ded, dec, exp = (stages[k] for k in ("dedup", "decontam", "export"))
    pool = Path(inp["path"])
    run, index = root / "dedup", root / "index"
    id_col, text_col = inp["id_col"], inp["text_col"]
    if inp.get("normalize") or pool.is_file() or (id_col, text_col) != ("id", "text"):
        yield [("dedup", "normalize", [([sys.executable, WORKER, "normalize", pool, root / "pool",
                                         id_col, text_col], nodes[0])])]
        pool = root / "pool"
    threads = ["--threads", "{threads}"]
    poll = ["--poll-sec", "1"]
    options = [arg for k, v in ded.items() for arg in ("--" + k.replace("_", "-"), v)]
    yield [("dedup", "plan", [([BIN, "dedup", "plan", "--run", run, "--sources", f"pool={pool}",
                               "--id-col", "id", *options, *threads], nodes[0])])]
    # Every host runs every dedup stage; cluster and simmerge go to the alive worker with the most memory.
    dedup = [LAUNCH, "worker", "--bin", BIN, "--run", run, *threads, "--", *poll]
    build = dict(dec)
    if "source_col" in inp:
        build.setdefault("source_col", inp["source_col"])
    options = [arg for k, v in build.items() for arg in ("--" + k.replace("_", "-"), v)]
    # Decontam reads only the pool, so it runs next to dedup at idle priority and takes the CPU that dedup leaves free
    # (stage barriers, single-task stages, I/O waits). Every host joins the index build through claim queues in
    # index.work (the result equals a one-host build), then scans.
    build = [BIN, "decontam", "build", "--input", pool, "--index", index, "--work", root / "index.work",
             *options, *poll, *threads, "--background"]
    scan = [BIN, "decontam", "scan", "--row-col", "row", "--index", index, "--out", root / "scan", *poll, *threads,
            "--background"]
    yield [("dedup", "all", [(dedup, n) for n in nodes]),
           ("decontam", "build+scan", [([*build, "--then", *scan], n) for n in nodes])]
    export = [BIN, "export", "--pool", pool, "--decisions", run / "out/pool", "--decontam-index",
              index, "--batch", exp.get("batch", 64), "--out", exp["out"], *poll, *threads]
    for key in ("drop_ids", "seq_guard"):
        if key in exp:
            export.extend(["--" + key.replace("_", "-"), exp[key]])
    yield [("export", "export", [(export, n) for n in nodes])]
    if "mix" in stages:
        mix = [KIT, "mix", "plan", "--config", stages["mix"]["config"], "--out", root / "mix"]
        if stages["mix"].get("tokenize"):
            mix.append("--tokenize")
        yield [("mix", "mix", [(mix, nodes[0])])]


def launch(groups, threads, dry):
    """Start every job of every (folder, jobs) group, then wait for all; one failure stops them all."""
    processes = {}
    try:
        for group, jobs in groups:
            if not dry:
                group.mkdir(parents=True)
            for i, (args, (name, local)) in enumerate(jobs):
                marker = group / f"{i}.json"
                cmd = list(map(str, [sys.executable, WORKER, marker, name, threads, *args]))
                if not local:
                    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", name, shlex.join(cmd)]
                print(group.name, name, shlex.join(cmd) if dry else f"log {marker.with_suffix('.log')}", flush=True)
                if not dry:
                    with marker.with_suffix(".log").open("w") as log:
                        processes[subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                                   stdin=subprocess.DEVNULL)] = marker
        while processes:
            for p, marker in list(processes.items()):
                if p.poll() is None:
                    continue
                del processes[p]
                if p.returncode or not marker.exists() or json.loads(marker.read_text()).get("code") != 0:
                    raise ValueError(f"worker failed, see {marker.with_suffix('.log')}")
            if processes:
                time.sleep(.1)
    finally:
        if processes:
            for group in {m.parent for m in processes.values()}:
                (group / "stop").touch()
            for p in processes:
                try:
                    p.wait(timeout=40)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()


def status(root, cfg):
    for stage in ("dedup", "decontam", "export", "mix"):
        if stage not in cfg["stages"]:
            continue
        attempts = sorted((root / "attempts" / stage).glob("*/*.json"))
        if not attempts:
            print(stage, "pending")
        for marker in attempts:
            info = json.loads(marker.read_text())
            code = info.get("code")
            with marker.with_suffix(".log").open("rb") as log:
                log.seek(max(0, os.fstat(log.fileno()).st_size - 512))
                last = log.read().decode(errors="replace").strip().splitlines()
            print(stage, marker.parent.name, info["host"], marker.stem,
                  "running" if code is None else "failed" if code else "done",
                  last[-1][:160] if last else "", flush=True)
    if (root / "dedup/plan.json").exists():
        subprocess.run([BIN, "dedup", "status", "--run", root / "dedup"], check=True)
    out = Path(cfg["stages"]["export"]["out"])
    print("scan files", len(list((root / "scan").glob("*.parquet"))),
          "export batches", len(list((out / "_done").glob("*.json"))))


def execute(cfg, root, state, nodes):
    previous = len(state["completed"])
    cache = {}
    for phase in commands(cfg, nodes):
        steps, done = [], len(state["completed"])
        for stage, step, jobs in phase:
            if stage in state["completed"]:
                continue
            if step in ("normalize", "plan") and (root / "dedup/plan.json").exists():
                continue
            if step == "mix" and (root / "mix/training-plan.json").exists():
                state["completed"].append(stage)
                continue
            steps.append((stage, step, jobs))
        if steps:
            stamp = time.time_ns()
            groups = [(root / "attempts" / stage / f"{stamp}-{step}", jobs) for stage, step, jobs in steps]
            if any(step == "build+scan" for _, step, _ in steps):
                # The head lock excludes another live builder, even on resume.
                lock = root / "build.lock"
                if lock.exists():
                    lock.rmdir()
                lock.mkdir()
                try:
                    if (root / "index").exists() and not (root / "index/index.json").exists():
                        (root / "index").rename(root / f"incomplete-{time.time_ns()}")
                    launch(groups, cfg["threads"], False)
                finally:
                    lock.rmdir()
            else:
                launch(groups, cfg["threads"], False)
            state["completed"].extend(stage for stage, step, _ in steps if step not in ("normalize", "plan"))
        if len(state["completed"]) > done:
            atomic(root / "state.json", json.dumps(state))
            record(cfg, state, cache)
    if len(state["completed"]) == previous:
        record(cfg, state)


def run(args):
    cfg = config(args.config.resolve())
    root = Path(cfg["run_dir"])
    if args.action == "plan":
        for phase in commands(cfg, hosts(cfg["hosts"])):
            launch([(root / "attempts" / stage / step, jobs) for stage, step, jobs in phase], cfg["threads"], True)
        return
    if args.action == "status":
        status(root, cfg)
        return
    fingerprint = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    if args.action == "run":
        root.parent.mkdir(parents=True, exist_ok=True)
    with root.with_name(f".{root.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = root / "state.json"
        state = json.loads(path.read_text()) if path.exists() else None
        if args.action == "run" and args.force_new and state:
            suffix = f".previous-{time.time_ns()}"
            out = Path(state["out"])
            if not out.is_relative_to(root) and (out / "export.json").exists():
                out.rename(out.with_name(out.name + suffix))
            root.rename(root.with_name(root.name + suffix))
            state = None
        if state is None:
            if args.action != "run":
                raise ValueError("no run state")
            root.mkdir(exist_ok=True)
            if any(root.iterdir()):
                raise ValueError("run_dir contains unrelated files")
            out = Path(cfg["stages"]["export"]["out"])
            if out.exists() and any(out.iterdir()):
                raise ValueError("new export.out must be empty")
            state = dict(fingerprint=fingerprint, completed=[], out=cfg["stages"]["export"]["out"])
            atomic(path, json.dumps(state))
        if fingerprint != state["fingerprint"]:
            raise ValueError("changed config, use a fresh run_dir or run --force-new")
        if args.action == "run":
            execute(cfg, root, state, hosts(cfg["hosts"]))
        else:
            record(cfg, state)
        print(root / "record.yaml")


def main():
    parser = argparse.ArgumentParser(prog="corpus-kit pipeline")
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("plan", "run", "status", "record"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--config", required=True, type=Path)
        if name == "run":
            cmd.add_argument("--force-new", action="store_true")
    args = parser.parse_args()

    def terminate(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    try:
        run(args)
    except KeyboardInterrupt:
        sys.exit("pipeline interrupted")
    except (OSError, ValueError, KeyError, yaml.YAMLError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
