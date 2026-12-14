"""pt_tokenize_ray.py: tokenize parquet on every node of a Ray cluster with the Rust worker `pt-tok` (or gigatoken).

  # multi-node: start a Ray cluster (e.g. scripts/ray_cluster.sh) and run this on the head node
  HOSTFILE=hosts.txt bash scripts/ray_cluster.sh -- \\
      python python/pt_tokenize_ray.py --src /data/corpus --out /data/tokenized --tokenizer tokenizer.json --eod '<|endoftext|>'
  # one machine: without RAY_ADDRESS / --address a local Ray instance is started
  python python/pt_tokenize_ray.py --src ... --out ... --tokenizer ... --eod ... --threads-per-node 16

One actor per node keeps one long-lived `pt-tok` process (all the node's cores, or --threads-per-node) fed through its
stdin. With --engine gigatoken the actor itself encodes with gigatoken on a thread pool of that size (one pool per
node; jsonl inputs are processed too). --engine auto (default) chooses like pt_tokenize.py, on the driver: rust if
pt-tok is built with the gigatoken feature and every input is parquet, else gigatoken if the package can encode the
tokenizer (probe texts), else rust. pt-tok's encoder ($PT_TOK_ENGINE, else auto for a gigatoken build, else hf) is
decided on the driver and passed to every node's pt-tok as --engine, so worker nodes do not need the variable; each
actor reports the engine its pt-tok uses (`pt-tok actors:` line).
The driver plans the tasks exactly like pt_tokenize.py (same files, row-group parts, output names and manifests), drops
those already done and hands the rest out biggest first: every node has --inflight tasks queued at a time and gets the
next one as soon as one finishes, so fast nodes take more work and no node idles at the end on a fixed share.
Each node writes the manifest of its own tasks; rerun the same command to finish what is missing.

Requirements: --src, --out, the tokenizer, this directory and the pt-tok binary (rust engine) or the gigatoken package
(gigatoken engine) must be reachable at the same paths on every node (shared filesystem, or the same install on every
node).

Prints one JSON line per node (tasks, tokens, busy seconds) and a summary line; exits non-zero if any task failed.
"""
import argparse, json, os, subprocess, sys, threading, time

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pt_tokenize as P  # noqa: E402


@ray.remote(num_cpus=0, max_concurrency=64)
class NodeTok:
    """one pt-tok per node; run() may be called concurrently: lines go in on stdin, results come back by prefix"""

    def __init__(self, a, sha, binary, threads, inflight, engine=""):
        sys.path.insert(0, HERE)
        import pt_tokenize as P
        self.P, self.a, self.sha = P, argparse.Namespace(**a), sha
        # engine: pt-tok's --engine, decided on the driver ("" = pt-tok's default, hf in a build without gigatoken)
        cmd = P.pt_tok_cmd(binary, self.a, threads, engine) + ["--inflight", str(inflight)]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                  bufsize=1)
        self.lock, self.wait, self.res = threading.Lock(), {}, {}
        self.host, self.threads, self.engine_arg = os.uname().nodename, threads, engine
        self.engine_line, self.engine_seen = None, threading.Event()
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._read_err, daemon=True).start()

    def _read_err(self):
        """pt-tok's stderr goes on to the actor's stderr; its first `pt-tok: engine ...` line is kept for info()"""
        for line in self.p.stderr:
            sys.stderr.write(line)
            if self.engine_line is None and line.startswith("pt-tok: engine"):
                self.engine_line = line.strip()
                self.engine_seen.set()
        self.engine_seen.set()

    def _read(self):
        for line in self.p.stdout:
            r = json.loads(line)
            self.res[r["prefix"]] = r
            ev = self.wait.pop(r["prefix"], None)
            if ev:
                ev.set()
        for ev in list(self.wait.values()):  # pt-tok died: wake everyone
            ev.set()

    def info(self):
        # pt-tok prints its engine after loading the tokenizer (gigatoken: after the code point scan, seconds)
        # Auto mode also prints the engine asynchronously. Wait before reporting readiness.
        if not self.engine_seen.wait(600):
            raise RuntimeError(f"{self.host}: timed out waiting for pt-tok startup")
        if self.engine_line is None:
            raise RuntimeError(f"{self.host}: pt-tok exited before reporting its engine")
        return dict(host=self.host, threads=self.threads, engine=self.engine_arg or "default",
                    pt_tok=self.engine_line)

    def run(self, t):
        ev = threading.Event()
        with self.lock:
            self.wait[t["prefix"]] = ev
            self.p.stdin.write(self.P.task_line(t, self.p.pid))
            self.p.stdin.flush()
        ev.wait()
        r = self.res.pop(t["prefix"], None) or dict(prefix=t["prefix"], error=f"pt-tok exited {self.p.poll()}")
        if "error" not in r:
            self.P.write_manifest(t, self.a, self.sha, r["docs"], r["tokens"], r["text_chars"], r["seconds"], "rust")
        r["host"] = self.host
        return r

    def close(self):
        self.p.stdin.close()
        return self.p.wait()


@ray.remote(num_cpus=0, max_concurrency=64)
class NodeGT:
    """gigatoken in the actor process: one thread pool per node shared by the --inflight tasks running in it"""

    def __init__(self, a, sha, threads):
        os.environ["RAYON_NUM_THREADS"] = str(threads)  # before the pool starts (first encode, in the engine's check)
        sys.path.insert(0, HERE)
        import pt_tokenize as P
        self.a, self.sha = argparse.Namespace(**dict(a, procs=threads)), sha
        n0 = len(os.listdir("/proc/self/task")) if os.path.isdir("/proc/self/task") else -1
        self.err, self.eng = None, None
        try:
            self.eng = P.GigatokenEngine(self.a)
        except Exception as e:
            self.err = f"{type(e).__name__}: {e}"
        n1 = len(os.listdir("/proc/self/task")) if os.path.isdir("/proc/self/task") else -1
        try:
            from gigatoken._parallel import in_worker_process
            worker = in_worker_process()
        except Exception:
            worker = None
        # pool_threads: threads started by the first parallel encode (the rayon pool); gigatoken's default would
        # have encoded sequentially if worker_process were true, so the engine passes parallel=True explicitly
        self.diag = dict(pool_threads=n1 - n0 if n0 >= 0 else None, worker_process=worker)
        self.host, self.threads = os.uname().nodename, threads

    def info(self):
        return dict(host=self.host, threads=self.threads, error=self.err, **self.diag)

    def run(self, t):
        if self.err:
            return dict(prefix=t["prefix"], error=self.err, host=self.host)
        try:
            m = self.eng.run(t, self.a, self.sha)
        except Exception as e:
            return dict(prefix=t["prefix"], error=f"{type(e).__name__}: {e}", host=self.host)
        return dict(prefix=t["prefix"], docs=m["docs"], tokens=m["tokens"], text_chars=m["text_chars"],
                    seconds=m["seconds"], host=self.host)

    def close(self):
        return 0


def main():
    t_start = time.time()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    P.add_common_args(ap)
    ap.add_argument("--engine", choices=["auto", "rust", "gigatoken"], default="auto",
                    help="rust = one pt-tok process per node; gigatoken = gigatoken inside the node's actor; auto = "
                         "rust if pt-tok is built with gigatoken (parquet inputs), else gigatoken if the package can "
                         "encode the tokenizer, else rust")
    P.add_gigatoken_args(ap)
    ap.add_argument("--address", default=os.environ.get("RAY_ADDRESS", "local"),
                    help="Ray cluster address (default: $RAY_ADDRESS, else 'local' = start a Ray instance on this machine)")
    ap.add_argument("--shard", default="", help="only these shards of the task list, e.g. 2/6,4/6 (same split as "
                    "pt_tokenize.py --shard, so other hosts or clusters can run the other shards)")
    ap.add_argument("--reserve-cpus", type=int, default=0, help="cores per node left free (default 0)")
    ap.add_argument("--threads-per-node", type=int, default=0,
                    help="pt-tok / gigatoken threads per node (default: the node's Ray CPU count - --reserve-cpus)")
    ap.add_argument("--nodes", type=int, default=0, help="use only the first N nodes (default: all)")
    ap.add_argument("--inflight", type=int, default=2,
                    help="tasks queued per node; pt-tok (or the gigatoken actor) runs them concurrently")
    a = ap.parse_args()
    if a.inflight < 1 or a.threads_per_node < 0 or a.nodes < 0:
        ap.error("--inflight must be positive and --threads-per-node and --nodes must be nonnegative")
    a.out, a.max_docs = os.path.abspath(a.out), 0
    binary = P.find_pt_tok(a.pt_tok)
    if a.engine == "rust" and not binary:
        sys.exit("pt-tok not found (build it with scripts/build_pt_tok.sh, or pass --pt-tok)")
    a.pt_tok = binary or ""
    sha = P.tok_sha(a.tokenizer)
    files = P.list_inputs(a.src)
    if not files:
        sys.exit(f"no input files in {a.src}")
    planned = P.make_tasks(files, a)
    # engine (on the driver): the same rules as pt_tokenize.py; the gigatoken check here is the probe without the code
    # point scan (every actor scans when it starts)
    all_parquet = all(t["src"].endswith(".parquet") for t in planned)
    engine, why, _ = P.pick_engine(a, binary, all_parquet, try_gigatoken=lambda: P.GigatokenEngine(a, scan=False))
    if engine == "python":
        sys.exit(f"--engine auto: no engine for Ray ({why}); build pt-tok or install gigatoken, or use pt_tokenize.py")
    rs_engine = P.pt_tok_engine(binary) if engine == "rust" else ""
    P.log_engine(f"engine {engine}" + (f" (pt-tok --engine {rs_engine or 'hf'} on every node)" if engine == "rust" else "")
                 + f" - {why}")
    if a.address == "local":
        ray.init(address="local", include_dashboard=False, log_to_driver=False,
                 num_cpus=a.threads_per_node or None)
    else:
        ray.init(address=a.address, log_to_driver=False)
    nodes = sorted((n for n in ray.nodes() if n["Alive"]), key=lambda n: n["NodeManagerAddress"])
    if not nodes:
        sys.exit("Ray has no live nodes")
    nodes = nodes[:a.nodes] if a.nodes else nodes
    cpus = [a.threads_per_node or max(1, int(x["Resources"].get("CPU", 1)) - a.reserve_cpus) for x in nodes]
    pin = lambda x: NodeAffinitySchedulingStrategy(node_id=x["NodeID"], soft=False)
    print(f"ray: {len(nodes)} nodes: " + ", ".join(f"{x['NodeManagerAddress']}({c} threads)" for x, c in zip(nodes, cpus)),
          flush=True)

    tasks = planned if engine == "gigatoken" else [t for t in planned if t["src"].endswith(".parquet")]
    if len(tasks) < len(planned):
        print("note: non-parquet inputs are skipped here (the Rust worker reads parquet); use pt_tokenize.py for them",
              flush=True)
    tasks = sorted(tasks, key=lambda t: -P.wt(t))
    if a.shard:
        sh = [tuple(map(int, x.split("/"))) for x in a.shard.split(",")]
        tasks = [t for i, t in enumerate(tasks) if any(i % n == k for k, n in sh)]
    todo = [t for t in tasks if not P.done(t, sha, a.key, eod=a.eod)]
    t_plan = time.time()
    print(f"plan: tasks {len(tasks)} todo {len(todo)} ({sum(P.wt(t) for t in todo)/2**30:.2f} GiB) in {t_plan - t_start:.1f}s",
          flush=True)
    if not todo:
        return
    if engine == "gigatoken":
        actors = [NodeGT.options(scheduling_strategy=pin(x)).remote(vars(a), sha, c) for x, c in zip(nodes, cpus)]
    else:
        actors = [NodeTok.options(scheduling_strategy=pin(x)).remote(vars(a), sha, binary, c, a.inflight, rs_engine)
                  for x, c in zip(nodes, cpus)]
    infos = ray.get([x.info.remote() for x in actors])
    if engine == "gigatoken":
        print("gigatoken actors: " + json.dumps(infos), flush=True)
        bad = [x for x in infos if x.get("error")]
        if bad:
            sys.exit(f"--engine gigatoken: {bad[0]['host']}: {bad[0]['error']}")
    else:
        print("pt-tok actors: " + json.dumps(infos), flush=True)
    t0 = time.time()
    queue, running, fails, tok = list(todo), {}, 0, 0
    stats = {k: dict(host=infos[k]["host"], node_id=nodes[k]["NodeID"], threads=infos[k]["threads"],
                     tasks=0, failed=0, tokens=0, task_seconds=0.0, last_done=0.0)
             for k in range(len(actors))}
    for _ in range(a.inflight):          # fill every node's queue, round-robin
        for k, x in enumerate(actors):
            if queue:
                t = queue.pop(0); running[x.run.remote(t)] = (k, t)
    while running:
        ready, _ = ray.wait(list(running), num_returns=1)
        k, t = running.pop(ready[0])
        r = ray.get(ready[0])
        st = stats[k]
        if "error" in r:
            st["failed"] += 1
            fails += 1; print(f"FAIL {t['prefix']}: {r['error']}", flush=True)
        else:
            st["tasks"] += 1; st["tokens"] += r["tokens"]; st["task_seconds"] += r["seconds"]; tok += r["tokens"]
        st["last_done"] = round(time.time() - t0, 1)
        if queue:
            t = queue.pop(0); running[actors[k].run.remote(t)] = (k, t)
    ray.get([x.close.remote() for x in actors])
    run_s = time.time() - t0
    for k in sorted(stats):
        print(json.dumps(stats[k]), flush=True)
    wall = time.time() - t_start
    print(json.dumps(dict(summary="queue", nodes=len(nodes), tasks=len(todo), failed=fails, tokens=tok,
                          plan_s=round(t_plan - t_start, 1), actors_s=round(t0 - t_plan, 1), run_s=round(run_s, 1),
                          wall_s=round(wall, 1), tok_per_s=round(tok / max(wall, 1e-6)))), flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
