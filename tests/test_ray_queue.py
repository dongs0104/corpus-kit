"""Ray queue mode (pt_tokenize_ray.py) on a local Ray instance must write the same files as pt_tokenize.py.

  python tests/test_ray_queue.py [--tokenizer tokenizer.json] [--eod TOKEN] [--pt-tok PATH] [--threads 4]

Skipped (exit 0) when ray is not installed. Uses the small synthetic BPE unless --tokenizer is given.
Runs the rust engine (pt-tok with $PT_TOK_ENGINE=hf), auto (pt-tok's engine passed by the driver: gigatoken in a build
with the feature) and the gigatoken engine when the gigatoken package is installed (--engines to choose).
Multi-node runs use the same code path with RAY_ADDRESS pointing at a cluster (see scripts/ray_cluster.sh).
"""
import argparse, json, os, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "python")]
import synth  # noqa: E402
import pt_tokenize as P  # noqa: E402
from test_byte_identical import Fail, same_tree, tokenize  # noqa: E402


def have_gigatoken():
    try:
        import gigatoken  # noqa: F401
        return True
    except ImportError:
        return False


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--eod", default="<|endoftext|>")
    ap.add_argument("--pt-tok", default="")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--work", default="")
    ap.add_argument("--address", default="local", help="Ray cluster address with the work directory mounted on each node")
    ap.add_argument("--expect-nodes", type=int, default=0)
    ap.add_argument("--engines", default="", help="comma-separated; default: rust,auto, plus gigatoken if installed")
    a = ap.parse_args(argv)
    try:
        import ray  # noqa: F401
    except ImportError:
        print("SKIP: ray is not installed")
        return 0
    pt_tok = P.find_pt_tok(a.pt_tok)
    if not pt_tok:
        print("pt-tok not found", file=sys.stderr)
        return 2
    work = a.work or tempfile.mkdtemp(prefix="pt-tok-ray-test-")
    data = os.path.join(work, "data")
    synth.write_corpus(data)
    tok = a.tokenizer or synth.train_small_tokenizer(os.path.join(work, "small-bpe.json"))
    eod = a.eod if a.tokenizer else "<|endoftext|>"
    try:
        ref = os.path.join(work, "single")
        tokenize([data], ref, tok, eod, "rust", "--parquet-chunk-mb", "0.02", pt_tok=pt_tok, procs=a.threads)
        engines = a.engines.split(",") if a.engines else ["rust", "auto"] + (["gigatoken"] if have_gigatoken() else [])
        gt_build = P.pt_tok_has_gigatoken(pt_tok)
        for engine in engines:
            out = os.path.join(work, "ray-" + engine)
            cmd = [sys.executable, os.path.join(ROOT, "python", "pt_tokenize_ray.py"), "--src", data, "--out", out,
                   "--tokenizer", tok, "--eod", eod, "--parquet-chunk-mb", "0.02", "--pt-tok", pt_tok,
                   "--threads-per-node", str(a.threads), "--address", a.address, "--engine", engine]
            env = {k: v for k, v in os.environ.items() if k not in ("RAY_ADDRESS", "PT_TOK_ENGINE")}
            if engine == "rust":
                env["PT_TOK_ENGINE"] = "hf"  # tokenizers in pt-tok whatever the build; the driver passes it as --engine
            r = subprocess.run(cmd, capture_output=True, text=True, env=env)
            if r.returncode:
                raise Fail(f"ray driver ({engine}) exit {r.returncode}\n{r.stdout[-2000:]}\n{r.stderr[-3000:]}")
            if a.expect_nodes and json.loads(r.stdout.strip().splitlines()[-1])["nodes"] != a.expect_nodes:
                raise Fail("unexpected Ray node count")
            if a.expect_nodes:
                reports = [json.loads(line) for line in r.stdout.splitlines() if line.startswith('{"host":')]
                productive = {x["node_id"] for x in reports if x["tasks"] and not x["failed"]}
                if len(productive) != a.expect_nodes:
                    raise Fail(f"expected work on {a.expect_nodes} nodes, saw {reports}")
            for line in r.stdout.strip().splitlines():
                if line.startswith(("gigatoken actors:", "pt-tok actors:")):
                    print(line)
                if line.startswith("pt-tok actors:"):
                    infos = json.loads(line.split(":", 1)[1])
                    if a.expect_nodes and len(infos) != a.expect_nodes:
                        raise Fail(f"expected {a.expect_nodes} actors, got {len(infos)}")
                    want = "pt-tok: engine hf" if engine == "rust" or not gt_build else "pt-tok: engine gigatoken"
                    if not all((x.get("pt_tok") or "").startswith(want) for x in infos):
                        raise Fail(f"ray ({engine}): expected every node's pt-tok to report {want!r}: {infos}")
            print(r.stdout.strip().splitlines()[-1])
            n = same_tree(ref, out, f"ray queue ({engine}) vs single-node rust")
            r = subprocess.run(cmd, capture_output=True, text=True, env=env)
            if r.returncode or "todo 0" not in r.stdout:
                raise Fail(f"ray rerun ({engine}) was not a no-op: {r.stdout[-500:]}")
            print(f"PASS ray queue ({engine}): {n} files identical to the single-node output; rerun is a no-op")
    except Fail as e:
        print(f"FAIL {e}")
        return 1
    if not a.work:
        shutil.rmtree(work, ignore_errors=True)
    return 0


def test_ray_queue():
    assert main([]) == 0


if __name__ == "__main__":
    sys.exit(main())
