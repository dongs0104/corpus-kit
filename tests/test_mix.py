"""Offline CLI integration tests with a real fastText model and MMIDIDX data."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from synth import train_small_tokenizer

ROOT = Path(__file__).resolve().parents[1]
CLI = os.getenv("CORPUS_KIT", str(ROOT / "scripts/corpus-kit"))


class MixTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="kit test ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def mix(self, *args, fails=False):
        p = subprocess.run([CLI, "mix", *args], cwd=self.root, text=True,
                           env=dict(os.environ, PYTHON=sys.executable), capture_output=True)
        self.assertEqual(p.returncode != 0, fails, p.stdout + p.stderr)
        return p.stderr if fails else p.stdout

    def test_attributes(self):
        root = self.root
        (root / "raw").mkdir()
        para = "A repeated paragraph on both pages."
        text = [para + "\nfirst red green blue end", para + "\n두번째 red green blue 끝", "spam " * 8]
        data = pa.table(dict(id=["a", "b", "c"], text=text, chars=list(map(len, text)), est_tokens=[8]*3))
        pq.write_table(data.slice(0, 1), root/"raw/a.parquet")
        pq.write_table(data.slice(1), root/"raw/b.parquet")
        (root / "labels.txt").write_text(("__label__good A repeated paragraph on both pages. red green blue\n"
                                          "__label__bad spam spam spam spam spam\n") * 80)
        self.mix("train", "--input", "labels.txt", "--epochs", "20", "--out", "ft")
        self.mix("route", "--input", "raw", "--model", "ft/model.bin", "--out", "routed")
        counts = json.loads((root/"routed/routing.json").read_text())["counts"]
        self.assertEqual(counts, {"topic_good": 2, "topic_bad": 1})
        self.mix("annotate", "--input", "raw", "--model", "ft/model.bin", "--min-chars", "24",
                 "--span-words", "3", "--out", "attrs")
        attr = pq.read_table(root/"attrs/parts/b.parquet").to_pylist()
        self.assertGreater(attr[0]["quality"], attr[1]["quality"])
        self.assertEqual(attr[0]["regions"][0]["frequency"], 2)
        common = ["build", "--input", "raw", "--attributes", "attrs"]
        self.mix(*common, "--out", "tags")
        self.assertEqual(pq.read_table(root/"tags/data")["text"].to_pylist(), text)
        self.mix(*common, "--paragraph", "remove", "--span", "remove",
                 "--min-quality", "0.5", "--out", "clean")
        output = pq.read_table(root/"clean/data").to_pylist()
        self.assertEqual([r["text"] for r in output], [text[0], "두번째  끝"])
        self.assertEqual(output[1]["chars"], len(output[1]["text"]))
        self.assertIsNone(output[1]["est_tokens"])
        self.mix(*common, "--out", "drop", "--paragraph", "drop")
        self.assertEqual(pq.read_table(root/"drop/data")["id"].to_pylist(), ["a", "c"])
        self.mix(*common, "--out", "drop", fails=True)
        pq.write_table(data.slice(0, 2), root/"raw/b.parquet")
        self.mix(*common, "--out", "changed", fails=True)
        self.assertFalse((root/"changed").exists())

    def test_tokenizer_bridge(self):
        root = self.root
        train_small_tokenizer(str(root/"tokenizer.json"))
        (root/"tokenizer_config.json").write_text('{"eos_token":{"content":"<|endoftext|>"}}')
        (root/"input").mkdir()
        (root/"input/meta.json").write_text("{}")
        pq.write_table(pa.table({"text": ["example text for the mixer"]*32}), root/"input/docs.parquet")
        cmd = [CLI, "tokenizer", "--input", "input", "--tokenizer", ".", "--out", "tok", "--threads", "2"]
        env = dict(os.environ, PYTHON=sys.executable)
        subprocess.run(cmd, cwd=root, env=env, capture_output=True, check=True)
        cfg = dict(target_tokens=32, seq_length=16, global_batch_size=2,
                   tokenizer=dict(path=".", threads=2), sources={"a":dict(input="input",tokens="tok")})
        (root/"cfg.yaml").write_text(yaml.safe_dump(cfg))
        manifest = next((root/"tok").glob("*.manifest.json"))
        before = manifest.stat().st_mtime_ns
        self.mix("plan", "--config", "cfg.yaml", "--tokenize", "--out", "one")
        self.assertEqual(before, manifest.stat().st_mtime_ns)
        subprocess.run(cmd+["--eod", "<|pad|>"], cwd=root, env=env, capture_output=True, check=True)
        self.assertEqual(json.loads(manifest.read_text())["eod"], "<|pad|>")
        self.mix("plan", "--config", "cfg.yaml", "--out", "wrong", fails=True)
        self.mix("plan", "--config", "cfg.yaml", "--tokenize", "--out", "two")
        self.assertEqual(json.loads(manifest.read_text())["eod"], "<|endoftext|>")
        (root/"input/docs.parquet").rename(root/"input/new.parquet")
        self.mix("plan", "--config", "cfg.yaml", "--tokenize", "--out", "stale", fails=True)

    def test_plan(self):
        root = self.root
        tokenizer = train_small_tokenizer(str(root/"toy.json"))
        for name, n in [("web", 24), ("math", 8)]:
            source = root/(name+".parquet")
            pq.write_table(pa.table(dict(text=["example of a tokenized document"]*n)), source)
            subprocess.run([sys.executable, ROOT/"python/pt_tokenize.py", "--src", source,
                            "--out", root/name, "--tokenizer", tokenizer, "--eod", "<|endoftext|>",
                            "--procs", "2", "--engine", "rust"], check=True, capture_output=True)
        cfg = dict(target_tokens=128, seq_length=16, global_batch_size=2, seed=9,
                   sources=dict(web=dict(tokens="web", max_epochs=2),
                                math=dict(tokens="math", max_epochs=1, multiplier=1000)))
        path = root/"config.yaml"
        path.write_text(yaml.safe_dump(cfg))
        plan = "result/training-plan.json"
        self.mix("plan", "--config", path, "--out", "result")
        self.mix("validate", "--config", path, "--plan", plan)
        result = json.loads((root/plan).read_text())
        self.assertEqual(result["train_iters"], 4)
        self.assertEqual(sum(s["planned_tokens"] for s in result["sources"].values()), 128)
        self.assertEqual(result["sources"]["math"]["planned_tokens"],
                         min(128, result["sources"]["math"]["capacity"]))
        self.mix("render", "--plan", plan, "--out", "job", "--nodes", "2", "--gpus", "4",
                 "--", sys.executable, "-c", "import sys,json; print(json.dumps(sys.argv[1:]))")
        subprocess.run(["bash", "-n", root/"job/job.sbatch"], check=True)
        self.assertIn("--nodes=2", (root/"job/job.sbatch").read_text())
        call = subprocess.check_output([root/"job/launch.sh"], text=True)
        self.assertEqual(json.loads(call), result["megatron_args"])
        # Exercise the actual Slurm translation with a two-host stub and an argv probe.
        (root/"scontrol").write_text("#!/bin/bash\necho node-a\necho node-b\n")
        (root/"srun").write_text('#!/bin/bash\nshift\nexport SLURM_NODEID=1\nexec "$@"\n')
        for tool in ("srun", "scontrol"):
            (root/tool).chmod(0o755)
        self.mix("render", "--plan", plan, "--out", "cluster", "--nodes", "2", "--gpus", "4",
                 "--", sys.executable, "-c",
                 "import os;print(*[os.environ[k] for k in 'MASTER_ADDR NODE_RANK NNODES GPUS_PER_NODE'.split()])")
        env = dict(os.environ, PATH=str(root)+":"+os.environ["PATH"], SLURM_JOB_ID="101",
                   SLURM_JOB_NODELIST="node-[a,b]", SLURM_JOB_NUM_NODES="2")
        output = subprocess.check_output(["bash", root/"cluster/job.sbatch"], text=True, env=env)
        self.assertEqual(output.strip(), "node-a 1 2 4")
        (root/"steps").write_text('{"step":1,"tokens":{"web":30,"math":2}}\n')
        stats = json.loads(self.mix("track", "--plan", plan, "--log", "steps"))
        self.assertEqual(stats["sources"]["web"]["consumed"], 30)
        (root/"steps").write_text('{"step":2,"tokens":{"web":30,"math":2}}\n')
        self.mix("track", "--plan", plan, "--log", "steps", fails=True)
        cfg["target_tokens"] = 10**8
        path.write_text(yaml.safe_dump(cfg))
        self.mix("plan", "--config", path, "--out", "impossible", fails=True)
        cfg.update(mode="manual", target_tokens=128, sources={
            "web": dict(tokens="web", weight=3), "math": dict(tokens="math", weight=1)})
        path.write_text(yaml.safe_dump(cfg))
        self.mix("plan", "--config", path, "--out", "manual")
        manual = json.loads((root/"manual/training-plan.json").read_text())
        self.assertEqual(manual["sources"]["web"]["planned_tokens"], 96)
        self.mix("validate", "--plan", plan, "--config", path, fails=True)
        cfg["weights_file"] = "weights.json"
        for spec in cfg["sources"].values():
            del spec["weight"]
        weights = root/"weights.json"
        weights.write_text(json.dumps(dict(mode="manual", sources=dict(web=dict(weight=3),math=dict(weight=1)))))
        path.write_text(yaml.safe_dump(cfg))
        self.mix("plan", "--config", path, "--out", "external")
        report = json.loads((root/"external/training-plan.json").read_text())
        self.assertEqual(report["sources"], manual["sources"])
        weights.write_text(json.dumps(dict(mode="manual", sources=dict(other=dict(weight=1)))))
        self.mix("validate", "--config", path, "--plan", "external/training-plan.json", fails=True)
        del cfg["weights_file"]
        cfg["sources"]["web"]["weight"] = 3
        cfg["sources"]["math"]["weight"] = 1
        path.write_text(yaml.safe_dump(cfg))
        next((root/"web").glob("*.bin")).write_bytes(b"")
        self.mix("plan", "--config", path, "--out", "bad", fails=True)


if __name__ == "__main__":
    unittest.main()
