"""End-to-end checks. Optionally set BASELINE_TIERDATA_RS to the pre-change binary."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "scripts/corpus-kit"
BIN = os.environ.get("TIERDATA_RS", ROOT / "tierdata-rs/target/release/tierdata-rs")


class Pipeline(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.cfg = yaml.safe_load((ROOT / "examples/pipeline.yaml").read_text())
        self.cfg["input"]["path"] = str(ROOT / "examples/data/sample.parquet")
        self.cfg["stages"]["decontam"]["eval"] = str(ROOT / "examples/pipeline-eval.jsonl")

    def cli(self, *args, ok=True):
        path = self.work / "pipeline.yaml"
        path.write_text(yaml.safe_dump(self.cfg))
        proc = subprocess.run([KIT, "pipeline", *args, "--config", path],
                              capture_output=True, text=True, timeout=90)
        self.assertEqual(proc.returncode == 0, ok, proc.stdout + proc.stderr)
        return proc.stdout + proc.stderr

    def test_reference_list_counts(self):
        import sys
        sys.path.insert(0, str(ROOT / "python"))
        from corpus_mix.pipeline_record import reference
        counts = [43, 1, 0, 2, 0, 0, 1, 1]
        path = self.work / "COMPLETE.json"
        expect = dict(input_rows=48, surviving_rows=43, excluded=5, exact_any=2, fuzzy_any=4, decon_any=4)
        for value in (counts, {str(i): n for i, n in enumerate(counts) if n}):
            path.write_text(json.dumps(dict(input_rows=48, surviving_rows=43, reason_counts=value)))
            self.assertEqual(reference(path), expect)

    def test_hosts_reference_resume(self):
        (self.work / "hosts").write_text("localhost slots=2\nmissing.invalid slots=2\nlocalhost\nlocalhost\n")
        (self.work / "COMPLETE.json").write_text(json.dumps(dict(
            input_rows=48, surviving_rows=43, reason_counts={"0": 43, "1": 1, "3": 2, "6": 1, "7": 1})))
        with gzip.open(self.work / "ref.tsv.gz", "wt") as f:
            f.write("0\tfirst\n0\tsecond\n99\tmissing\n")
        self.cfg["reference"] = dict(name="marin", complete_json="COMPLETE.json",
                                     ids=dict(decontam="ref.tsv.gz"))
        results = []
        for count in [1, 3]:
            folder = f"run {count}"
            root = self.work / folder
            self.cfg["run_dir"] = folder
            self.cfg["stages"]["export"]["out"] = folder + "/final"
            if count == 3:
                self.cfg["hosts"] = dict(hostfile="hosts")
            plan = self.cli("plan")
            self.assertFalse(root.exists())
            self.assertEqual(plan.count("--skip-single"), 0)
            self.assertEqual(plan.count("--then"), count)
            message = self.cli("run")
            if count == 3:
                self.assertIn("skipping unresolved host missing.invalid", message)
            self.assertIn("export batches 1", self.cli("status"))
            path = root / "record.yaml"
            before = path.read_bytes()
            self.cli("run")
            path.unlink()
            self.cli("record")
            self.assertEqual(before, path.read_bytes())
            report = yaml.safe_load(before)
            for stage in report["stages"].values():
                self.assertEqual(stage["hosts_used"], count)
                self.assertGreater(stage["cpu_seconds"], 0)
                self.assertGreater(stage["wall_seconds"], 0)
            totals = report["totals"]
            self.assertEqual(totals["removed"], dict(exact=0, fuzzy=1, decontam=1, other=2))
            self.assertEqual(report["stages"]["decontam"]["distinct_ids"], 1)
            self.assertEqual(report["compare"], dict(
                reference=dict(input_rows=48, surviving_rows=43, excluded=5, exact_any=2, fuzzy_any=4, decon_any=4),
                ours=dict(input_rows=48, surviving_rows=44, excluded=4, exact_any=0, fuzzy_any=1, decon_any=1),
                difference=dict(input_rows=0, surviving_rows=1, excluded=-1, exact_any=-2, fuzzy_any=-3, decon_any=-3),
                ids=dict(decontam=dict(both=1, ours_only=0, reference_only=1))))
            ids = pq.read_table(root / "final/data")["id"].to_pylist()
            results.append((sorted(ids), totals["input_rows"], totals["surviving_rows"], totals["removed"]))
        self.assertEqual(results[0], results[1])
        self.cfg["threads"] = 1
        self.assertIn("changed config", self.cli("run", ok=False))
        self.cfg["hosts"] = ["localhost"]
        self.cli("run", "--force-new")
        self.assertTrue(list(self.work.glob("run 3.previous-*")))
        self.cfg["stages"]["export"]["typo"] = 1
        self.assertIn("unknown key export.typo", self.cli("plan", ok=False))

    def test_interruption_and_worker_failure(self):
        # Exercise SSH quoting, failure propagation and cancellation entirely locally.
        for name, body in {
            "getent": 'if [ "$2" = localhost ]; then echo "127.0.0.1 localhost"; else echo "192.0.2.1 peer"; fi',
            "ssh": 'test "$2" = BatchMode=yes || exit 3\nPEER=1 exec sh -c "$6"',
            "binary": '''
if [ "$2" = all ]; then
    if [ -n "$PEER" ]; then touch "$TEST_DIR/started"; sleep 60
    elif [ -f "$TEST_DIR/fail" ]; then exit 17
    else sleep 60
    fi
else
    exec "$REAL_BIN" "$@"
fi''',
        }.items():
            path = self.work / name
            path.write_text("#!/bin/sh\n" + body + "\n")
            path.chmod(0o755)
        self.cfg["hosts"] = ["localhost", "peer"]
        path = self.work / "pipeline.yaml"
        path.write_text(yaml.safe_dump(self.cfg))
        env = dict(os.environ, PATH=f'{self.work}:{os.environ["PATH"]}', TEST_DIR=str(self.work),
                   REAL_BIN=str(Path(BIN).resolve()), TIERDATA_RS=str(self.work / "binary"))
        root = self.work / self.cfg["run_dir"]
        for fail in (False, True):
            if fail:
                (self.work / "fail").touch()
            with subprocess.Popen([KIT, "pipeline", "run", "--config", path], env=env,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.PIPE) as p:
                if not fail:
                    for _ in range(200):
                        if (self.work / "started").exists() or p.poll() is not None:
                            break
                        time.sleep(.05)
                    p.terminate()
                message = p.communicate(timeout=10)[1]
                self.assertNotEqual(p.returncode, 0)
                self.assertIn(b"worker failed" if fail else b"interrupted", message)
            group = max((root / "attempts/dedup").glob("*-all"))
            self.assertTrue((group / "stop").exists())
            self.assertEqual(json.loads((root / "state.json").read_text())["completed"], [])
        self.assertTrue((self.work / "started").exists())
        self.assertIn("code", json.loads((min((root / "attempts/dedup").glob("*-all")) / "1.json").read_text()))
        env["TIERDATA_RS"] = env["REAL_BIN"]
        subprocess.run([KIT, "pipeline", "run", "--config", path], env=env, check=True, timeout=60)
        self.assertEqual(yaml.safe_load((root / "record.yaml").read_text())["totals"]["surviving_rows"], 44)

    def test_single_stage_election(self):
        # cluster and simmerge wait while a fresher worker offers more memory, and run here once it is gone.
        run = self.work / "dedup"
        subprocess.run([BIN, "dedup", "plan", "--run", run, "--sources", f"pool={self.cfg['input']['path']}",
                        "--id-col", "id", "--threads", "2"], check=True, capture_output=True)
        (run / "workers").mkdir()
        bigger = run / "workers" / "bigger-1"
        bigger.write_text("mem=999999999999999\nskip=0\n")
        env = dict(os.environ, TIERDATA_MEM_LIMIT="1000")
        with subprocess.Popen([BIN, "dedup", "all", "--run", run, "--threads", "2", "--poll-sec", "1",
                               "--stale-sec", "30"], env=env, stdout=subprocess.DEVNULL,
                              stderr=subprocess.PIPE, text=True) as p:
            log = ""
            for _ in range(600):
                log = "".join(f.read_text() for f in (run / "logs").glob("*.log")) if (run / "logs").exists() else ""
                if "offers the most memory" in log or p.poll() is not None:
                    break
                time.sleep(.05)
            self.assertIn("cluster: bigger-1 offers the most memory, waiting for it", log)
            self.assertFalse((run / "cluster/stats.json").exists())
            bigger.unlink()
            self.assertEqual(p.wait(timeout=60), 0, p.stderr.read())
        stages = [json.loads(line) for line in (run / "stages.jsonl").read_text().splitlines()]
        self.assertEqual({r["pid"] for r in stages if r["stage"] in ("cluster", "simmerge")}, {p.pid})
        self.assertEqual(list((run / "workers").iterdir()), [])

    def test_overlapping_flags(self):
        pool = self.work / "docs.parquet"
        question = " ".join(f"question{i}" for i in range(19))
        pq.write_table(pa.table({"id": ["a", "a", "b"], "text": [question, question, "Retained text."]}), pool)
        self.cfg["input"]["path"] = pool.name
        (self.work / "eval.jsonl").write_text(json.dumps({"text": question}) + "\n")
        self.cfg["stages"]["decontam"]["eval"] = "eval.jsonl"
        self.cli("run")
        result = yaml.safe_load((self.work / self.cfg["run_dir"] / "record.yaml").read_text())
        stage = result["stages"]["decontam"]
        self.assertEqual((stage["flagged_rows"], stage["distinct_ids"], stage["rows_out"]), (2, 1, 1))
        self.assertEqual(result["totals"]["removed"], dict(exact=1, fuzzy=0, decontam=1, other=0))

    def test_mix(self):
        # One MMIDIDX document with four tokens.
        import struct
        prefix = self.work / "tokens"
        prefix.mkdir()
        (prefix / "part.idx").write_bytes(struct.pack("<9sQBQQiqqq", b"MMIDIDX\0\0", 1, 8, 1, 2, 4, 0, 0, 1))
        (prefix / "part.bin").write_bytes(struct.pack("<4H", 1, 2, 3, 4))
        manifest = dict(docs=1, tokens=4, src="sample", src_size=1, tokenizer_sha="sample", eod=4)
        (prefix / "part.manifest.json").write_text(json.dumps(manifest))
        blend = dict(target_tokens=4, seq_length=4, global_batch_size=1,
                     sources={"demo": dict(tokens="tokens")})
        (self.work / "blend.yaml").write_text(yaml.safe_dump(blend))
        self.cfg["stages"]["mix"] = dict(config="blend.yaml")
        self.cli("run")
        root = self.work / self.cfg["run_dir"]
        self.assertEqual(json.loads((root / "mix/training-plan.json").read_text())["target_tokens"], 4)
        self.assertEqual(yaml.safe_load((root / "record.yaml").read_text())["stages"]["mix"]["rows_out"], 44)

    def test_source_map(self):
        text = " ".join(f"question{i}" for i in range(19))
        pool = self.work / "part-0.parquet"
        pq.write_table(pa.table(dict(id=list("abcdef"), text=[text]*6,
                                     bucket=["a/b/c"]*3 + ["d/e/f"]*2 + ["g/h/i"])), pool)
        evaluation = self.work / "eval.jsonl"
        evaluation.write_text(json.dumps({"text": text}) + "\n")
        mapping = self.work / "map.tsv"
        mapping.write_text("a/b/c\tcombined\nd/e/f\tcombined\n")

        def build(binary, name, *args):
            index, out = self.work / name, self.work / (name + "-flags")
            for command in (["build", "--input", pool, "--eval", evaluation, "--capacity", "1000", *args],
                            ["scan", "--out", out]):
                subprocess.run([binary, "decontam", *command, "--threads", "2", "--index", index], check=True)
            return {p.name: p.read_bytes() for directory in (index, out)
                    for p in directory.iterdir() if p.is_file()}

        default = build(BIN, "default")
        if "BASELINE_TIERDATA_RS" in os.environ:
            self.assertEqual(default, build(os.environ["BASELINE_TIERDATA_RS"], "original"))
        # Golden bytes from the original worker, independent of path and mtime.
        for file, digest in {
            "bloom": "a35a572418bac5be66003ef079181287dd78fbc92726a96163173bf2621fb220",
            "df.json": "0abfaf5066a3a36cf333fbacaed9a82a9164d559dfb4887415a74f077910f0d0",
            "part-00000000.parquet": "35e0343a3889bffda873d4e361c586fb19ad519b2d89274dada8aa64df030efe",
        }.items():
            self.assertEqual(hashlib.sha256(default[file]).hexdigest(), digest)
        def digest(name):
            return int.from_bytes(hashlib.blake2b(default[name], digest_size=8).digest(), "little")

        spec = dict(version=1, source_col="bucket", text_col="text", capacity=1000,
                    bloom=digest("bloom"), df=digest("df.json"), files=digest("files.json"))
        self.assertEqual(default["index.json"], json.dumps(spec, separators=(",", ":")).encode())
        self.assertEqual(default["scan.json"], b"[" + default["index.json"] + b',"id"]')
        self.assertEqual(json.loads(default["df.json"])["local"], {"a/b": [], "d/e": [], "g/h": []})
        mapped = build(BIN, "mapped", "--source-map", mapping)
        self.assertEqual(json.loads(mapped["index.json"])["unmapped_rows"], 1)
        self.assertTrue(json.loads(mapped["df.json"])["local"]["combined"])
        flags = pq.read_table(self.work / "mapped-flags/part-00000000.parquet")
        self.assertEqual(flags["id"].to_pylist(), ["f"])
        self.cfg["input"]["path"] = pool.name
        self.cfg["stages"]["decontam"].update(eval=evaluation.name, source_map=mapping.name)
        self.cli("run")
        root = self.work / self.cfg["run_dir"]
        self.assertEqual(yaml.safe_load((root / "record.yaml").read_text())["stages"]["decontam"]["flagged_rows"], 1)
        self.assertEqual(pq.read_table(root / "final/data")["id"].to_pylist(), ["a"])


if __name__ == "__main__":
    unittest.main()
