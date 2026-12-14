"""Integration tests for the shared export queue and filter order."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

BIN = os.environ.get("TIERDATA_RS", "tierdata-rs/target/release/tierdata-rs")


class ExportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "pool/w00"
        self.data.mkdir(parents=True)
        self.dec = self.root / "dec/w00"
        self.dec.mkdir(parents=True)
        self.out = self.root / "out"
        self.seq = "ACGT" * 100
        self.q = " ".join(f"question{i}" for i in range(19))
        self.docs = [self.q, self.seq, "keep me", "to remove", "one too", self.seq]
        self.path = self.data/"part-0.parquet"
        self.write(self.path, self.docs)
        (self.data / ".part-8.parquet.tmp").write_bytes(b"unfinished")
        (self.data / ".part-9.parquet").write_bytes(b"hidden")
        self.input = ["--input", str(self.data/"part-*.parquet")]
        self.pool = ["--pool", self.data.parent, "--decisions", self.dec.parent]

    def write(self, path, docs):
        n = len(docs)
        pq.write_table(pa.table(dict(bucket=["science/sets/en" if i % 2 else "web/foo/en" for i in range(n)],
                                     id=list(map(str, range(n))), text=docs, lang=["en"]*n,
                                     source_id=["a"]*n, split=["train"]*n,
                                     chars=list(map(len, docs)), est_tokens=[3]*n)),
                       path, row_group_size=3)

    def export(self, *args, ok=True):
        result = subprocess.run([BIN, "export", "--threads", "3", "--out", self.out, *args],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode == 0, ok, result.stderr+result.stdout)

    def index(self):
        ev = self.root/"eval.jsonl"
        ev.write_text(json.dumps({"text": self.q}))
        idx = self.root/"idx"
        subprocess.run([BIN, "decontam", "build", "--input", self.data.parent, "--index", idx,
                        "--eval", ev, "--threads", "3", "--capacity", "1000"], check=True)
        return idx

    def test_order(self):
        idx = self.index()
        a = self.root/"drop.txt"
        a.write_text("0\n1\n3\n")
        b = self.root/"drop.parquet"
        pq.write_table(pa.table({"id": ["4"]}), b)
        self.export(*self.input, "--drop-ids", a, b, "--decontam-index", idx,
                    "--df-artifact", idx/"df.json", "--seq-guard", "drop")
        drops = pq.read_table(self.out/"drops/part-00000.parquet").to_pydict()
        self.assertEqual(drops["id"], ["0", "1", "3", "4", "5"])
        self.assertEqual(drops["filter"], ["decontam", "seq_guard", "drop_ids", "drop_ids", "seq_guard"])
        self.assertEqual(drops["source"][0], "web/foo")
        self.assertEqual(drops["score"][0], 1.)
        meta = json.loads((self.out/"_done/00000.json").read_text())
        self.assertEqual(meta["sources"]["science/sets"]["dropped"]["seq_guard"], 2)
        self.assertEqual(meta["domains"]["web"]["chars"], len("keep me"))
        self.assertEqual(meta["by_domain"]["science"]["rows_kept"], 0)
        self.assertFalse((self.out/"data/science").exists())

    def test_decisions(self):
        def decision(rows):
            pq.write_table(pa.table(dict(row=rows, keep=[i != 1 for i in range(len(rows))])),
                           self.dec/self.path.name, row_group_size=2)
        for i, rows in enumerate(([0, 2, 1, 3, 4, 5], list(range(5)), list(range(7)))):
            self.out = self.root/f"bad{i}"
            decision(rows)
            self.export(*self.pool, ok=False)
            self.assertFalse(list((self.out/"_done").glob("*.json")))
        decision(list(range(6)))
        self.out = self.root/"valid"
        self.export(*self.pool)
        kept = pq.read_table(self.out/"data/science/part-00000.parquet")
        self.assertEqual(kept.column_names, ["id", "text", "lang", "source_id", "bucket", "split",
                                           "chars", "est_tokens", "seq_like"])
        self.assertEqual(kept["seq_like"].to_pylist(), [False, True])
        self.assertEqual(pq.read_table(self.out/"drops/part-00000.parquet")["filter"].to_pylist(), ["dedup"])

    def test_resume(self):
        for i in range(1, 6):
            self.write(self.data/f"part-{i}.parquet", self.docs)
        opts = [*self.input, "--batch", "2", "--seq-guard", "off", "--zstd", "1"]
        self.export(*opts, "--max-tasks", "1")
        done, = (self.out/"_done").glob("*.json")
        stamp = done.stat().st_mtime_ns
        missing = next(i for i in range(3) if i != int(done.stem))
        claim = self.out/f"claims/{missing:05d}.claim"
        claim.write_text('{"token":"stale"}')
        os.utime(claim, (1, 1))
        self.export(*opts, "--stale-sec", "2", "--heartbeat-sec", "1")
        self.assertEqual(len(list((self.out/"_done").glob("*.json"))), 3)
        self.assertEqual(stamp, done.stat().st_mtime_ns)
        self.assertFalse(claim.exists())
        self.assertEqual(pq.read_table(self.out/"drops/part-00001.parquet").num_rows, 0)
        self.export(*self.input, ok=False)

    def test_shared_queue(self):
        for i in range(1, 12):
            self.write(self.data/f"part-{i}.parquet", self.docs)
        cmd = [BIN, "export", *self.input, "--out", self.out, "--batch", "1",
               "--threads", "2", "--slots", "1", "--poll-sec", "1"]
        workers = [subprocess.Popen(cmd + extra, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                   for extra in ([], ["--background", "--cpu-psi-hi", "0", "--mem-psi-hi", "0"])]
        for w in workers:
            log = w.communicate(timeout=60)[0]
            self.assertEqual(w.returncode, 0, log)
        self.assertEqual(len(list((self.out/"_done").glob("*.json"))), 12)
        self.assertEqual(len(list((self.out/"drops").glob("*.parquet"))), 12)
        self.assertFalse(list(self.out.rglob("*.tmp")))
        self.assertFalse(list((self.out/"claims").glob("*.claim")))

    def test_index_binding(self):
        idx = self.index()
        self.export(*self.input, "--decontam-index", idx)
        meta = json.loads((self.out/"_done/00000.json").read_text())
        self.assertEqual(meta["dropped"], {"decontam": 1})
        (idx/"df.json").write_bytes(b"{}")
        self.out = self.root/"tampered"
        self.export(*self.input, "--decontam-index", idx, ok=False)

    def test_df_exclusions(self):
        self.write(self.path, [self.q]*12)
        idx = self.index()
        self.export(*self.input, "--df-artifact", idx/"df.json")
        meta = json.loads((self.out/"_done/00000.json").read_text())
        self.assertEqual(meta["df_local"], 12)
        self.assertEqual(meta["rows_kept"], 12)


if __name__ == "__main__":
    unittest.main()
