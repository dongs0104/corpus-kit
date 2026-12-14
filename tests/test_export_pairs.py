"""Portable, arbitrary-schema paired Parquet export."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
import pyarrow as pa
import pyarrow.parquet as pq

BIN = os.getenv("TIERDATA_RS", "tierdata-rs/target/release/tierdata-rs")


class PairTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pairs = self.root / "pairs.jsonl"
        self.rows = []
        self.out = self.root / "export"

    def add(self, source, data, keep, order=None):
        i = len(self.rows)
        src = self.root / f"original {i}.pq"
        labels = self.root / f"other-{i}.parquet"
        pq.write_table(pa.table(data), src, row_group_size=1)
        pq.write_table(pa.table(dict(row=list(range(len(keep))) if order is None else order,
                                     keep=keep)), labels, row_group_size=2)
        self.rows.append(dict(source=source, input=str(src), decisions=str(labels)))
        self.pairs.write_text("".join(json.dumps(row)+"\n" for row in self.rows))

    def command(self, *extra):
        return [BIN, "export", "--pairs", self.pairs, "--out", self.out, "--threads", "2",
                "--poll-sec", "1", *extra]

    def test_source(self):
        self.add("s01", dict(body=["a", "b", "c"], source=["old"]*3, input_source=[4]*3,
                             info=[{"k": [1, 2]}, None, {"k": []}]), [True, False, True])
        self.add("s02", dict(content=["z"], bucket=["web/a"], domain=["old"]), [True])
        subprocess.run(self.command(), check=True)
        file = self.out/"data/s01/part-00000.parquet"
        self.assertEqual(pq.ParquetFile(file).metadata.row_group(0).column(0).compression, "ZSTD")
        self.assertEqual(pq.read_table(file).to_pydict(), dict(
            body=["a", "c"], input_input_source=["old"]*2, input_source=[4]*2,
            info=[{"k": [1, 2]}, {"k": []}], source=["s01"]*2))
        self.assertEqual(pq.read_table(self.out/"data/s02/part-00001.parquet").to_pydict(),
                         dict(content=["z"], bucket=["web/a"], domain=["web"], input_domain=["old"], source=["s02"]))
        marker = self.out/"_done/00000.json"
        self.assertEqual(json.loads(marker.read_text()),
                         dict(batch=0, source="s01", rows_in=3, rows_kept=2, configs={"s01": 2}))
        t = marker.stat().st_mtime_ns
        subprocess.run(self.command(), check=True)
        self.assertEqual(marker.stat().st_mtime_ns, t)
        self.assertNotEqual(subprocess.run(self.command("--batch", "1")).returncode, 0)

    def test_domain(self):
        self.add("s01", dict(bucket=["web/foo", "code/foo"], x=pa.array([1,2], pa.int32())), [True]*2)
        self.add("s02", dict(bucket=["web/bar"], x=[3], txt=["z"]), [True])
        subprocess.run(self.command("--split-by", "domain"), check=True)
        self.assertEqual(pq.read_table(self.out/"data/web").to_pydict(),
            dict(bucket=["web/foo","web/bar"], x=[1,3], source=["s01","s02"], domain=["web","web"], txt=[None,"z"]))
        self.assertEqual(json.loads((self.out/"_done/00000.json").read_text())["configs"], {"code":1,"web":1})

    def test_refuse(self):
        self.add("s01", dict(body=["a"]), [True])
        for i, (order, flags) in enumerate([([1,0],[True,False]), ([0],[True]), ([0,1],[None,True]),
                                             ([0,1],[1,0]), ([0,1,2],[True]*3)]):
            self.rows = self.rows[:1]
            self.add("s01", dict(body=["b","c"]), flags, order)
            self.out = self.root/f"bad{i}"
            self.assertNotEqual(subprocess.run(self.command()).returncode, 0)
            self.assertFalse(list(self.out.rglob("*.parquet")))
            self.assertFalse(list(self.out.rglob("*.tmp")))
            self.assertFalse(list((self.out/"_done").glob("*.json")))

    def test_workers(self):
        for i in range(12):
            self.add("s01", dict(text=[str(i)]), [i % 2 == 0])
        command = self.command("--batch", "1", "--slots", "1", "--stale-sec", "2", "--heartbeat-sec", "1")
        subprocess.run([*command,"--max-tasks","1"], check=True)
        done, = (self.out/"_done").glob("*.json")
        stamp = done.stat().st_mtime_ns
        claim = self.out/"claims"/("00001.claim" if done.stem=="00000" else "00000.claim")
        claim.write_text("token=dead\n")
        os.utime(claim,(1,1))
        workers = [subprocess.Popen(command) for _ in range(2)]
        self.assertEqual([p.wait(timeout=30) for p in workers],[0,0])
        self.assertEqual(len(list((self.out/"_done").glob("*.json"))),12)
        self.assertEqual(done.stat().st_mtime_ns,stamp)
        self.assertEqual(pq.read_table(self.out/"data/s01").num_rows,6)
        self.assertFalse(list((self.out/"claims").glob("*.claim")))


if __name__ == "__main__":
    unittest.main()
