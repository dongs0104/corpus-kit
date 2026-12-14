"""Exercise two independent ranks, exact Bloom confirmation and spill merging."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
CLI = os.environ.get("CORPUS_KIT", ROOT / "scripts/corpus-kit")


class RegionTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root/"raw").mkdir()
        for k, lines in enumerate([["ß cat Dog\nred fox", "a a a a a", "단락 한글 문서"],
                                   ["SS CAT Dog\r\nnew line", "단락 한글 문서", "red fox test"]]):
            pq.write_table(pa.table(dict(id=list(range(3*k,3*k+3)), text=lines)),
                           self.root/f"raw/{k}.parquet")

    def mix(self, *args, bad=False):
        result = subprocess.run([CLI,"mix",*args],cwd=self.root,env=dict(os.environ,PYTHON=sys.executable),
                                capture_output=True,text=True)
        self.assertEqual(bool(result.returncode),bad,result.stderr)

    def test_ranks(self):
        args = ["index","--input","raw","--out","idx","--workers","2","--partitions","3",
                "--span-words","2","--min-chars","3","--memory-mib","1"]
        with ThreadPoolExecutor(2) as ex:
            for stage in ["map","reduce"]:
                jobs = [ex.submit(self.mix,*args,"--stage",stage,"--rank",str(i)) for i in range(2)]
                for job in jobs:
                    job.result()
        key = self.root/"idx/reduce/0/keys"
        stamp = key.stat().st_mtime_ns
        self.mix(*args,"--stage","reduce","--rank","0")
        self.assertEqual(stamp,key.stat().st_mtime_ns)
        self.mix(*args,"--stage","map","--span-words","1",bad=True)
        for name, flags in [("old",["--min-chars","3","--span-words","2"]),("new",["--index","idx"])]:
            self.mix("annotate","--input","raw","--out",name,*flags)
            self.mix("build","--attributes",name,"--input","raw","--out",name+"-out",
                     "--paragraph","remove","--span","remove")
        def counts(name):
            return json.loads((self.root/name/"attributes.json").read_text())["counts"]
        self.assertEqual(counts("old"),counts("new"))
        self.assertEqual(pq.read_table(self.root/"old-out/data").to_pylist(),
                         pq.read_table(self.root/"new-out/data").to_pylist())
        self.assertFalse(list((self.root/"new").rglob("*.sqlite")))
        key.write_bytes(b"wrong")
        self.mix("annotate","--input","raw","--out","wrong","--index","idx",bad=True)
        self.assertFalse((self.root/"wrong").exists())

    def test_spill(self):
        binary = os.environ.get("TIERDATA_RS",ROOT/"tierdata-rs/target/release/tierdata-rs")
        data = (bytes(33)+bytes([1])*33)*40000
        run = subprocess.run([binary,"region-reduce",self.root,"1"],input=data,capture_output=True,check=True)
        self.assertEqual(json.loads(run.stdout), [[1,40000,1]]*2)
        self.assertEqual((self.root/"keys").stat().st_size,82)

    def test_route(self):
        pairs = []
        for k in range(2):
            labels = []
            for i, ids in enumerate([[0],[1,2]]):
                p = self.root/f"labels{k}-{i}.parquet"
                pq.write_table(pa.table(dict(row=ids, cluster=[j%2 for j in ids])),p)
                labels.append(str(p))
            pairs.append(dict(input=str(self.root/f"raw/{k}.parquet"), labels=labels))
        (self.root/"pairs").write_text("".join(json.dumps(p)+"\n" for p in pairs))
        flags = ["route","--input","raw","--column","cluster","--pairs","pairs"]
        self.mix(*flags,"--out","topics")
        self.assertEqual(pq.read_table(self.root/"topics/data/topic_1").column("id").to_pylist(),[1,4])
        pq.write_table(pa.table(dict(row=[2,1],cluster=[0,1])),self.root/"labels1-1.parquet")
        self.mix(*flags,"--out","wrong",bad=True)
        self.assertFalse((self.root/"wrong").exists())


if __name__ == "__main__":
    unittest.main()
