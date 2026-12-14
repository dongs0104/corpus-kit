"""Single-process speed of the Python reference (datasketch) on the inputs of a plan (e.g. 20k rows per source): per document
exact hash + words + 5-gram shingle blake2b-32 + MinHash(112), the same work as the tierdata-rs dedup map stage.
  <python with datasketch> dedup_bench_py.py <run>   (keep it in the same directory as dedup_ref.py)
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dedup_ref import doc_one, read_rows

run = sys.argv[1]
plan = json.load(open(f"{run}/plan.json"))
t0 = time.time()
texts = []
for f in plan["files"]:
    if f["rows"] > 0:
        texts += read_rows(f)
t1 = time.time()
by = {}
for f in plan["files"]:
    if f["rows"] > 0:
        by.setdefault(plan["sources"][f["src"]]["name"], 0)
        by[plan["sources"][f["src"]]["name"]] += f["rows"]
for t in texts:
    doc_one(t)
t2 = time.time()
out = {"docs": len(texts), "read_s": t1 - t0, "hash_minhash_s": t2 - t1,
       "docs_per_s_compute": len(texts) / (t2 - t1), "docs_per_s_total": len(texts) / (t2 - t0), "procs": 1, "rows_by_source": by}
print(json.dumps(out, indent=1))
json.dump(out, open(f"{run}/bench_py_1proc.json", "w"), indent=1)
