"""Check that the row-group-split outputs (.rgXXXX, from --rg-per-task) concatenated == the whole-file output, and that the
merge-stats result == the whole-file stats (except seconds)
  python split_vs_full.py <split dataset dir (after merge-stats)> <full dataset dir> <config>"""
import glob, json, os, sys
import pyarrow as pa, pyarrow.parquet as pq
sp, fu, cfg = sys.argv[1:4]
bad = 0
for f in sorted(glob.glob(f"{fu}/data/{cfg}/train-*.parquet")):
    base = os.path.basename(f)[:-len(".parquet")]
    parts = sorted(glob.glob(f"{sp}/data/{cfg}/{base}.rg*.parquet"))
    a = pq.read_table(f); b = pa.concat_tables([pq.read_table(p) for p in parts])
    ok = a.equals(b)
    i = base.split("-")[1]
    ja = json.load(open(f"{fu}/provenance/.tierdata/{cfg}/{i}.json")); jb = json.load(open(f"{sp}/provenance/.tierdata/{cfg}/{i}.json"))
    ja.pop("seconds"); jb.pop("seconds")
    sok = ja == jb and list(ja) == list(jb) and list(ja["fw_quality_reasons"]) == list(jb["fw_quality_reasons"])
    print(base, "parts", len(parts), "rows", a.num_rows, b.num_rows, "values", ok, "stats", sok)
    bad += (not ok) + (not sok)
print("mismatches", bad)
