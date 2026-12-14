"""Compare two L1 output dataset directories, e.g. the Python tierdata output ("py") and the tierdata-rs output ("rs"),
or two tierdata-rs builds: row counts, all column values, schema (+metadata), row group sizes, stats JSON (except seconds).
  python compare.py <py dataset dir> <rs dataset dir> <config>
"""
import glob, json, os, sys
import pyarrow as pa
import pyarrow.parquet as pq

py, rs, config = sys.argv[1:4]
bad = 0
pf = sorted(glob.glob(f"{py}/data/{config}/train-*.parquet"))
rf = sorted(glob.glob(f"{rs}/data/{config}/train-*.parquet"))
if [os.path.basename(x) for x in pf] != [os.path.basename(x) for x in rf]:
    print("shard names differ", pf, rf); bad += 1
for a, b in zip(pf, rf):
    ta, tb = pq.read_table(a), pq.read_table(b)
    ma, mb = pq.ParquetFile(a).metadata, pq.ParquetFile(b).metadata
    rga = [ma.row_group(i).num_rows for i in range(ma.num_row_groups)]
    rgb = [mb.row_group(i).num_rows for i in range(mb.num_row_groups)]
    line = f"{os.path.basename(a)}: rows py={ta.num_rows} rs={tb.num_rows} rg py={len(rga)} rs={len(rgb)}"
    if not ta.schema.equals(tb.schema, check_metadata=True):
        print(line, "SCHEMA differs\n", ta.schema, "\n---\n", tb.schema); bad += 1
    if rga != rgb:
        print(line, "row group sizes differ", rga[:20], rgb[:20]); bad += 1
    note = ""
    if ta.num_rows == tb.num_rows and not ta.equals(tb):
        # dictionary columns count as equal when the values match, even if the dictionary order (physical layout) differs
        def dec(col):
            col = col.combine_chunks() if col.num_chunks else col
            return col.dictionary_decode() if pa.types.is_dictionary(col.type) else col
        diffcols = [c for c in ta.column_names if not ta.column(c).equals(tb.column(c))]
        if all(pa.types.is_dictionary(ta.column(c).type) and dec(ta.column(c)).equals(dec(tb.column(c))) for c in diffcols):
            note = f" (dictionary columns {diffcols}: same values, only the dictionary order differs)"
            ta = tb
    if ta.num_rows != tb.num_rows or not ta.equals(tb):
        bad += 1
        print(line, "values differ")
        for c in ta.column_names:
            ca, cb = ta.column(c).to_pylist(), tb.column(c).to_pylist()
            if ca != cb:
                n = 0
                for i, (x, y) in enumerate(zip(ca, cb)):
                    if x != y:
                        print(f"  col {c} row {i}:\n   py={x!r:.300}\n   rs={y!r:.300}")
                        n += 1
                        if n >= 3: break
                print(f"  col {c}: len py={len(ca)} rs={len(cb)}")
    else:
        print(line, "values match" + note, "(text bytes", sum(len(t.encode()) for t in ta.column("text").to_pylist() if t), ")")
sa = sorted(glob.glob(f"{py}/provenance/.tierdata/{config}/[0-9]*.json"))
for s in sa:
    o = os.path.join(f"{rs}/provenance/.tierdata/{config}", os.path.basename(s))
    ja, jb = json.load(open(s)), json.load(open(o))
    ja.pop("seconds"); jb.pop("seconds")
    # down to the formatting: identical apart from the seconds line
    ra = [l for l in open(s).read().split("\n") if not l.startswith(" \"seconds\"")]
    rb = [l for l in open(o).read().split("\n") if not l.startswith(" \"seconds\"")]
    same_txt = ra == rb
    if ja != jb or list(ja) != list(jb) or not same_txt:
        bad += 1
        print(os.path.basename(s), "stats differ (same text:", same_txt, ")")
        for k in ja:
            if ja[k] != jb.get(k): print("  ", k, ja[k], "|", jb.get(k))
    else:
        print(os.path.basename(s), "stats match (identical text apart from seconds)", {k: ja[k] for k in ("rows_in", "rows_out", "chars_in", "chars_out")}, ja["fw_quality_reasons"])
print("mismatches", bad)
sys.exit(1 if bad else 0)
