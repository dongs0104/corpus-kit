#!/bin/bash
# test_tierdata_dedup.sh: build tierdata-rs and check `dedup all` on examples/data/sample.parquet.
#
#   bash tests/test_tierdata_dedup.sh
#   TIERDATA_RS=/path/to/tierdata-rs bash tests/test_tierdata_dedup.sh     # use an existing binary, skip the build
#   CARGO_BUILD_ARGS="--offline -j 16" PYTHON=/path/to/python bash tests/test_tierdata_dedup.sh
#
# The sample is given twice, as sources a and b (a has priority), so every document of b has an exact copy in a:
#   - every nonblank row of b is removed (keep=false, exact_dup=true, cluster_size >= 2, cluster_id = a document of a),
#   - invariants of the output columns (kept rows are their own cluster_id with max_sim_to_kept 1.0, removed rows
#     point to a kept document of the same cluster, cluster_size = number of rows with that cluster_id),
#   - summary.json counts agree with the parquet outputs,
#   - two workers running `dedup all` on the same run directory at once (shared claim queue), three workers started by
#     scripts/dedup_multinode.sh (--hosts localhost x3; one runs cluster/simmerge, the others --skip-single), the stages
#     run one by one, and 64 partitions (mostly empty parts) all write the same outputs as a single worker
#     (scripts/dedup_compare.py: every column and the summary counts),
#   - JSON lines inputs (.jsonl.zst, .jsonl.gz) give the same output as parquet
#   - incremental batches (--append-to, with and without --redecide) against one run (dedup_compare_batches.py)
#   - --max-chars (shingle a prefix) with dedup_ref.py, --id-col (input id copied into the keep files)
#   - --word-hash fast and --files-per-task keep the same documents; rep-verify with every cluster on the
#     large-cluster path (TIERDATA_BIG_GROUP=0) keeps the same documents as the one-by-one path
#     verify with parallel rounds (TIERDATA_VERIFY_BIG=0) gives the same edges
#     --exempt-col/--exempt-values: exempt docs are removed only as exact duplicates, other docs as without it
#   - --sig-bits 16 and 8 runs (one with a fresh map stage, one reusing the 32-bit map with --map-from) and
#     `dedup status`.
# If PYTHON can import datasketch, scripts/dedup_ref.py (Python reference implementation) is also compared with the
# 32-, 16- and 8-bit runs; otherwise that part is skipped. Needs PYTHON (default python3) with pyarrow and numpy.
# Env: TIERDATA_RS, CARGO (default cargo), CARGO_BUILD_ARGS, PYTHON, CARGO_TARGET_DIR (as for cargo).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PYTHON:-python3}
SAMPLE=$ROOT/examples/data/sample.parquet

if [[ -n ${TIERDATA_RS:-} ]]; then
    B=$TIERDATA_RS
else
    read -r -a CARGO_CMD <<< "${CARGO:-cargo}"
    read -r -a EXTRA <<< "${CARGO_BUILD_ARGS:-}"
    "${CARGO_CMD[@]}" build --release --locked --manifest-path "$ROOT/tierdata-rs/Cargo.toml" "${EXTRA[@]}"
    B=${CARGO_TARGET_DIR:-$ROOT/tierdata-rs/target}/release/tierdata-rs
fi
[[ -x $B ]] || { echo "FAIL: no tierdata-rs binary at $B" >&2; exit 1; }

W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
SRC="a=$SAMPLE,b=$SAMPLE"

echo "== single worker"
"$B" dedup all --run "$W/one" --sources "$SRC" --partitions 4 --threads 4 > "$W/one.log" 2>&1 \
    || { cat "$W/one.log"; echo "FAIL: dedup all"; exit 1; }

echo "== two workers on one run directory"
"$B" dedup plan --run "$W/two" --sources "$SRC" --partitions 4 > "$W/plan.log" 2>&1 || { cat "$W/plan.log"; exit 1; }
for k in 1 2; do
    "$B" dedup all --run "$W/two" --threads 2 --slots 2 --poll-sec 1 > "$W/two-$k.log" 2>&1 &
done
fail=0
for k in 1 2; do wait -n || fail=1; done
(( fail == 0 )) || { cat "$W"/two-*.log; echo "FAIL: dedup all (two workers)"; exit 1; }

echo "== three workers via scripts/dedup_multinode.sh"
"$B" dedup plan --run "$W/three" --sources "$SRC" --partitions 4 > "$W/plan3.log" 2>&1 || { cat "$W/plan3.log"; exit 1; }
launcher="$ROOT/tierdata-rs/scripts/dedup_multinode.sh"
bash "$launcher" check --run "$W/three" --hosts localhost --bin "$B"
if bash "$launcher" start --run "$W/three" --hosts localhost --single-host absent --bin "$B" --dry-run; then
    echo "FAIL: accepted an absent single-stage host"; exit 1
fi
bash "$ROOT/tierdata-rs/scripts/dedup_multinode.sh" start --run "$W/three" --hosts localhost,localhost,localhost \
    --bin "$B" --threads 2 -- --poll-sec 1 --slots 2 > "$W/mn.log" 2>&1 || { cat "$W/mn.log"; echo "FAIL: launcher"; exit 1; }
for k in 1 2 3; do
    pid=$(cat "$W/three/logs/localhost-$k.pid")
    for _ in $(seq 600); do kill -0 "$pid" 2>/dev/null || break; sleep 0.5; done
done
[[ -f $W/three/summary.json ]] || { cat "$W"/three/logs/*.out; echo "FAIL: three workers"; exit 1; }
grep -q "single-task stages (cluster, simmerge) on: localhost" "$W/mn.log" || { cat "$W/mn.log"; echo "FAIL: launcher single host"; exit 1; }
[[ $(grep -c '"stage":"cluster"' "$W/three/stages.jsonl") == 1 ]] || { echo "FAIL: cluster should run in one worker only"; exit 1; }
bash "$ROOT/tierdata-rs/scripts/dedup_multinode.sh" status --run "$W/three" --bin "$B" > "$W/status.log" 2>&1 \
    || { cat "$W/status.log"; echo "FAIL: status"; exit 1; }
grep -qE "^write +2 +2 +0 +0 +0" "$W/status.log" || { cat "$W/status.log"; echo "FAIL: status counts"; exit 1; }

echo "== stage by stage, 64 partitions"
"$B" dedup plan --run "$W/p64" --sources "$SRC" --partitions 64 > /dev/null 2>&1
for s in map bucket need gather verify cluster simgather sim simmerge write summary; do
    "$B" dedup "$s" --run "$W/p64" --threads 3 > "$W/p64-$s.log" 2>&1 || { cat "$W/p64-$s.log"; echo "FAIL: stage $s"; exit 1; }
done

echo "== --sig-bits 16 (own map stage) and 8 (--map-from the 32-bit run)"
"$B" dedup all --run "$W/b16" --sources "$SRC" --partitions 4 --threads 4 --sig-bits 16 > "$W/b16.log" 2>&1 \
    || { cat "$W/b16.log"; echo "FAIL: sig-bits 16"; exit 1; }
"$B" dedup plan --run "$W/b8" --map-from "$W/one" --sig-bits 8 > "$W/b8.log" 2>&1 && \
    "$B" dedup all --run "$W/b8" --threads 4 >> "$W/b8.log" 2>&1 || { cat "$W/b8.log"; echo "FAIL: sig-bits 8"; exit 1; }
echo "== --max-chars 100 and --id-col id"
"$B" dedup all --run "$W/cap" --sources "$SRC" --partitions 4 --threads 4 --max-chars 100 --id-col id > "$W/cap.log" 2>&1 \
    || { cat "$W/cap.log"; echo "FAIL: max-chars"; exit 1; }
echo "== JSON lines input (.jsonl.zst, .jsonl.gz) and --id-col from JSON"
mkdir -p "$W/jz" "$W/jg"
"$PY" - "$SAMPLE" "$W" <<'PY'
import json, sys
import pyarrow as pa
import pyarrow.parquet as pq
rows = pq.read_table(sys.argv[1]).to_pylist()
for d, codec, ext in (("jz", "zstd", "zst"), ("jg", "gzip", "gz")):
    with pa.CompressedOutputStream(f"{sys.argv[2]}/{d}/sample.jsonl.{ext}", codec) as f:
        for r in rows:
            f.write((json.dumps(r, ensure_ascii=False) + "\n").encode())
PY
"$B" dedup all --run "$W/jl" --sources "a=$W/jz/,b=$W/jg/" --partitions 4 --threads 4 > "$W/jl.log" 2>&1 \
    || { cat "$W/jl.log"; echo "FAIL: JSON lines input"; exit 1; }
"$B" dedup all --run "$W/jlid" --sources "a=$W/jg/sample.jsonl.gz" --partitions 4 --threads 4 --id-col id > "$W/jlid.log" 2>&1 \
    || { cat "$W/jlid.log"; echo "FAIL: JSON lines --id-col"; exit 1; }
"$PY" - "$SAMPLE" "$W/jlid/out/a/sample.parquet" <<'PY' || { echo "FAIL: id column from JSON lines"; exit 1; }
import sys
import pyarrow.parquet as pq
ids = pq.read_table(sys.argv[1], columns=["id"]).column("id").to_pylist()
t = pq.read_table(sys.argv[2])
assert t.column("id").to_pylist() == [str(ids[r]) for r in t.column("row").to_pylist()]  # JSON values other than strings are written as JSON text
PY
echo "== incremental batches: a, then b appended (earlier labels kept / --redecide)"
"$B" dedup all --run "$W/inc1" --sources "a=$SAMPLE" --partitions 4 --threads 4 > "$W/inc.log" 2>&1 \
    || { cat "$W/inc.log"; echo "FAIL: batch 1"; exit 1; }
mkdir -p "$W/bcopy" && cp "$SAMPLE" "$W/bcopy/"  # a new file (files already in the earlier batch are not added again)
for m in keep redecide; do
    x=; [[ $m == redecide ]] && x=--redecide
    "$B" dedup plan --run "$W/inc2-$m" --append-to "$W/inc1" $x --sources "b=$W/bcopy/$(basename "$SAMPLE")" >> "$W/inc.log" 2>&1 && \
        "$B" dedup all --run "$W/inc2-$m" --threads 4 >> "$W/inc.log" 2>&1 || { cat "$W/inc.log"; echo "FAIL: batch 2 ($m)"; exit 1; }
done
"$PY" "$ROOT/tierdata-rs/scripts/dedup_compare_batches.py" "$W/one" "$W/inc2-redecide" --procs 2 > "$W/cmp-inc-r.log" 2>&1 \
    || { cat "$W/cmp-inc-r.log"; echo "FAIL: re-decided batches differ from one run"; exit 1; }
# sample b is a copy of a (lower priority): keeping earlier labels gives the same keep set here
"$PY" "$ROOT/tierdata-rs/scripts/dedup_compare_batches.py" "$W/one" "$W/inc2-keep" --procs 2 > "$W/cmp-inc-k.log" 2>&1 || true
grep -q '"keep": 0,' "$W/cmp-inc-k.log" && grep -q '"cluster_id": 0,' "$W/cmp-inc-k.log" \
    || { cat "$W/cmp-inc-k.log"; echo "FAIL: batches (earlier labels kept) differ from one run"; exit 1; }
echo "== --word-hash fast / --files-per-task; rep-verify with every cluster on the large-cluster path"
"$B" dedup all --run "$W/wf" --sources "$SRC" --partitions 4 --threads 4 --word-hash fast --files-per-task 2 > "$W/wf.log" 2>&1 \
    || { cat "$W/wf.log"; echo "FAIL: --word-hash fast"; exit 1; }
"$PY" "$ROOT/tierdata-rs/scripts/dedup_compare.py" "$W/one" "$W/wf" --procs 2 > "$W/cmp-wf.log" 2>&1 || true
grep -q '"keep": 0,' "$W/cmp-wf.log" || { cat "$W/cmp-wf.log"; echo "FAIL: --word-hash fast keeps other documents"; exit 1; }
RV=(--partitions 4 --threads 4 --shingle auto --digits keep --lsh 16x7x2 --min-sim 0.7 --min-cont 0.8 --text-cont 0.75 --word-hash fast)
"$B" dedup all --run "$W/rv" --sources "$SRC" "${RV[@]}" > "$W/rv.log" 2>&1 || { cat "$W/rv.log"; echo "FAIL: rep-verify"; exit 1; }
TIERDATA_BIG_GROUP=0 "$B" dedup all --run "$W/rvbig" --sources "$SRC" "${RV[@]}" > "$W/rvbig.log" 2>&1 \
    || { cat "$W/rvbig.log"; echo "FAIL: rep-verify (large-cluster path)"; exit 1; }
"$PY" "$ROOT/tierdata-rs/scripts/dedup_compare.py" "$W/rv" "$W/rvbig" --procs 2 > "$W/cmp-rvbig.log" 2>&1 || true
grep -q '"keep": 0,' "$W/cmp-rvbig.log" || { cat "$W/cmp-rvbig.log"; echo "FAIL: large-cluster path keeps other documents"; exit 1; }
grep -q '"big_groups":\[[1-9]' "$W"/rvbig/sim/p*.json || { echo "FAIL: large-cluster path not taken"; exit 1; }
echo "== verify with every bucket on the parallel-round path (TIERDATA_VERIFY_BIG=0): same edges"
TIERDATA_VERIFY_BIG=0 "$B" dedup all --run "$W/vbig" --sources "$SRC" "${RV[@]}" > "$W/vbig.log" 2>&1 \
    || { cat "$W/vbig.log"; echo "FAIL: verify (parallel rounds)"; exit 1; }
grep -q '"big_buckets":[1-9]' "$W"/vbig/verify/p*.json || { echo "FAIL: parallel-round verify path not taken"; exit 1; }
"$PY" - "$W/rv" "$W/vbig" <<'PY' || { echo "FAIL: parallel-round verify gives other edges"; exit 1; }
import sys, glob, os
import numpy as np
fs = sorted(glob.glob(sys.argv[1] + "/verify/p*.edges"))
assert fs
for a in fs:
    b = os.path.join(sys.argv[2], "verify", os.path.basename(a))
    ea, eb = (np.fromfile(x, dtype="<u8").reshape(-1, 2) for x in (a, b))
    sa, sb = (e[np.lexsort((e[:, 1], e[:, 0]))] for e in (ea, eb))
    assert np.array_equal(sa, sb), a
PY
"$PY" "$ROOT/tierdata-rs/scripts/dedup_compare.py" "$W/rv" "$W/vbig" --procs 2 > "$W/cmp-vbig.log" 2>&1 || true
grep -q '"keep": 0,' "$W/cmp-vbig.log" || { cat "$W/cmp-vbig.log"; echo "FAIL: parallel-round verify keeps other documents"; exit 1; }
echo "== fuzzy exemption (--exempt-col/--exempt-values): exempt docs follow the exact rule only"
mkdir -p "$W/exin"
"$PY" - "$SAMPLE" "$W/exin" <<'PY'
import sys
import pyarrow as pa
import pyarrow.parquet as pq
t = pq.read_table(sys.argv[1])
t = t.append_column("grp", pa.array(["ex" if i % 3 == 0 else "no" for i in range(t.num_rows)]))
# exempt copies that differ only in spacing (longer, later doc id) of non-exempt docs: the dedup keeps the longer
# exempt copy as the cluster's doc, and it must stay (the non-exempt original is removed as its exact duplicate)
rows = t.to_pylist()
extra = [dict(r, text=r["text"].replace(" ", "  "), grp="ex") for r in rows if r["grp"] == "no" and r["text"] and " " in r["text"]][:8]
t = pa.concat_tables([t, pa.Table.from_pylist(extra, schema=t.schema)])
pq.write_table(t, sys.argv[2] + "/a.parquet")
pq.write_table(t, sys.argv[2] + "/b.parquet")
PY
printf '# exempt values\nex\n' > "$W/exvals.txt"
EXS="a=$W/exin/a.parquet,b=$W/exin/b.parquet"
"$B" dedup all --run "$W/exbase" --sources "$EXS" "${RV[@]}" > "$W/exbase.log" 2>&1 || { cat "$W/exbase.log"; echo "FAIL: exemption base run"; exit 1; }
"$B" dedup all --run "$W/ex" --sources "$EXS" "${RV[@]}" --exempt-col grp --exempt-values "$W/exvals.txt" > "$W/ex.log" 2>&1 \
    || { cat "$W/ex.log"; echo "FAIL: --exempt-col run"; exit 1; }
grep -q '"exempt":{"col":"grp"' "$W/ex/plan.json" || { echo "FAIL: exemption not in plan.json"; exit 1; }
"$PY" - "$W/exbase/out" "$W/ex/out" <<'PY' || { echo "FAIL: exemption rule"; exit 1; }
import sys, glob, os, re
import pyarrow.parquet as pq
def load(d):
    out = {}
    for f in glob.glob(d + "/*/*.parquet"):
        m = pq.ParquetFile(f).metadata.metadata
        out[(m[b"dedup.input"].decode(), int(m[b"dedup.doc0"]))] = pq.read_table(f).to_pydict()
    return out
base, ex = load(sys.argv[1]), load(sys.argv[2])
assert base.keys() == ex.keys() and len(ex) == 2
docs = []  # (doc id, normalized text, exempt, keep, base keep)
for (inp, d0), k in ex.items():
    t = pq.read_table(inp, columns=["text", "grp"]).to_pydict()
    b = base[(inp, d0)]
    for i, r in enumerate(k["row"]):
        assert k["fuzzy_exempt"][i] == (t["grp"][r] == "ex")
        docs.append((d0 + r, re.sub(r"\s+", " ", (t["text"][r] or "").lower()).strip(), k["fuzzy_exempt"][i], k["keep"][i], b["keep"][i]))
docs.sort()
groups = {}
for x in docs:
    groups.setdefault(x[1] or x[0], []).append(x)
restored = dropped = kept_copy = 0
for g in groups.values():
    # g sorted by doc id: g[0] is the exact root; the dedup (base run) keeps at most one doc of an exact group
    assert sum(x[4] for x in g) <= 1, g[0][0]
    for j, (d, norm, e, keep, bkeep) in enumerate(g):
        if e:
            want = bkeep or (j == 0 and not any(x[4] for x in g[1:]))
            assert keep == want, (d, keep, bkeep, j)
            restored += keep and not bkeep
            dropped += not keep
            kept_copy += keep and j > 0
        else:
            assert keep == bkeep, d
    assert sum(x[3] for x in g) <= 1, ("exact duplicate kept twice", g[0][0])
    if g[0][2]:
        assert any(x[3] for x in g), ("exempt root group lost", g[0][0])
ne = sum(1 for x in docs if x[2])
assert ne > 0 and dropped > 0 and kept_copy > 0, (ne, dropped, kept_copy)
print(f"exempt {ne} of {len(docs)}, restored {restored}, removed as exact {dropped}, kept later copy {kept_copy}")
PY
for r in two three p64 jl; do
    "$PY" "$ROOT/tierdata-rs/scripts/dedup_compare.py" "$W/one" "$W/$r" --procs 2 > "$W/cmp-$r.log" 2>&1 \
        || { cat "$W/cmp-$r.log"; echo "FAIL: $r differs from the single worker"; exit 1; }
done
"$PY" "$ROOT/tierdata-rs/scripts/dedup_compare.py" "$W/one" "$W/b16" --procs 2 > "$W/cmp-b16.log" 2>&1 || true
"$PY" "$ROOT/tierdata-rs/scripts/dedup_compare.py" "$W/one" "$W/b8" --procs 2 > "$W/cmp-b8.log" 2>&1 || true
for r in b16 b8; do
    grep -q '"n_bad_files": 0' "$W/cmp-$r.log" || { cat "$W/cmp-$r.log"; echo "FAIL: $r outputs"; exit 1; }
done

"$PY" - "$W" "$SAMPLE" <<'PY'
import glob, json, sys
import numpy as np
import pyarrow.parquet as pq

w = sys.argv[1]
SAMPLE_PATH = sys.argv[2]
bad = []


def check(cond, msg):
    if not cond:
        bad.append(msg)


plan = json.load(open(f"{w}/one/plan.json"))
n_each = plan["sources"][0]["rows"]
check([s["rows"] for s in plan["sources"]] == [n_each, n_each], "plan: both sources should have the same rows")
cols = ["row", "keep", "cluster_id", "cluster_size", "exact_dup", "max_sim_to_kept"]
t = {s: pq.read_table(f"{w}/one/out/{s}/sample.parquet") for s in "ab"}
for s in "ab":
    check(t[s].column_names == cols, f"{s}: columns {t[s].column_names}")
    check(t[s].column("row").to_pylist() == list(range(n_each)), f"{s}: row column")
keep = np.concatenate([t[s].column("keep").to_numpy(zero_copy_only=False) for s in "ab"])
cid = np.concatenate([t[s].column("cluster_id").to_numpy() for s in "ab"])
csz = np.concatenate([t[s].column("cluster_size").to_numpy() for s in "ab"])
exd = np.concatenate([t[s].column("exact_dup").to_numpy(zero_copy_only=False) for s in "ab"])
sim = np.concatenate([t[s].column("max_sim_to_kept").to_numpy().astype(np.float32) for s in "ab"])
doc = np.arange(2 * n_each, dtype=np.uint64)
blank = np.array([not (x or "").strip() for x in pq.read_table(SAMPLE_PATH)["text"].to_pylist()])
nb = np.flatnonzero(~blank) + n_each
empty = np.tile(blank, 2)
check(keep[empty].all() and not exd[empty].any() and (csz[empty] == 1).all(), "blanks stay independent")

# every document of b has an exact copy in a, and a has priority
check(not keep[nb].any(), "b: every nonblank row should be removed")
check(exd[nb].all() and (csz[nb] >= 2).all(), "b: every nonblank row should be an exact dup in a cluster of >= 2")
check((cid[nb] < n_each).all(), "b: cluster_id should be a document of a")
check(np.allclose(sim[nb], 1.0), "b: max_sim_to_kept should be 1.0 (identical text)")
# invariants
check((cid[keep] == doc[keep]).all(), "kept rows should be their own cluster_id")
check(np.allclose(sim[keep], 1.0), "kept rows should have max_sim_to_kept 1.0")
check(keep[cid.astype(np.int64)].all(), "cluster_id should always be a kept document")
ids, cnt = np.unique(cid, return_counts=True)
check((csz == cnt[np.searchsorted(ids, cid)]).all(), "cluster_size should equal the rows per cluster_id")
check(int(keep.sum()) == len(ids), "one kept document per cluster")
summ = json.load(open(f"{w}/one/summary.json"))
check(summ["total_docs"] == 2 * n_each, "summary: total_docs")
check(summ["kept"] == int(keep.sum()) and summ["removed"] == 2 * n_each - int(keep.sum()), "summary: kept/removed")
# two / three workers, 64 partitions == one worker (dedup_compare.py checked the summaries too)
for r in ["two", "three", "p64"]:
    for s in "ab":
        t2 = pq.read_table(f"{w}/{r}/out/{s}/sample.parquet")
        check(t2.replace_schema_metadata(None).equals(t[s].replace_schema_metadata(None)), f"{s}: {r} output differs")
# b-bit runs: same invariants
for r in ["b16", "b8"]:
    p = json.load(open(f"{w}/{r}/plan.json"))
    check(p["sig_bits"] == int(r[1:]), f"{r}: sig_bits in plan")
    tb = {s: pq.read_table(f"{w}/{r}/out/{s}/sample.parquet") for s in "ab"}
    kb = np.concatenate([tb[s].column("keep").to_numpy(zero_copy_only=False) for s in "ab"])
    cb = np.concatenate([tb[s].column("cluster_id").to_numpy() for s in "ab"])
    check(not kb[nb].any(), f"{r}: every row of b should be removed")
    check((cb[kb] == doc[kb]).all() and kb[cb.astype(np.int64)].all(), f"{r}: cluster_id invariants")
print(f"docs {2 * n_each}, kept {int(keep.sum())} (a {int(keep[:n_each].sum())}, b {int(keep[n_each:].sum())}), "
      f"clusters with >1 doc {int((cnt > 1).sum())}")
# --max-chars / --id-col: the id column is the input's, row for row; long docs were counted
cap = json.load(open(f"{w}/cap/summary.json"))
check(sum(s["docs_over_max_chars"] for s in cap["sources"]) > 0, "max-chars: no doc counted as longer than the cap")
ids = pq.read_table(SAMPLE_PATH, columns=["id"]).column("id").to_pylist()
for s in ("a", "b"):
    for f in glob.glob(f"{w}/cap/out/{s}/*.parquet"):
        t = pq.read_table(f)
        check(t.column_names[-1] == "id" and t.column("id").to_pylist() == [ids[r] for r in t.column("row").to_pylist()],
              f"id column of {f}")
if bad:
    print("FAIL:\n  " + "\n  ".join(bad))
    sys.exit(1)
print("checks OK")
PY

if "$PY" -c "import datasketch" 2>/dev/null; then
    echo "== Python reference (dedup_ref.py)"
    for r in one b16 b8 cap; do
        "$PY" "$ROOT/tierdata-rs/scripts/dedup_ref.py" "$W/$r" --procs 2 > "$W/ref-$r.log" 2>&1 \
            || { cat "$W/ref-$r.log"; echo "FAIL: dedup_ref.py ($r)"; exit 1; }
        echo "$r: $(tail -1 "$W/ref-$r.log")"
    done
else
    echo "== Python reference skipped (datasketch not importable by $PY)"
fi
echo "PASS"
