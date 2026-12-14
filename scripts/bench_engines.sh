#!/bin/bash
# bench_engines.sh OUTDIR TOKENIZER EOD KEY THREADS FILE... : time pt_tokenize.py with several engines on the same
# parquet files and thread budget, then byte-compare every .bin/.idx with the first run's output (the reference).
#
#   bash scripts/bench_engines.sh /tmp/bench tokenizer.json '<|endoftext|>' text 16 data/*.parquet
#   ENGINES="rust gigatoken" bash scripts/bench_engines.sh ...
#   ENGINES="rust gigatoken:gt16 gigatoken:gt256" EXTRA_gt16="--gt-batch-mb 16" EXTRA_gt256="--gt-batch-mb 256" ...
#
# Appends one JSON line per run to OUTDIR/bench.jsonl (wall time, tokens, peak RSS of the driver process and of its
# largest child process) and prints the comparison. Env: ENGINES ("python rust"; an entry ENGINE:LABEL runs ENGINE
# under the name LABEL, so one engine can run with several settings), PY (python3), EXTRA (more pt_tokenize.py
# arguments for every run, e.g. "--parquet-chunk-mb 256"), EXTRA_<LABEL> (more arguments for one run). `rust` runs
# pt-tok with its default engine (gigatoken when built with the feature); PT_TOK_ENGINE=hf for tokenizers only.
set -uo pipefail
OUT=${1:?outdir}; TK=${2:?tokenizer}; EOD=${3:?eod}; KEY=${4:?key}; TH=${5:?threads}; shift 5
(( $# )) || { echo "no input files" >&2; exit 64; }
PY=${PY:-python3}
HERE=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$OUT"
REPORT='
import glob, json, os, re, sys
o, e, l, th, t0, t1, rc, log, extra = sys.argv[1:10]; files = sys.argv[10:]
ms = [json.load(open(f)) for f in glob.glob(o + "/**/*.manifest.json", recursive=True)]
tok = sum(m["tokens"] for m in ms); docs = sum(m["docs"] for m in ms); wall = float(t1) - float(t0)
gib = sum(os.path.getsize(f) for f in files) / 2**30
rss = re.findall(r"peak RSS: driver (\d+) MiB, largest child (\d+) MiB", open(log).read())
rss = list(map(int, rss[-1])) if rss else [None, None]
print(json.dumps(dict(engine=e, label=l, extra=extra.strip(), threads=int(th), cpus=len(os.sched_getaffinity(0)),
                      files=len(files), parquet_gib=round(gib, 3), outputs=len(ms), docs=docs, tokens=tok,
                      wall_s=round(wall, 1), tok_per_s=round(tok / wall), mib_per_s=round(gib * 1024 / wall, 1),
                      rss_driver_mib=rss[0], rss_child_mib=rss[1], rc=int(rc))))
'
labels=()
for spec in ${ENGINES:-python rust}; do
    e=${spec%%:*}; l=${spec#*:}; labels+=("$l")
    o=$OUT/out-$l; rm -rf "$o"
    x=EXTRA_$l; ex="${EXTRA:-} ${!x:-}"
    t0=$(date +%s.%N)
    # shellcheck disable=SC2086
    "$PY" "$HERE/python/pt_tokenize.py" --src "$@" --out "$o" --tokenizer "$TK" --eod "$EOD" --key "$KEY" \
        --procs "$TH" --engine "$e" $ex > "$OUT/log-$l.txt" 2>&1
    rc=$?; t1=$(date +%s.%N)
    "$PY" -c "$REPORT" "$o" "$e" "$l" "$TH" "$t0" "$t1" "$rc" "$OUT/log-$l.txt" "$ex" "$@" >> "$OUT/bench.jsonl"
    tail -1 "$OUT/bench.jsonl"
done
list() { (cd "$1" && find . \( -name "*.bin" -o -name "*.idx" \) | sort); }
ref=$OUT/out-${labels[0]}
for l in "${labels[@]:1}"; do
    n=0; bad=0
    while read -r f; do
        n=$((n + 1)); cmp -s "$ref/$f" "$OUT/out-$l/$f" || { bad=$((bad + 1)); echo "DIFF $f"; }
    done < <(list "$ref")
    if [[ $(list "$ref") != $(list "$OUT/out-$l") ]]; then bad=$((bad + 1)); echo "DIFF file sets"; fi
    echo "compare $l vs ${labels[0]}: $n files, $bad differ" | tee -a "$OUT/compare.txt"
done
