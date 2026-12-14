#!/bin/bash
# run_ray.sh <hostfile> <src dir> <out dir> <tokenizer.json> [eod] : tokenize parquet on every host of <hostfile>.
#
# Run on the first host of <hostfile>. Every host needs passwordless ssh from it, python with ray + pyarrow, and the
# same paths for this repository, the pt-tok binary, the tokenizer, <src dir> and <out dir> (a shared filesystem).
# With a one-line hostfile it runs on this machine only (local Ray instance).
#   Slurm: scontrol show hostnames "$SLURM_JOB_NODELIST" > hosts.txt; bash examples/run_ray.sh hosts.txt ...
set -euo pipefail
cd "$(dirname "$0")/.."
HOSTS=${1:?hostfile}; SRC=${2:?src}; OUT=${3:?out}; TOK=${4:?tokenizer}; EOD=${5:-<|endoftext|>}
PY=${RAY_PY:-python3}
export RAY_PY=$PY
bash scripts/ray_cluster.sh --hostfile "$HOSTS" -- \
    "$PY" python/pt_tokenize_ray.py --src "$SRC" --out "$OUT" --tokenizer "$TOK" --eod "$EOD"
