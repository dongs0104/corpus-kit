#!/bin/bash
# run_single_node.sh [tokenizer.json] : tokenize examples/data/sample.parquet on this machine and print a few documents.
#
# Without an argument the Qwen/Qwen3-0.6B tokenizer (Apache-2.0) is downloaded from the Hugging Face Hub with
# `huggingface_hub` into examples/tokenizer/. Any Hugging Face tokenizer.json works; pass its EOD token with EOD=...
# Needs: python with pyarrow, numpy, tokenizers (+ huggingface_hub for the download) and, for the Rust engine, a built
# pt-tok (bash scripts/build_pt_tok.sh); without it the gigatoken package (if installed) or the Python engine is used.
set -euo pipefail
cd "$(dirname "$0")/.."
TOK=${1:-}
EOD=${EOD:-<|endoftext|>}
PY=${PY:-python3}
if [[ -z $TOK ]]; then
    TOK=examples/tokenizer/tokenizer.json
    [[ -f $TOK ]] || "$PY" -c 'from huggingface_hub import hf_hub_download as d
for f in ("tokenizer.json", "tokenizer_config.json"): d("Qwen/Qwen3-0.6B", f, local_dir="examples/tokenizer")'
fi
OUT=${OUT:-examples/out}
"$PY" python/pt_tokenize.py --src examples/data --out "$OUT" --tokenizer "$TOK" --eod "$EOD" --procs 4
# a second run finds every manifest and does nothing
"$PY" python/pt_tokenize.py --src examples/data --out "$OUT" --tokenizer "$TOK" --eod "$EOD" --procs 4
"$PY" examples/read_output.py "$OUT/sample_text_document" --tokenizer "$TOK" --show 3
