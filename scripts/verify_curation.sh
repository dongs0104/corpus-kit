#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python3}
export PYTHON
export TIERDATA_RS=${TIERDATA_RS:-"$PWD/tierdata-rs/target/release/tierdata-rs"}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export MARIN_BLOOM="$work/libmarin_bloom.so"
rustc --edition=2021 -O --crate-type cdylib scripts/marin_bloom.rs -o "$MARIN_BLOOM"
cargo test --release --locked --manifest-path tierdata-rs/Cargo.toml
"$PYTHON" examples/curate.py "$work/demo"
"$PYTHON" scripts/check_export.py "$work/demo/final"
"$PYTHON" tests/test_export.py
"$PYTHON" tests/test_export_pairs.py
"$PYTHON" tests/test_marin.py
bash tests/test_tierdata_dedup.sh
"$PYTHON" tests/test_worker_recovery.py
"$PYTHON" tests/test_pipeline.py
