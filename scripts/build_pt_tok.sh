#!/bin/bash
# build_pt_tok.sh [cargo build arguments...]: build the Rust worker -> pt-tok/target/release/pt-tok
#
#   bash scripts/build_pt_tok.sh                     # with the gigatoken engine (recommended)
#   bash scripts/build_pt_tok.sh -j 16               # extra arguments go to cargo build
#   PT_TOK_FEATURES= bash scripts/build_pt_tok.sh    # without it: plain stable Rust, tokenizers only
#
# The gigatoken feature compiles the vendored crate in third_party/gigatoken, which uses nightly-only std features
# (portable_simd). RUSTC_BOOTSTRAP=1 lets a stable toolchain build it (tested with 1.100.1); with a nightly toolchain
# use CARGO="cargo +nightly". The Cargo default has no features, so `cargo build --release` stays a stable build.
# Env: PT_TOK_FEATURES (default gigatoken; empty = none), CARGO (default cargo).
set -euo pipefail
cd "$(dirname "$0")/../pt-tok"
F=${PT_TOK_FEATURES-gigatoken}
read -r -a CARGO_CMD <<< "${CARGO:-cargo}"
if [[ -n $F ]]; then
    RUSTC_BOOTSTRAP=1 "${CARGO_CMD[@]}" build --release --locked --features "$F" "$@"
else
    "${CARGO_CMD[@]}" build --release --locked "$@"
fi
./target/release/pt-tok --version
