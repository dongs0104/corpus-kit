# Vendored gigatoken: what was changed

Upstream: https://github.com/marcelroed/gigatoken, commit `cd5ee648` (version 0.11.0), MIT license
(`LICENSE` in this directory is the upstream file, unchanged). gigatoken is not published on crates.io, so pt-tok
carries the Rust sources it needs and uses them as a path dependency (`pt-tok/Cargo.toml`, feature `gigatoken`).

Only the Rust library that encodes text is kept. The changes, all mechanical:

1. **Removed files**
   - `src/bindings/` (all pyo3/numpy Python bindings) and the `#[pyclass]` / `#[pyfunction]` / `#[pymodule]` items of
     `src/lib.rs`: pt-tok must not link Python.
   - `src/bpe_train.rs` (BPE trainer, only reachable from the Python bindings).
   - `src/main.rs` (upstream's ad-hoc benchmark binary).
   - `src/test_hub.rs` and everything outside `src/` (Python package, tests, fixtures, benches, notebooks, docs,
     `pyproject.toml`, `rust-toolchain.toml`, `Cargo.lock`).
2. **`src/lib.rs`** rewritten to the module declarations and Rust re-exports of upstream's `lib.rs`
   (`WorkerPool`, `encode_docs_ragged`, `sp_encode_docs_ragged`, `Tokenizer`, `EncodeState`, `pretokenize`,
   `load_tokenizer`), plus one added re-export: `pub use crate::bpe::SentencePieceBPE;` so callers can name the
   SentencePiece model type returned by `load_tokenizer::hf::load_hf_slice`.
3. **`src/load_tokenizer/mod.rs`**: `pub mod hub;` (Hugging Face Hub download over HTTPS with `ureq`) is behind the
   new optional feature `hub` (off by default). pt-tok only reads local `tokenizer.json` files.
4. **`Cargo.toml`**
   - dropped dependencies: `pyo3`, `numpy` (bindings), `dashmap`, `indicatif`, `priority-queue` (trainer);
     `ureq` is optional (feature `hub`); all dev-dependencies, benches and profiles dropped
     (`test = false`, `bench = false`, `doctest = false`: upstream's unit tests need fixtures and the Hub helpers
     that are not vendored).
   - `crate-type` is the default `lib` (upstream also builds a `cdylib` for Python).
   - `icu`: feature `datagen` dropped (only `compiled_data` is used by the encoder).
   - `parquet` / `arrow-array` / `arrow-schema`: 59 -> 60.2, the version pt-tok already uses, so the build has one
     copy of arrow/parquet. The vendored code compiles unchanged against 60.2 (it only uses the parquet reader in
     `src/input/parquet.rs`, which pt-tok does not call).
   - `publish = false`.

Dependency versions are resolved by pt-tok's `Cargo.lock`, not upstream's. In particular `icu` resolves to 2.x with
ICU4X data 2.4 (Unicode 17), newer than the data in upstream's lock and in the gigatoken 0.11.0 wheel; with Qwen3 the
code points that encode differently from `tokenizers` are 191 here against 157 with the wheel (the 34 extra are
Unicode 17 additions). pt-tok finds this set at start and routes those documents to `tokenizers` (see
`pt-tok/README.md`, Engines), so the output does not depend on it.

No encoder, pretokenizer, normalizer or loader source line was changed: token ids are upstream's.

## Toolchain

The crate uses `#![feature(portable_simd)]` (upstream pins a nightly toolchain). Build it either with a nightly
toolchain or with a stable toolchain and `RUSTC_BOOTSTRAP=1` (tested: stable 1.100.1, see `pt-tok/README.md`).

## Updating

Copy `src/` from a new upstream commit, then re-apply items 1-4 (delete the files of item 1, keep this `lib.rs`,
`load_tokenizer/mod.rs` and `Cargo.toml` and merge upstream changes to their module lists and dependency versions),
update the commit in this file, `../../NOTICE` and `src/lib.rs`, and rerun `tests/test_byte_identical.py`.
