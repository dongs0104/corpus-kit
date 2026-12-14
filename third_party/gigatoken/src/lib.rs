// Vendored from github.com/marcelroed/gigatoken (MIT), commit cd5ee648 (v0.11.0).
// Rust-only build for pt-tok: the pyo3/numpy Python bindings (src/bindings, the
// #[pyclass]/#[pymodule] items that used to live here), the BPE trainer and the
// HF Hub downloader are not part of this copy. See ../PATCHES.md.
#![feature(portable_simd)]

pub(crate) mod batch;
pub(crate) mod bpe;
pub(crate) mod input;
pub mod pretokenize;
pub(crate) mod token;
pub use crate::batch::{WorkerPool, encode_docs_ragged, sp_encode_docs_ragged};
pub use crate::bpe::Tokenizer;
pub use crate::bpe::sentencepiece::EncodeState;
// pt-tok patch: name the SentencePiece model type outside the crate.
pub use crate::bpe::SentencePieceBPE;
pub mod load_tokenizer;
