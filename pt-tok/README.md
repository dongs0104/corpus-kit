# pt-tok (Rust worker)

`pt-tok` reads text from parquet files and writes Megatron-LM / Megatron-Core indexed datasets
(`MMIDIDX` version 1, `.bin` + `.idx`). It is the fast engine behind `python/pt_tokenize.py --engine rust|auto`
and `python/pt_tokenize_ray.py`. It does not plan, resume or write manifests: the Python driver does that and feeds
`pt-tok` one task per line on stdin.

## Build

```bash
cd pt-tok
RUSTC_BOOTSTRAP=1 cargo build --release --locked --features gigatoken   # -> target/release/pt-tok
./target/release/pt-tok --version    # pt-tok 0.1.0 (tokenizers 0.23.2, gigatoken 0.11.0)
```

or `bash scripts/build_pt_tok.sh` from the repository root (the same command; extra arguments go to cargo, e.g.
`-j 16`). The recommended build has the `gigatoken` Cargo feature: a second encode engine built on
[gigatoken](https://github.com/marcelroed/gigatoken) (MIT), vendored in `../third_party/gigatoken` (see its
`PATCHES.md`; no Python is linked), which pt-tok then uses by default when it can (see [Engines](#engines)).
gigatoken uses the unstable `portable_simd` feature, so the build needs a nightly toolchain
(`cargo +nightly build --release --locked --features gigatoken`) or a stable one that accepts it with
`RUSTC_BOOTSTRAP=1` (tested with stable 1.100.1).

Without the feature (the Cargo default) pt-tok is plain stable Rust and encodes with `tokenizers` only:

```bash
cargo build --release --locked        # or: PT_TOK_FEATURES= bash scripts/build_pt_tok.sh
./target/release/pt-tok --version    # pt-tok 0.1.0 (tokenizers 0.23.2)
```

A recent Rust toolchain (tested with Rust 1.100). `Cargo.lock` is committed; `--locked` builds exactly the versions that were tested.
`tokenizers` is pinned to `=0.23.2`, the same version as the Python package used for the byte-identical tests.
If you change it, pin the Python `tokenizers` package to the same version and rerun `tests/`.

## Command line

```
pt-tok --tokenizer <tokenizer.json | dir with tokenizer.json> --eod <token> [options] < tasks.jsonl > results.jsonl
```

| option | default | meaning |
|---|---|---|
| `--tokenizer PATH` | required | a Hugging Face `tokenizer.json`, or a directory that contains one |
| `--eod TOKEN` | required | token appended to every document, e.g. `<|endoftext|>`; must exist in the vocabulary |
| `--key COLUMN` | `text` | text column; must be a top-level string column (`string`, `large_string` or `string_view`) |
| `--threads N` | all cores | size of the rayon pool shared by all tasks |
| `--inflight T` | `max(2, threads/16)` | tasks processed at the same time (each has a coordinator thread) |
| `--window R` | `max(4, 2*threads/inflight)` | row groups of one task decoded/encoded at the same time |
| `--batch B` | `4096` | arrow record batch size when reading a row group |
| `--engine E` | `$PT_TOK_ENGINE`, else `auto` (build with the `gigatoken` feature) or `hf` (without) | encode engine: `hf`, `gigatoken` or `auto`, see [Engines](#engines) |
| `--gt-cache-mb M` | `0` (gigatoken's 512) | gigatoken engine: pretoken-cache budget per thread in MiB. The caches are most of the engine's memory. Output does not depend on it |
| `--max-docs N` | `0` (all) | only the first N non-empty documents of each task (for tests) |
| `-h`, `--help` / `-V`, `--version` | | `--version` names gigatoken when the build has the feature: `pt-tok 0.1.0 (tokenizers 0.23.2, gigatoken 0.11.0)`; the Python drivers use it to choose their engine |

## Task protocol

stdin, one JSON object per line (tasks start as soon as their line arrives, so a long-lived process can be fed a
work queue):

```json
{"src": "/data/a.parquet", "lo": 0, "hi": 0, "rg": false, "prefix": "/out/a_text_document", "tmp": "/out/.a_text_document.tmp123"}
{"src": "/data/b.parquet", "lo": 8, "hi": 16, "rg": true, "prefix": "/out/b.rg001_text_document", "tmp": "/out/.b.rg001_text_document.tmp123"}
```

- `rg: true` -> only row groups `lo..hi` (end exclusive) of `src`; `rg: false` -> the whole file (`lo`/`hi` ignored).
- Output goes to `<tmp>.bin`/`<tmp>.idx` first and is renamed to `<prefix>.bin`/`<prefix>.idx` when complete.
  The parent directory of `prefix` is created if needed. `tmp` must be on the same filesystem as `prefix`.

stdout, one JSON object per finished task (in completion order, not input order):

```json
{"prefix": "/out/a_text_document", "docs": 1000, "tokens": 523311, "text_chars": 2410034, "seconds": 0.4}
{"prefix": "/out/b.rg001_text_document", "error": "no column \"text\" in /data/b.parquet"}
```

A failed task removes its temporary files and does not stop the others; a line that is not a valid task is a
fatal error. The process exits when stdin is closed and
all tasks are done.

## What is written

For every non-null, non-empty text, in file order: `tokenizer.encode(text, add_special_tokens=False)` followed by the
EOD id. Token dtype is `uint16` if the vocabulary including added tokens has fewer than 65500 entries, else `int32`
(the same rule as Megatron's `DType.optimal_dtype`). The `.idx` holds one sequence per document: header
`MMIDIDX\0\0`, version 1, dtype code, sequence count, document count, then sequence lengths (int32), byte offsets
(int64) and document indices `0..n` (int64).

## Engines

| engine | encoder | tokenizers it takes |
|---|---|---|
| `hf` (default without the feature) | Hugging Face `tokenizers` 0.23.2 (`encode_fast`) | any `tokenizer.json` |
| `gigatoken` | gigatoken 0.11.0 (build feature `gigatoken`) | BPE `tokenizer.json`: byte-level (GPT-2 / tiktoken style, e.g. Qwen, Llama 3) or SentencePiece-style with `byte_fallback` (e.g. Llama 2, Gemma) |
| `auto` (default with the feature) | gigatoken when it can be used, else `hf` (always `hf` without the feature) | any |

The default is `$PT_TOK_ENGINE` when it is set, else `auto` in a build with the feature and `hf` in one without.

The output files are byte-identical to the `hf` engine's (checked by `tests/test_byte_identical.py`, which tests this
engine when pt-tok was built with the feature). Everything except the encode call is shared: task protocol, skipped
texts, EOD, dtype, row-group streaming and file writing.

Unicode versions: gigatoken's Unicode tables (ICU data, Unicode 17) are newer than those of `tokenizers` 0.23.2, so a
few code points are encoded differently, e.g. combining marks added after Unicode 10 that gigatoken's NFC puts in
canonical order (`U+1AC6 U+1ACA`). At start pt-tok encodes every code point of planes 0-3 and 14 in a few short
contexts with both libraries (about 3 s with 16 threads) and lists those that differ (191 for Qwen3, 0 for Gemma 3);
documents that contain one of them are encoded with `tokenizers`, the others with gigatoken. The count is printed on
stderr at start and the number of such documents at exit. `PT_TOK_GT_UNSAFE_OUT=file.json` writes the list.

Before it is used, gigatoken must load the tokenizer and agree with `tokenizers` on a built-in set of texts
(whitespace runs, digits, contractions, Hangul/CJK/emoji, special-token strings, control characters, NFC corner
cases). Otherwise `--engine gigatoken` exits with an error that names the reason (for example
`Unsupported model type "WordPiece"`, or the first text where the two disagree), and `--engine auto` prints the reason
on stderr and uses `hf`. The chosen engine is printed on stderr at start (`pt-tok: engine gigatoken (byte-level
BPE); ...`, `pt-tok: engine hf`, `pt-tok: engine hf (gigatoken not used: ...)`).

The Python drivers pass pt-tok's engine as `--engine`: `$PT_TOK_ENGINE` when it is set, else `auto` for a gigatoken
build (nothing, i.e. `hf`, for a build without it), for `--engine rust` as for `--engine auto`. So with a gigatoken
build `python python/pt_tokenize.py --src ...` uses gigatoken inside pt-tok, and

```bash
PT_TOK_ENGINE=hf python python/pt_tokenize.py --engine rust --src ... --out ... --tokenizer ... --eod ...
```

forces `tokenizers`. `pt_tokenize_ray.py` decides it on the driver and passes it to the pt-tok of every node.

## How it is fast

- One process, one rayon pool for all tasks: documents of a row group are encoded in parallel, and row groups of a
  task are decoded and encoded concurrently (`--window`) while a coordinator thread writes finished row groups in
  order. File writes never block a pool thread, and there is no barrier between windows.
- Only the text column is decoded (parquet projection); strings are borrowed from arrow buffers without copies.
- `encode_fast` (no offset tracking) and the mimalloc allocator.
- With `--engine gigatoken`, each record batch is encoded by gigatoken's chunked parallel encoder (per-thread
  tokenizer forks with warm pretoken caches, SIMD pretokenizers) on the same rayon pool, and the ragged result is
  written into the file dtype with the EOD tokens in one pass.
