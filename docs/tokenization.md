# Tokenization with pt-tok

Fast, resumable tokenization of pretraining corpora into
[Megatron-LM](https://github.com/NVIDIA/Megatron-LM) indexed datasets (`.bin` / `.idx`).

- **Rust worker** (`pt-tok/`): reads parquet, tokenizes with Hugging Face
  [`tokenizers`](https://github.com/huggingface/tokenizers) on all cores, and writes the Megatron `MMIDIDX` format
  directly. Its output is **byte-identical** to the reference Python engine (tested, see below).
  With the Cargo feature `gigatoken` (the default of `scripts/build_pt_tok.sh`) the worker encodes with the vendored
  gigatoken Rust crate whenever it can load the tokenizer, and with `tokenizers` otherwise; same output, see
  [pt-tok/README.md](../pt-tok/README.md#engines).
- **Python driver** (`python/pt_tokenize.py`): plans the work (files, row-group parts of big parquet files, byte-range
  parts of big jsonl files), skips what is already done, writes a manifest per output, and runs the Rust worker, the
  gigatoken engine or a pure-Python process pool. Also reads `.jsonl`, `.jsonl.gz` and `.jsonl.zst`.
- **gigatoken engine** (`--engine gigatoken`, optional): encodes with
  [gigatoken](https://github.com/marcelroed/gigatoken) (MIT, a separate package) in the driver process and streams
  batches to the writer. Supports byte-level BPE and
  SentencePiece-BPE `tokenizer.json` files only (no WordPiece / Unigram).
- **Multi-node** (`python/pt_tokenize_ray.py` + `scripts/ray_cluster.sh`): one Rust worker (or one gigatoken engine)
  per node fed from a shared work queue over a Ray cluster built from a plain hostfile. Or, without Ray,
  `--shard i/N` on N hosts.

## Install

Requirements: Python 3 (tested with 3.12) with `pyarrow`, `numpy` and `tokenizers==0.23.2`; a Rust toolchain for the fast engine;
`ray` for multi-node runs.

```bash
# Run from the repository root.
pip install -r python/requirements.txt              # pyarrow, numpy, tokenizers==0.23.2
bash scripts/build_pt_tok.sh                        # -> pt-tok/target/release/pt-tok, with the gigatoken engine
pip install "ray[default]"                          # optional, multi-node
pip install gigatoken==0.11.0                       # optional, Python gigatoken engine (pulls in awkward)
```

`scripts/build_pt_tok.sh` runs `RUSTC_BOOTSTRAP=1 cargo build --release --locked --features gigatoken` in `pt-tok/`
(the vendored gigatoken crate uses `portable_simd`, a nightly feature; `RUSTC_BOOTSTRAP=1` lets a stable toolchain
build it, tested with 1.100.1; `CARGO="cargo +nightly"` uses a nightly toolchain instead). Without the feature the
worker is plain stable Rust and encodes with `tokenizers` only: `PT_TOK_FEATURES= bash scripts/build_pt_tok.sh`, or
`cargo build --release --locked` in `pt-tok/` (the Cargo default has no features). `pt-tok --version` names gigatoken
when the build has it.

The driver finds the worker at `--pt-tok PATH`, `$PT_TOK_BIN`, `pt-tok` on `PATH`, or
`pt-tok/target/release/pt-tok` in this checkout. Without it, everything still works with the gigatoken package (if
installed) or the Python engine (slower).

### Which engine runs

`--engine auto` (the default of `pt_tokenize.py` and `pt_tokenize_ray.py`) takes the first that applies and prints
the choice and the reason on stderr (`pt_tokenize: engine rust (pt-tok --engine auto) - auto: pt-tok ... is built with
gigatoken`):

1. pt-tok is built with the gigatoken feature and every input is parquet -> **rust**, and pt-tok runs with
   `--engine auto`: gigatoken when it can load the tokenizer and passes its self-check, else `tokenizers` (fastest);
2. the gigatoken package imports, loads the tokenizer and passes the probe texts -> **gigatoken** (Python engine;
   also reads jsonl);
3. pt-tok without the feature, every input parquet -> **rust** (`tokenizers`);
4. **python** (`pt_tokenize.py` only; `pt_tokenize_ray.py` exits with an error).

A tokenizer gigatoken cannot encode (WordPiece, Unigram, a probe mismatch) is not an error under `auto`: one warning
line on stderr and the next candidate. Explicit engines (`--engine rust|gigatoken|python`) are used as given.

pt-tok's own encoder is `$PT_TOK_ENGINE` (`hf`, `gigatoken` or `auto`) when it is set, else `auto` for a build with
the feature and `hf` for one without. This holds for `--engine rust` and `--engine auto` alike: e.g.
`PT_TOK_ENGINE=hf python python/pt_tokenize.py --engine rust ...` runs pt-tok with `tokenizers` only. The drivers
decide it once and pass it to pt-tok as `--engine` (with `pt_tokenize_ray.py` to the pt-tok of every node, so worker
nodes do not need the variable; each node's choice is printed in the `pt-tok actors:` line).

## Quick start: one machine

```bash
# any Hugging Face tokenizer.json; Qwen/Qwen3-0.6B (Apache-2.0) as an example
python -c 'from huggingface_hub import hf_hub_download as d; d("Qwen/Qwen3-0.6B", "tokenizer.json", local_dir="tok")'

python python/pt_tokenize.py \
    --src examples/data --out out \
    --tokenizer tok/tokenizer.json --eod '<|endoftext|>' --key text --procs 16
```

```
tasks 1 shard 0/1: 1  todo 1 (0.00 GiB)  tokenizer 0d96ecc916745b3a  procs 16  out .../out
pt_tokenize: engine rust (pt-tok --engine auto) - auto: pt-tok .../pt-tok/target/release/pt-tok is built with gigatoken
engine rust (.../pt-tok/target/release/pt-tok, 16 threads, pt-tok engine auto)
pt-tok: engine gigatoken (byte-level BPE); 191 code points encode differently from tokenizers (scan 2.5s), ...
[1/1] sample_text_document docs 46 tok 1368  ...
done 1/1 fails 0  0.000B tokens  0.3s
```

`examples/run_single_node.sh` does the same (download, tokenize, rerun as a no-op, decode a few documents with
`examples/read_output.py`). `--src` takes files, directories (walked recursively) and globs.

## Quick start: several machines (Ray)

Every host needs passwordless ssh from the first one, Python with `ray`, and the same paths for this checkout, the
`pt-tok` binary, the tokenizer, the input and the output directory (in practice a shared filesystem).

```bash
cat > hosts.txt <<EOF
node-a
node-b
node-c
EOF
# on node-a:
bash scripts/ray_cluster.sh --hostfile hosts.txt -- \
    python python/pt_tokenize_ray.py --src /data/corpus --out /data/tokenized \
        --tokenizer /models/tok/tokenizer.json --eod '<|endoftext|>'
```

`ray_cluster.sh` starts a Ray head on this host and a worker on every other host over ssh, waits until all have
joined, runs the command, and stops only the Ray processes it started. It only needs a hostfile: with Slurm use
`scontrol show hostnames "$SLURM_JOB_NODELIST" > hosts.txt`; an MPI-style `host slots=N` file also works. If you
already have a Ray cluster, skip the script and pass `--address` (or set `RAY_ADDRESS`).

The driver plans the same tasks as `pt_tokenize.py`, then keeps `--inflight` tasks queued on every node and hands the
next task to whichever node finishes first, so faster nodes take more work. Without Ray, run
`pt_tokenize.py ... --shard k/N` on host k of N instead (fixed shares, same outputs).

## Output format

For each input file (or part of one) under `--out`, named after the input path relative to `--src-root`
(default: the `--src` directory, or the common directory of all inputs):

```
out/
  sub/a_text_document.bin              # token ids, uint16 (vocab < 65500) or int32
  sub/a_text_document.idx              # Megatron MMIDIDX v1 index: one sequence per document
  sub/a_text_document.manifest.json    # what was done (below)
  big.rg000_text_document.{bin,idx,manifest.json}   # row groups of a parquet > --parquet-chunk-mb (default 64)
  big.rg001_text_document...
  huge.p000_text_document...           # byte ranges of a .jsonl > --chunk-gb (default 4)
```

- Each non-null, non-empty text is encoded **without** special tokens and the `--eod` token is appended — the same as
  Megatron's `tools/preprocess_data.py --append-eod`. Documents keep their order within a file or part.
- An input with no documents (0 rows, no row group at all, or only null/empty texts) still gets its output, with every
  engine: an empty `.bin`, a valid 0-document `.idx` and a manifest with `docs: 0`, so it counts as done on a rerun.
  Leave such parts out of a blend (they have no tokens to weight).
- The files load directly with `megatron.core.datasets.indexed_dataset.IndexedDataset(prefix)`; list the prefixes in
  your blend (`--data-path`). `python/mmidx.py` is a dependency-free reader (numpy only).
- `manifest.json`: `src`, `lo`/`hi` (row-group or byte range), `src_size`, `src_mtime`, `tokenizer`, `tokenizer_sha`
  (sha256 of `tokenizer.json` + `tokenizer_config.json`), `key`, `eod`, `docs`, `tokens`, `text_chars`, `seconds`,
  `engine`, `host`, `finished`.

## Resume

Rerun the same command. A task is skipped when its manifest exists, its `.bin`/`.idx` exist, and the manifest matches
the current source path, range, size, mtime, tokenizer hash and text key. Everything else is (re)done.

- Outputs are written to hidden temporary files and renamed into place; the manifest is written last. A crash leaves
  at most temporary files and outputs without a manifest, which are redone.
- A changed source file (size or mtime) is redone; a changed tokenizer redoes everything.
- Keep `--parquet-chunk-mb`, `--chunk-gb` and `--src-root` the same between runs of one output directory: they decide
  the output names. (A file already done whole stays whole.)
- `--plan-json` prints the plan with per-task `done` flags and a summary, without running anything.

## Correctness: byte-identical to the Python reference

`tests/test_byte_identical.py` builds a small synthetic corpus (string and large_string columns, several compressions,
many row groups, nulls, empty and whitespace-only texts, very long documents, Hangul/CJK/emoji/combining marks,
control characters, special-token strings inside the text, a nested column with the same name, empty files with and
without a row group) and
checks, for each tokenizer:

1. the Rust and Python engines write byte-identical `.bin` and `.idx` files and the same manifest counts
   (whole files, row-group parts, and `--max-docs`); Rust with 1 and 8 threads is identical;
2. every document read back from the files equals `tokenizers.Tokenizer.encode(text, add_special_tokens=False).ids`
   plus EOD, computed independently from the parquet source;
3. row-group parts concatenated equal the whole-file output; the jsonl reader writes the same tokens as parquet;
4. a rerun does nothing, and touching one source redoes exactly its outputs.

A byte-level BPE with a small vocabulary (uint16 output) is trained on the fly; real tokenizers (int32 output) are
passed by path:

```bash
python tests/test_byte_identical.py --tokenizer /path/to/tokenizer.json --eod '<|endoftext|>'
python tests/test_ray_queue.py                    # Ray queue mode == single-node output (local Ray instance)
python tests/test_auto_engine.py                  # --engine auto: the choice (unit) and its output (end to end)
# or: PT_TOK_TEST_TOKENIZER=/path/to/tokenizer.json python -m pytest tests -q
```

The guarantee holds because both engines call the same `tokenizers` version (the crate is pinned to `=0.23.2`; use
the same Python package version) and apply the same rules for skipping texts, EOD and dtype.

When gigatoken is installed the same checks run for `--engine gigatoken` (one batch per task, tiny batches with and
without the writer thread, 1 and 8 threads, row-group parts, `--max-docs`, jsonl, and a rerun over a Rust output
directory being a no-op).

gigatoken is a separate implementation, so the engine guards the places where it can differ from `tokenizers`:

- **Unicode version.** gigatoken's normalizers and character classes use newer Unicode tables than `tokenizers`
  0.23.2. With an NFC normalizer (Qwen3) the two disagree on about 160 code points: combining marks added in Unicode
  11-16 (e.g. U+1AC6..U+1ACE, U+08CA..U+08D3, U+0EBA) and code points that were unassigned before Unicode 16. For
  example `"᫊᫆"` is put in canonical order by gigatoken's NFC and left as is by `tokenizers`, so the same
  bytes come out in a different order. At start-up the engine encodes every code point of planes 0-3 and 14 in a few
  short contexts with both libraries (about 10 s, cached in `~/.cache/pt-tok` per tokenizer and library versions)
  and encodes the rare documents that contain such a code point with `tokenizers` instead. Tokenizers without a
  Unicode normalizer (the small BPE, gemma-3) have none.
- **Probe texts.** Before the first task the engine compares both libraries on a fixed set of texts (special-token
  strings inside the text, whitespace, control characters, emoji, Hangul, CJK); any difference stops the run with an
  error that suggests `--engine rust`.
- **Unsupported tokenizers.** A `tokenizer.json` gigatoken cannot load (WordPiece, Unigram, ...) stops an explicit
  `--engine gigatoken` run with a clear error (the tests report it as SKIP); `--engine auto` goes on with the next
  engine.
