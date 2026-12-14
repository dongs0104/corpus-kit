# Python driver

Tested with Python 3.12. Install with `pip install -r requirements.txt` (`ray`, `zstandard` and `gigatoken` are
optional).

## pt_tokenize.py

```
python pt_tokenize.py --src <file|dir|glob> ... --out DIR --tokenizer PATH --eod TOKEN [options]
```

| option | default | meaning |
|---|---|---|
| `--src ...` | required | input files, directories (walked recursively; names starting with `.` or `_` skipped) or globs. Formats: `.parquet`, `.jsonl`/`.json` (one object per line), `.jsonl.gz`/`.json.gz`, `.jsonl.zst` |
| `--out DIR` | required | output root |
| `--tokenizer PATH` | required | `tokenizer.json`, or a directory that contains it |
| `--eod TOKEN` | required | token appended to every document (e.g. `<|endoftext|>`, `</s>`, `<eos>`) |
| `--key NAME` | `text` | parquet column / jsonl field with the text |
| `--src-root DIR` | see text | output names are input paths relative to this directory. Default: the `--src` directory if there is exactly one, else the common directory of all inputs. Set it when the input list can change between runs |
| `--procs N` | usable cores - 4 | Python engine: worker processes; Rust and gigatoken engines: threads |
| `--engine auto\|rust\|python\|gigatoken` | `auto` | `auto`: (1) pt-tok built with the gigatoken feature and every task parquet -> `rust` (pt-tok encodes with gigatoken when it can); (2) the gigatoken package can encode the tokenizer -> `gigatoken`; (3) pt-tok without the feature, every task parquet -> `rust`; (4) `python`. The choice and the reason go to stderr (`pt_tokenize: engine ...`). `gigatoken` = gigatoken in this process (see below). pt-tok's own engine: `$PT_TOK_ENGINE`, else its build default (see [the tokenization guide](../docs/tokenization.md)) |
| `--gt-batch-mb X` | `16` | gigatoken engine: MiB of text per encode batch; `0` = a whole task at once (needs memory for the whole task) |
| `--gt-write-queue N` | `2` | gigatoken engine: encoded batches queued for the writer thread; `0` = write on the encoding thread |
| `--gt-cache-mb X` | gigatoken's (512) | gigatoken engine: encode-cache budget per thread; the caches are most of the engine's memory on long-tailed text (Korean). Output does not depend on it |
| `--pt-tok PATH` | lookup | Rust worker binary. Lookup: this option, `$PT_TOK_BIN`, `pt-tok` on `PATH`, `../pt-tok/target/release/pt-tok` |
| `--parquet-chunk-mb X` | `64` | parquet files bigger than X MiB are split into row-group ranges, one output each (`.rgNNN`); `0` = never split |
| `--chunk-gb X` | `4` | plain `.jsonl`/`.json` files bigger than X GiB are split into byte ranges (`.pNNN`); compressed files are never split; `0` = never |
| `--shard i/N` | `0/1` | this process takes every N-th task starting at i (tasks sorted biggest first) |
| `--max-docs N` | `0` | only the first N documents of every input; disables parquet splitting (for tests) |
| `--plan-json` | | print the plan (`tasks` with `done` flags, `summary`) as JSON and exit |
| `--dry-run` | | print the one-line plan summary and exit |

Exit status is non-zero if any task failed; failed tasks have no manifest and are retried by the next run.

Notes:
- Row-group splitting needs row groups: a parquet file written as one row group is one task whatever its size.
  Writing parquet with row groups of ~10-100k rows gives the best parallelism.
- `--engine python` uses `tokenizers.encode_batch` with `TOKENIZERS_PARALLELISM=false` in each process; it is the
  reference the Rust worker is tested against.
- The token dtype follows Megatron's `DType.optimal_dtype`: `uint16` if the vocabulary (with added tokens) has fewer
  than 65500 entries, else `int32`.
- The driver prints its peak RSS and that of its largest child process (the Rust worker) at the end.

### gigatoken engine

`--engine gigatoken` needs `pip install gigatoken` ([gigatoken](https://github.com/marcelroed/gigatoken), MIT; tested
with 0.11.0, which pulls in `awkward`) besides `tokenizers`, which still decides the EOD id and the dtype and encodes
the rare documents gigatoken would encode differently. Tasks run one after another in the driver process; inside a
task:

1. pyarrow reads the text column of the task's row groups in record batches (jsonl & co: the Python engine's reader),
   drops nulls and empty texts and collects about `--gt-batch-mb` MiB of text;
2. gigatoken encodes the batch on its thread pool (`--procs` threads, via `RAYON_NUM_THREADS`; the GIL is released);
   EOD is inserted after every document of the batch;
3. a writer thread appends the batch to the open temporary `.bin` (a queue of `--gt-write-queue` batches, in order),
   while the next batch is read and encoded. Only the int32 document lengths are kept; the `.idx` is written at the
   end, then both files are renamed into place and the manifest is written, as with the other engines.

Peak memory is a few batches (plus about 1 GiB for the two tokenizers and gigatoken's encode caches), not a whole
task. gigatoken disables its thread pool by default in forked children and multiprocessing workers (a pool inherited
over `fork` deadlocks); the engine passes `parallel=True` explicitly because it creates the pool in its own process
(the driver, or a Ray actor, which is not a fork child).

Start-up: the engine checks a set of probe texts against `tokenizers` and scans all code points for Unicode-version
differences (about 10 s the first time, then cached in `~/.cache/pt-tok`); see "Correctness" in [the tokenization guide](../docs/tokenization.md).
Tokenizers gigatoken cannot load (WordPiece, Unigram, ...) stop an explicit `--engine gigatoken` run with an error
(use `--engine rust` or `python`); `--engine auto` prints one warning line and goes on with the next engine.

## pt_tokenize_ray.py

Accepts `--src --out --tokenizer --eod --key --src-root --chunk-gb --parquet-chunk-mb --pt-tok` with the same meaning
as above (so the tasks and output names are the same as `pt_tokenize.py` with the same arguments), plus:

| option | default | meaning |
|---|---|---|
| `--address ADDR` | `$RAY_ADDRESS`, else `local` | Ray cluster to use; `local` starts a Ray instance on this machine |
| `--engine auto\|rust\|gigatoken` | `auto` | `rust` = one pt-tok process per node; `gigatoken` = the gigatoken engine inside the node's actor (one thread pool per node); `auto` = the rules of `pt_tokenize.py` decided on the driver (the gigatoken check is the probe texts only; there is no python engine, so the driver exits if neither pt-tok nor gigatoken can be used) |
| `--gt-batch-mb`, `--gt-write-queue`, `--gt-cache-mb` | | as for `pt_tokenize.py` |
| `--threads-per-node N` | node CPUs - reserve | pt-tok / gigatoken threads on every node (also the CPU count of a `local` instance) |
| `--reserve-cpus N` | `0` | cores per node left free |
| `--inflight N` | `2` | tasks queued per node (pt-tok or the gigatoken actor runs them concurrently) |
| `--nodes N` | all | use only the first N nodes |
| `--shard k/n[,k/n...]` | all | only these shards of the task list (same split as `pt_tokenize.py --shard`) |

With `--engine rust` only parquet inputs are processed (the Rust worker reads parquet); use `pt_tokenize.py` or
`--engine gigatoken` for jsonl. pt-tok's engine (`$PT_TOK_ENGINE` on the driver, else `auto` for a gigatoken build,
else pt-tok's default `hf`) is passed to every node's pt-tok as `--engine`, so worker nodes need neither the variable
nor the same environment; the driver prints `pt-tok actors:` with each node's `pt_tok` engine line (e.g.
`pt-tok: engine gigatoken (byte-level BPE); ...`). The checkout, the `pt-tok` binary (or the gigatoken package), the tokenizer, the inputs
and `--out` must be at the same paths on every node. With `--engine gigatoken` the driver prints one line per actor
first (`pool_threads` = threads the first parallel encode started, `worker_process` = whether gigatoken's default
would have run sequentially there).
Output: one JSON line per node (`host`, `threads`, `tasks`, `tokens`, `task_seconds`, `last_done`) and a summary line
(`tasks`, `failed`, `tokens`, `plan_s`, `run_s`, `wall_s`, `tok_per_s`).

## mmidx.py

`MMIdx(prefix)` reads a `.bin`/`.idx` pair with numpy only: `len(ds)`, `ds[i]` (token array), `ds.dtype`,
`ds.lengths`, `ds.num_tokens`. Used by the tests and `examples/read_output.py`.

## scripts/ray_cluster.sh

```
HOSTFILE=hosts.txt bash scripts/ray_cluster.sh -- <driver command...>
bash scripts/ray_cluster.sh --hostfile hosts.txt -- <driver command...>
```

Hostfile: one host per line (first column used, `#` comments allowed). Environment knobs: `RAY_PY` (python with
ray), `RAY_PORT` (6379), `RAY_JOIN_TIMEOUT` (600 s), `RAY_LOG_DIR` (`./ray-logs`), `RAY_WATCH_S` (30),
`RAY_TMPDIR`, `RAY_SSH_OPTS`, `RAY_ENV_PREFIXES` (extra variables to copy to the workers; names with KEY, TOKEN,
SECRET, PASSWORD, PASSWD, CREDENTIAL and `AWS_*` are never copied). If a node leaves while the driver runs, the
driver is stopped and the script exits with 75. See the header of the script for details.
