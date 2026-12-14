# From Parquet to a training plan

The optional Python mixer runs on Linux with Python 3.11 or 3.12. The existing Rust commands still run without Python. The mixer produces Megatron data arguments and a launch script. Bring a model, optimizer, trainer and cluster configuration.

## Try it offline after installation

From the extracted **v0.5.1 or later** archive, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r python/requirements.txt -r python/requirements-mix.txt
python mix_demo.py runs/example
cat runs/example/blend.yaml
cat runs/example/plan/training-plan.json
cat runs/example/job/job.sbatch
```

From a source checkout, build with `cargo build --release --locked --manifest-path pt-tok/Cargo.toml`, then use `python examples/mix_demo.py runs/example` and `./scripts/corpus-kit` in place of `./corpus-kit`. Use a fresh output directory for each run.

The example trains a toy fastText model, annotates two synthetic sources, removes duplicate lines, tokenizes and allocates 256 tokens over four optimizer steps. The training command is `echo`. The example does not submit a job. The toy classifier and tokenizer are for testing only.

## 1. Annotate once

Start with a directory containing only your selected Parquet shards. For example, use the FineWeb walkthrough's `kept/data/web` directory. Each row needs a non-null `id` and string `text`. For cross-source matches, include all relevant shards under one root, with separate subdirectories per source. File paths are sorted, then rows are processed in input order.

```bash
./corpus-kit mix train --input labels.txt --epochs 10 --out classifier
./corpus-kit mix annotate --input raw --out attributes \
  --model classifier/model.bin --label __label__good \
  --min-chars 80 --span-words 32
```

Labels follow the [fastText supervised format](https://fasttext.cc/docs/en/supervised-tutorial.html), one labeled text per line. Use representative positive and negative training examples and calibrate thresholds on held-out data from each domain. Supply a trained model with its actual positive label to skip training. Omit `--model` to count duplicates without scoring. A score describes the original text before span edits.

The first pass counts SHA-256 keys in SQLite. The second writes row-aligned Parquet attributes for repeated regions plus ID, text hash and optional score. Paragraphs are individual nonempty lines. Spans are sliding whitespace-word windows confined to one line, disabled by default. Keys casefold text and collapse whitespace. Offsets are half-open Unicode code-point intervals in the original text. Occurrences include repeats within a document. This is a single-writer CPU implementation. The disk cost grows with distinct keys, especially with every word window enabled. Benchmark a shard before scaling. No Bloom false positives are used to delete text.

## 2. Apply a policy

```bash
./corpus-kit mix build --input raw --attributes attributes --out clean \
  --paragraph remove --span tag --min-frequency 2 --min-quality 0.7
```

Valid actions for each level are `keep` (ignore), `tag` (record later occurrences), `remove` (merge overlapping cuts and edit the text) and `drop` (discard a matching document). Defaults are paragraph tag and span keep. Run with tag first to inspect `audit.jsonl`. Each action considers keys meeting the global frequency threshold. The first eligible occurrence is protected against self-overlap. A rejected row does not claim keys. Quality filtering precedes deduplication. `--replacement` supplies a literal replacement per merged interval, and `--min-remaining` requires a minimum remaining stripped character count.

The builder verifies shard and sidecar hashes, row IDs and text hashes. It writes `data/`, `audit.jsonl` and `mix.json`. Protect the audit like the corpus. Edits update `chars` and clear stale `est_tokens` and `token_count` when present. Recompute other text-dependent metadata yourself. Rerun tokenization after edits.

## 3. Tokenize and allocate

Run the bundled Rust worker directly on a Parquet file or directory.

```bash
./corpus-kit tokenizer --input clean/data --out web-tokens \
  --tokenizer /data/model --eod '<|endoftext|>' --threads 8
```

Pass a local tokenizer.json or its directory. If the neighboring tokenizer_config.json contains eos_token as a string or an object with content, you can omit --eod. Supply the actual end-of-document token used in training if it differs from EOS. The command uses the Python 3.11+ standard library and the bundled pt-tok for whole-file Parquet tasks. It writes .bin, .idx and .manifest.json per shard. The low-level `tokenize` command still reads JSONL tasks from stdin.

Or let the mixer tokenize multiple sources. Save this example as `blend.yaml`. Paths are relative to the configuration. Change the tokenizer and token budget to match your data. Use the same tokenizer and end token across sources.

```yaml
mode: auto
alpha: 0.5
target_tokens: 104857600
seq_length: 2048
global_batch_size: 32
seed: 42
tokenizer:
  path: /data/model
  eod: "<|endoftext|>"
  threads: 8
  key: text
sources:
  web:
    input: clean/data
    tokens: web-tokens
    quality_report: clean/mix.json
    max_epochs: 1.0
  math:
    input: math/data
    tokens: math-tokens
    multiplier: 1.2
    max_epochs: 2.0
```

Remove quality_report if you did not score the web source. Use a separate token directory for each source. For pretokenized data omit input on that source. If all sources are pretokenized, omit the tokenizer block and --tokenize. When input is present, planning without --tokenize checks that the expected token files are current. Stale extra prefixes require a fresh output directory. Resume relies on path, size and second-resolution modification time for source identity. Keep inputs immutable.

Auto mode uses `available_tokens ** alpha × mean_quality × multiplier`. Alpha ranges from 0 for equal base weights to 1 for proportional weights. The optional quality report supplies the mean score of retained rows and must cover the tokenized source files. Omitted factors default to 1. Use comparable scores across sources. In manual mode set `mode: manual` and use `weight` on each source in place of quality reports and multipliers.

The allocator caps each source at the floor of available tokens times max epochs (default 1), redistributes surplus, then assigns integer remainders deterministically. Inside a source it weights each prefix by token count. An impossible budget or partial global step fails. Plan and validate read manifest hashes, headers, index sizes, final token offsets and data sizes. They do not hash every token or detect semantic overlap across independent directories.

```bash
./corpus-kit mix plan --config blend.yaml --tokenize --out plan
./corpus-kit mix validate --config blend.yaml --plan plan/training-plan.json
```

`training-plan.json` contains target counts, expected source epochs, absolute prefixes, seed and argument vector. `megatron.args` is the shell-quoted preview. The plan uses a training-only split. Integer token targets serve as relative weights for the data loader. Packing, sampling and restart behavior can change actual exposure. Very large prefix lists can exceed the OS argument limit. Consolidate shards before planning in that case.

## 4. Render for Slurm

```bash
./corpus-kit mix render --plan plan/training-plan.json --backend slurm \
  --nodes 2 --gpus 8 --cpus 32 --time 08:00:00 --out job \
  -- /shared/train-on-node.sh --your-model-option value
bash -n job/job.sbatch
```

Run the command from a shared filesystem with stable absolute paths. Provide an executable that accepts Megatron options. The launcher appends sequence length, global batch size, training iterations, seed, split and weighted data paths. Supply the remaining arguments in your wrapper. For example, a multi-GPU wrapper can run

```bash
#!/usr/bin/env bash
set -euo pipefail
exec torchrun --nnodes="$NNODES" --node-rank="$NODE_RANK" \
  --nproc-per-node="$GPUS_PER_NODE" --master-addr="$MASTER_ADDR" \
  --master-port="$MASTER_PORT" /shared/Megatron-LM/pretrain_gpt.py "$@"
```

Inspect the files before submitting with `sbatch job/job.sbatch`. The generated [Slurm job](https://slurm.schedmd.com/sbatch.html) runs one wrapper per node via srun. Set partition, account, optional port override and site requirements at submission. The wrapper owns model configuration and checkpointing.

For another scheduler, use the same `training-plan.json`, `job.json` and `launch.sh`. Replace the outer dispatcher, provide the five distributed variables above and run launch.sh once per node. `--backend local` writes only the portable files. No command submits work automatically.

## 5. Audit exposure

Have the trainer aggregate consumed tokens across data-parallel workers once per committed global step. Do not sum duplicated model-parallel ranks. Record consecutive steps starting at 1 as JSONL, for example `{"step":1,"tokens":{"web":49152,"math":16384}}`.

```bash
./corpus-kit mix track --plan plan/training-plan.json --log committed.jsonl
```

The report compares actual source token counts with planned amounts and flags exceeded exposure caps. It measures source-level epochs. Per-document repetition, model memory and factual retention require separate instrumentation.

## Compare training runs

Add optional metrics and aggregate canary counts to the committed step log.
See [TensorBoard export](experiments.md) for a four-step example and a
comparison at equal token budgets.

## Partition region counts across workers

From source, build `tierdata-rs` with `cargo build --release --locked --manifest-path tierdata-rs/Cargo.toml` and use `./scripts/corpus-kit` in the commands below.

Use the v0.7.0 or later archive or build both Rust binaries from the same checkout. The optional `mix index` path
keeps the existing Python text normalization, offsets and fastText scoring.
It replaces the SQLite counts with Rust external sorting and replaces the
SQLite seen set with one memory-mapped bit per repeated key.

```bash
./corpus-kit mix index --input raw --out index --span-words 8 --min-chars 80 \
    --partitions 16 --memory-mib 128
./corpus-kit mix annotate --input raw --index index --out attrs
./corpus-kit mix build --input raw --attributes attrs --out curated \
    --paragraph remove --span tag
```

For multiple workers, run the index command with `--stage map --workers N --rank R`
for ranks 0 through N−1 on a shared filesystem. After all maps finish, repeat
with `--stage reduce`. Use the same Python minor version, immutable input,
file ordering and region options everywhere. Run one process per rank. Rerun
a failed rank with the same settings. A task becomes visible only after its
directory is renamed. Annotation verifies the completed index. Apply policy
once in shard order to keep the first surviving occurrence reproducible.

The map pack uses 33 bytes per occurrence including unique keys. Sliding
windows can easily produce more temporary storage than the input. Allow
extra space for sort runs (41 bytes per distinct key per chunk) and merge
passes. `--memory-mib` sets the sort buffer per reducer and caps its Bloom
array separately. Worker RSS also includes interpreter, Arrow and I/O buffers.
Bloom positives always go through a full key lookup. Each index retains one
sorted table per partition. Use a fresh index directory after changing inputs.

## Reuse classifications and existing clusters

Choose one routing method on the same rows used to compute the labels.

```bash
./corpus-kit mix route --input curated/data --column topic --out routed
./corpus-kit mix route --input curated/data --model classifier/model.bin --out classified
./corpus-kit mix route --input raw --column cluster --pairs labels.jsonl --out clustered
```

The model route uses the top fastText class. The column route accepts a
string or integer label. With external labels, each JSONL entry maps one
input to an ordered list of Parquet sidecars, for example

```json
{"input":"/data/a.parquet","labels":["/labels/a-0.parquet","/labels/a-1.parquet"]}
```

Each label file needs `row` and the requested column. The combined rows
must count from zero without gaps for each input. Verify file identity
separately. A same-length substitution cannot be detected from offsets.
Route uniform schemas. Use low-cardinality class labels, never unique
document IDs. The default topic limit is 4096.

`routing.json` records counts and file digests. Copy the `sources` mapping
from `sources.json` into a blend config in the same directory and add the
tokenizer, sequence length, global batch size and target tokens as above.
Each source has its own Parquet and token directories.

To apply a previously measured mixture, use `mode: manual` and
`weights_file: weights.json` without inline weights. Supply exactly the
same source names as the blend config. For example

```json
{"mode":"manual","sources":{"topic_0":{"weight":0.75},"topic_1":{"weight":0.25}}}
```

The planner records the weights file digest, enforces epoch caps and
redistributes excess budget. Review the allocated fractions before training.
