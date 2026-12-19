# Run curation from YAML

Use Python 3.11 or newer with PyYAML 6 and PyArrow 14 or newer on the head.
Both packages are in `python/requirements-mix.txt`. The Rust binaries still run independently of Python.
From the checkout root, try the bundled 48-row sample.

```sh
cargo build --release --locked --manifest-path tierdata-rs/Cargo.toml
export PATH="$PWD/scripts:$PATH"
corpus-kit pipeline plan   --config examples/pipeline.yaml
corpus-kit pipeline run    --config examples/pipeline.yaml
corpus-kit pipeline status --config examples/pipeline.yaml
corpus-kit pipeline record --config examples/pipeline.yaml
cat examples/out/pipeline/record.yaml
```

The sample keeps 44 rows under `examples/out/pipeline/final/data/`. Inspect
`final/drops/` for the audit. In a Linux release use the packaged `./corpus-kit` launcher.

## Settings

All relative paths resolve from the YAML file containing them. Unknown keys are errors.
This example shows a normalized pool, an optional mix plan and an optional comparison.

```yaml
name: compare-marin
run_dir: runs/compare
hosts: auto
threads: auto
input:
  path: pool/
  id_col: id
  text_col: text
  source_col: bucket
  normalize: false
stages:
  dedup:
    profile: marin
    partitions: 2048
    exempt_col: bucket
    exempt_values: exempt.txt
  decontam:
    eval: evals/
    source_col: bucket
    source_map: bucket_to_key.tsv
    capacity: 210000000
  export:
    filters: [dedup, decontam]
    batch: 64
    seq_guard: tag
    drop_ids: blocked.txt
    out: final/
  mix:
    config: blend.yaml
    tokenize: false
reference:
  name: marin
  complete_json: ref/COMPLETE.json
  ids:
    decontam: ref/decon_ids.tsv.gz
```

- `name` labels the configuration. Give each run a dedicated `run_dir`. Start with empty run and export directories outside the input tree.
- `input.path` normally points to a [normalized pool](reference.md#filtered-export) containing only `part-*.parquet` shards, either directly or under `w*/`. Use the same layout for every shard.
  For simple Parquet directories set `normalize: true` to stage a copy under `run_dir/pool`.
  A single file or custom `id_col` or `text_col` (defaults `id`, `text`) also enables this adapter.
  It aliases the two columns, preserves existing metadata and fills missing
  `lang`, `source_id`, `bucket`, `split`, `chars`, `est_tokens` with `und`, `pool`, `pool`, `train`, character length and zero respectively.
  Supply real estimates for token accounting. IDs must be nonempty.
- `stages.dedup` takes a [profile](profiles.md) (`default`, `marin`, `v6`, default `default`) and `partitions` (default 256).
  Set both `exempt_col` and `exempt_values` to exempt matching values from fuzzy removal. The file has one value per line.
- `stages.decontam.eval` is a local JSONL or Parquet evaluation file or directory with a text field.
  Set `capacity` to the expected number of Bloom features (default 50000000).
  `source_col` overrides `input.source_col`. By default the builder uses `bucket` if present.
  Use `none` to group all documents together.
- `source_map` corresponds to `tierdata-rs decontam build --source-map TSV`.
  Write one raw value, a tab and its DF group key per line, without a header. Raw values must be unique.
  Mapping happens before sampling and counting documents. The index stores the map in `df.json` so scan and export reuse it.
  Unmapped rows contribute to `index.json`'s `unmapped_rows` and retain the normal grouping
  (first two slash components of `bucket`, full value for other columns). Omit the option for the original format.
- `stages.export.out` receives the filtered pool. The required stages run in order.
  `filters` defaults to and accepts `[dedup, decontam]`. `batch` sets files per task (default 64 on every worker).
  `seq_guard` accepts `tag` (default), `drop` or quoted `"off"`. Optional `drop_ids` points to one ID per line or Parquet with an id column.
- Omit `stages.mix` to finish at export. Otherwise `config` names a [blend YAML](mixer.md).
  One worker runs `mix plan` into `run_dir/mix`. Set `tokenize: true` for `--tokenize` if the blend points at the exported Parquet and defines a tokenizer.
  The default uses existing token inventories. Tokenizer concurrency comes from the blend.

## Hosts and recovery

Use `hosts: [localhost]` for one machine. For several, set `hosts: [node-a, node-b]`
or `hosts: {hostfile: hosts.txt}`. Include the head. Each non-comment line such as
`node-a slots=8` starts one worker. Repeated lines start separate workers.
The default `auto` checks `/horovod/generated/hostfile`, then expands
`SLURM_JOB_NODELIST` with `scontrol show hostnames`, then falls back to localhost.
The head compares addresses from `getent hosts` with `hostname -I` and loopback addresses.
Unresolved hosts are reported and skipped. At least one host must resolve.

Use a shared filesystem supporting locks and atomic renames. Mount the run, inputs, outputs,
Python interpreter and kit at identical absolute paths. Enable noninteractive SSH with known host keys.
Run the command once on the head. `plan` prints every invocation without creating a run or connecting over SSH.
The supervisor substitutes `{threads}` on each host. Set `threads` to a positive integer per worker or
leave it at `auto` for the smaller of CPU affinity and the cgroup v2 cpu.max quota, minus four, minimum one.

The first local worker (otherwise the first listed worker) plans dedup. Every worker registers in
`run_dir/dedup/workers` with its memory limit (the smaller of MemTotal and cgroup memory.max), and the alive worker
with the most memory runs the single-task stages cluster and simmerge; if it dies, the next largest takes over.
Dedup and decontamination run at the same time: decontamination reads only the pool, so each host starts the index
build and then the scan next to its dedup worker at idle priority (`--background`: SCHED_IDLE, nice 19), where they
take only the CPU dedup leaves free (stage barriers, single-task stages, I/O waits). When the cgroup CPU quota is
smaller than the CPUs a worker may use, every job of the host keeps to the first quota-many CPUs, so idle work
cannot spend quota that dedup needs. All workers share the dedup, index build, scan and export queues. The index
build splits into claim-queue stages under `run_dir/index.work` (Bloom, per-chunk source row counts, per-chunk DF
samples, one merge) and writes the same bytes as a one-host build; a worker can join or die at any point.
Export starts when both are done. Workers run without core files.
The head waits at each step. Failure or SIGTERM requests a stop through the shared attempt directory.
Workers signal their process groups and allow 30 seconds to exit.
`status` shows attempts, latest worker log lines, dedup queue progress and completed scan files and export batches.

Rerun the same command to resume. Keep inputs and referenced files immutable.
The head checks the resolved YAML settings, skips completed stages and reuses published plans, indexes and tasks.
A hard crash may leave claims until the worker's stale timeout.
For a changed configuration use a fresh directory or `run --force-new` to rename the previous run
and its separate export directory with a `.previous-<timestamp>` suffix before starting again.

## Read the record and compare with Marin

The head atomically replaces `record.yaml` after each stage. `record` regenerates it from completed work.
Each stage has Unix `start` and `end`, elapsed `wall_seconds`, worker count `hosts_used`,
`threads_per_host` keyed by host and worker slot, and summed child user plus system `cpu_seconds`.
Times include recorded retries. Wall time includes pauses between attempts.
Divide input rows by wall seconds to compare throughput. The mix plan preserves the row count.

`rows_in`, `removed` and `rows_out` follow filter order. Exact counts removed rows with an exact copy,
fuzzy counts remaining duplicate removals, and other includes blank drops and additional export filters.
Decontamination scans the full pool. `flagged_rows` counts all hits and `distinct_ids` counts unique flagged IDs.
The pipeline requests `decontam scan --row-col row` to join flags to keep decisions by file and zero-based row.
Only flags on dedup survivors count as removals. Export counters cross-check this accounting.
`totals` combines input rows, exclusive removals, surviving rows, elapsed seconds and CPU hours.

For a comparison, set `reference.complete_json` to the Marin masks summary for the same input.
`reference.name` is an optional label. Supply numeric `input_rows`, `surviving_rows` and
`reason_counts` keyed by decimal mask. A mask of 5 contributes to both decontamination (bit 1)
and exact (bit 4). Fuzzy uses bit 2. Excluded counts input minus survivors once.
`compare` shows `ours`, `reference` and `difference` (ours minus reference).
Our exact and fuzzy counts use the dedup attribution above. Our `decon_any` includes all scan hits.
A partial record covers only finished stages. The mask summary supplies counts, so compare timing with the original run logs.

Optional `reference.ids` accepts `dedup`, `decontam` and `export` lists (first TSV column, no header, plain or gzip).
These compare all dedup removals, all scan flags and the full export drop audit respectively.
`compare.ids` reports distinct `both`, `ours_only` and `reference_only` counts.
Allow temporary disk space in the run directory for SQLite ID sets.
