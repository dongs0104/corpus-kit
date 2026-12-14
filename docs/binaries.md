# Corpus Kit for Linux x86_64

[Try FineWeb end to end](fineweb.md) with a small sample, a duplicate control and Parquet export.

The archive includes two Rust executables, a Bash launcher, a shared-filesystem worker launcher and a synthetic Parquet sample. Use a modern glibc Linux distribution with Bash, coreutils and xxHash 0.8+ (`libxxhash.so.0`, Ubuntu package `libxxhash0`). The binaries require no Python packages. SIMD kernels select supported instructions at runtime.

Download both files from the [same release](https://github.com/dongs0104/corpus-kit/releases). From their directory, run

```bash
sha256sum -c SHA256SUMS
tar xzf corpus-kit-linux-x86_64.tar.gz
cd corpus-kit-linux-x86_64
./corpus-kit --version
./corpus-kit dedup all --sources "demo=$PWD/sample.parquet" --run runs/demo --threads 2 --partitions 4
cat runs/demo/summary.json
```

Keep the directory together. You can put the extracted directory on PATH.
`corpus-kit clean` runs `tierdata-rs l1`. The commands `dedup`, `decontam` and `export` pass their arguments to the corresponding [Rust commands](https://github.com/dongs0104/corpus-kit/blob/main/docs/reference.md).

## Export results

See `EXPERIMENTS.md` for TensorBoard and evaluation JSON. Install `tensorboard` in your Python environment to use `./corpus-kit experiments export`. Canary insertion and scoring are handled by the training pipeline.

For standalone Parquet filtering, run `./corpus-kit export --help` and see the [paired export guide](https://github.com/dongs0104/corpus-kit/blob/main/docs/reference.md#export-arbitrary-parquet-columns).

## Optional mixer

Version 0.7 adds partitioned region counts (`mix index`), existing topic labels and fastText routing (`mix route`), and external weights for `mix plan`. See `MIXER.md` for examples.

See [the mixer guide](https://github.com/dongs0104/corpus-kit/blob/main/docs/mixer.md) or `MIXER.md` in the archive for fastText, automatic blends and Slurm.

## Tokenize a directory and plan a blend

The launcher coordinates the included pt-tok binary with Python 3.11+. The [mixer guide](https://github.com/dongs0104/corpus-kit/blob/main/docs/mixer.md) shows how to automate this step across multiple sources.

```bash
./corpus-kit tokenizer --input sample.parquet --out runs/tokens \
  --tokenizer /data/tokenizer.json --eod '<|endoftext|>' --threads 4
```

## Tokenize without Python

Provide a local tokenizer and its end-of-document token. The packaged worker uses Hugging Face tokenizers. The optional gigatoken feature is available in source builds.

```bash
echo '{"src":"sample.parquet","lo":0,"hi":0,"rg":false,"prefix":"runs/tokens","tmp":"runs/.tokens.tmp"}' |
  ./corpus-kit tokenize --tokenizer /data/tokenizer.json --eod '<|endoftext|>'
```

Inspect each JSON result for an error. See the [task protocol](https://github.com/dongs0104/corpus-kit/blob/main/pt-tok/README.md#task-protocol) for splitting larger inputs.

## Shared filesystem

Use trusted hosts with passwordless SSH and identical absolute paths for the extracted directory, inputs and run directory. All workers must see atomic create and rename operations. Use one hostname per line in the hostfile. Run from the launching host.

```bash
R=/shared/runs/example
./corpus-kit dedup plan --run "$R" --sources "web=/shared/web/" --profile v6
./corpus-kit multinode check --run "$R" --hostfile hosts
./corpus-kit multinode start --run "$R" --hostfile hosts --threads 8
./corpus-kit multinode status --run "$R" --hostfile hosts
```

The check exchanges temporary files and compares binary hashes on each distinct host. It cannot prove atomicity, reliable clocks or visibility of every input. Start repeats this check. Check the stage counts and final summary before consuming outputs. If the host assigned to cluster and simmerge fails, restart with an available `--single-host` in the hostfile. Use `multinode stop` with the original run directory and hostfile to request a clean stop. Resume from the same plan.
