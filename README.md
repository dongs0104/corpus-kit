# Corpus Kit

CPU tools for preparing LLM pretraining data, from raw web text to Megatron indexed datasets.

**Decide which documents are duplicates once.** Then rerun export with a different evaluation set, exclusion list or sequence policy. The original Parquet files stay intact, and each removal has a reason you can inspect.

## Build a training plan

[Run the mixer demo](docs/mixer.md) to train a fastText scorer, detect repeated paragraphs and spans, and build a capped blend from measured token counts. Export Megatron arguments and a portable launcher for local use or Slurm. The demo uses synthetic data and submits no jobs.

[Partition repeated regions and route existing topic labels](docs/mixer.md#partition-region-counts-across-workers) with the v0.7.0 mixer in the Linux archive or a source checkout.

[Compare training runs in TensorBoard](docs/experiments.md) with `corpus-kit experiments export` from the Linux archive or a source checkout. Export actual mixture fractions, losses and aggregate canary scores alongside a final evaluation JSON file.

With the Linux archive and a [blend YAML](docs/mixer.md#3-tokenize-and-allocate), run

```bash
./corpus-kit mix plan --config blend.yaml --tokenize --out plan
```

This runs the bundled Rust worker on configured Parquet sources and reads the resulting MMIDIDX counts. Use `./corpus-kit tokenizer --help` for a standalone run.

## Start with FineWeb

[Follow the FineWeb walkthrough](docs/fineweb.md) to download a small public sample, find duplicates and export the kept text. The walkthrough also tests a deliberate second copy and shows how to move to a shared filesystem.

**[Compare default, Marin and V6](docs/profiles.md)** before choosing a profile. Run `./corpus-kit dedup --help` for a summary or `./corpus-kit profiles` for the offline guide. Try `python compare_profiles.py --worker ./tierdata-rs` from the archive with PyArrow.

Already have FineWeb Parquet and the [Linux binaries](#download)? From the extracted directory, replace the input path and run

```bash
./corpus-kit dedup all --sources 'fineweb=/data/fineweb/*.parquet' \
  --run runs/fineweb --profile marin --id-col id --threads 8
./corpus-kit dedup status --run runs/fineweb
```

Read `runs/fineweb/summary.json` for counts and `runs/fineweb/out/fineweb/` for per-row decisions. For **training-ready Parquet**, follow the [pool preparation step](docs/fineweb.md#2-prepare-the-input) before running dedup.

## Download

[Linux x86_64 release](https://github.com/dongs0104/corpus-kit/releases/latest) · [Binary quick start](docs/binaries.md) · [Multi-node operation and coverage](docs/coverage.md)

Download the archive and `SHA256SUMS` to the same directory. On Linux with Bash and `libxxhash.so.0`, run

```bash
sha256sum -c SHA256SUMS
tar xzf corpus-kit-linux-x86_64.tar.gz
cd corpus-kit-linux-x86_64
./corpus-kit dedup all --sources "demo=$PWD/sample.parquet" --run runs/demo --threads 2 --partitions 4
```

The two compiled workers run without Python or Rust. The optional mixer uses Python 3.11+. The launcher includes `clean`, `dedup`, `decontam`, `export`, `tokenizer`, `tokenize`, `multinode`, `mix` and `experiments`.

## Try the Python example from source

Use Linux with stable Rust, Python 3.12 and xxHash 0.8+ (`libxxhash0` on Ubuntu). From the repository root, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install pyarrow
cargo build --release --locked --manifest-path tierdata-rs/Cargo.toml
python examples/curate.py runs/demo
python scripts/check_export.py runs/demo/final
```

The [example](examples/curate.py) generates a tiny corpus and an evaluation question locally. It checks that **two of five rows survive**. One copy of a library announcement stays, a sequence gets tagged, and three rows are removed.

| Removed ID | Recorded reason | What happened |
| --- | --- | --- |
| `b` | `dedup` | An earlier row contains the same announcement. |
| `exam` | `decontam` | The text matches the evaluation question. |
| `withdrawn` | `drop_ids` | Its ID is on the exclusion list. |

Inspect `runs/demo/final/data/web/` for the kept rows, `drops/` under the same output root for the audit, and `_done/` for batch counts. Give the example a fresh directory on each run.

## Choose your stages

| Goal | Entry point | Result |
| --- | --- | --- |
| Run curation from YAML and compare with Marin | [`corpus-kit pipeline`](docs/pipeline.md) | Filtered shards and a per-stage YAML record |
| Clean English or Korean web text | [`tierdata-rs l1`](docs/reference.md#l1) | Cleaned shards and per-rule counters |
| Find exact and near duplicates across sources | [`tierdata-rs dedup`](tierdata-rs/docs/dedup.md) | Per-row keep flags and cluster IDs |
| Check overlap with local evaluations | [`tierdata-rs decontam`](docs/reference.md#v6-and-signature-experiments) | Reusable index or standalone flags |
| Apply filters while writing Parquet | [`tierdata-rs export`](docs/reference.md#filtered-export) | Domain shards, removal audit and counts |
| Tokenize for Megatron | [`python/pt_tokenize.py`](docs/tokenization.md) | Indexed `.bin` and `.idx` files and manifests |

The stages work independently. For example, use `export --input` to filter an existing Parquet release. For arbitrary schemas use [explicit Parquet decision pairs](docs/reference.md#export-arbitrary-parquet-columns). The filtered pool path uses a [normalized schema](docs/reference.md#filtered-export).

## Run on your data

- Start with a small shard. Compare [deduplication profiles](docs/reference.md#marin-profile-and-input-filters) and inspect candidate pairs before choosing thresholds. MinHash can miss pairs, and Bloom filters can produce false positives.
- Record which evaluation files were available. The [catalog](python/marin_evals.json) and [manifest](python/marin_manifest.jsonl) describe coverage. They contain no benchmark questions. Supply local files for the sets you want to check.
- For larger runs, [share a run directory across workers](docs/reference.md#several-hosts). Resume with the same inputs and options. Use a new output directory when changing filters.
- For tokenization, see the [Python driver](python/README.md) and [Rust worker](pt-tok/README.md). The [byte comparison test](tests/test_byte_identical.py) checks token IDs and indexed files against a Python reference.

For live progress use `corpus-kit multinode status`. The [worker report](docs/coverage.md#inspect-participation-and-recovery) shows completed tasks, failures and peak memory by host and stage.

## Verify

The Python example uses PyArrow for Parquet I/O. The full suite also uses NumPy for reference calculations. Install it with `python -m pip install numpy`, then run `bash scripts/verify_curation.sh`. It runs the Rust unit tests, the five-document example, export and Marin integration tests, and [multi-worker deduplication checks](tests/test_tierdata_dedup.sh). The fixtures require no external datasets. Install `datasketch` for optional MinHash reference comparisons.

## Related work

- [ChenghaoMou/text-dedup](https://github.com/ChenghaoMou/text-dedup) presents deduplication algorithms as distinct choices. The [operator guide](tierdata-rs/docs/dedup.md) explains how candidate generation and verification interact here.
- [Marin generative-curation](https://github.com/marin-community/generative-curation) links experiments to reproducible checks. The local example above follows that approach for rule-based curation.
- [OpenBMB UltraData](https://huggingface.co/collections/openbmb/ultradata) organizes data by domain. Corpus Kit keeps domain and source counts visible through export.
- [NVIDIA NeMo Curator](https://github.com/NVIDIA-NeMo/Curator) documents stage-based curation workflows. Corpus Kit runs its text stages on CPUs and coordinates workers through a shared filesystem.

## License

[Apache-2.0](LICENSE). See [NOTICE](NOTICE) for upstream algorithms, adapted code and third-party licenses. Data and tokenizers retain their own terms.
