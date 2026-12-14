# Corpus Kit

CPU tools for preparing LLM pretraining data, from raw web text to Megatron indexed datasets.

**Decide which documents are duplicates once.** Then rerun export with a different evaluation set, exclusion list or sequence policy. The original Parquet files stay intact, and each removal has a reason you can inspect.

## Try it on five documents

Use Linux with stable Rust, Python 3.12 and xxHash 0.8+ (`libxxhash0` on Ubuntu). From the repository root, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install pyarrow numpy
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
| Clean English or Korean web text | [`tierdata-rs l1`](docs/reference.md#l1) | Cleaned shards and per-rule counters |
| Find exact and near duplicates across sources | [`tierdata-rs dedup`](tierdata-rs/docs/dedup.md) | Per-row keep flags and cluster IDs |
| Check overlap with local evaluations | [`tierdata-rs decontam`](docs/reference.md#v6-and-signature-experiments) | Reusable index or standalone flags |
| Apply filters while writing Parquet | [`tierdata-rs export`](docs/reference.md#filtered-export) | Domain shards, removal audit and counts |
| Tokenize for Megatron | [`python/pt_tokenize.py`](docs/tokenization.md) | Indexed `.bin` and `.idx` files and manifests |

The stages work independently. For example, use `export --input` to filter an existing Parquet release. Paired export requires a [normalized pool and matching decisions](docs/reference.md#filtered-export). L1 preserves the original input columns, so map your source schema before paired export.

## Run on your data

- Start with a small shard. Compare [deduplication profiles](docs/reference.md#marin-profile-and-input-filters) and inspect candidate pairs before choosing thresholds. MinHash can miss pairs, and Bloom filters can produce false positives.
- Record which evaluation files were available. The [catalog](python/marin_evals.json) and [manifest](python/marin_manifest.jsonl) describe coverage. They contain no benchmark questions. Supply local files for the sets you want to check.
- For larger runs, [share a run directory across workers](docs/reference.md#several-hosts). Resume with the same inputs and options. Use a new output directory when changing filters.
- For tokenization, see the [Python driver](python/README.md) and [Rust worker](pt-tok/README.md). The [byte comparison test](tests/test_byte_identical.py) checks token IDs and indexed files against a Python reference.

## Verify

With the build and Python environment above, run `bash scripts/verify_curation.sh`. It runs the Rust unit tests, the five-document example, export and Marin integration tests, and [multi-worker deduplication checks](tests/test_tierdata_dedup.sh). The fixtures require no external datasets. Install `datasketch` for optional MinHash reference comparisons.

## Related work

- [ChenghaoMou/text-dedup](https://github.com/ChenghaoMou/text-dedup) presents deduplication algorithms as distinct choices. The [operator guide](tierdata-rs/docs/dedup.md) explains how candidate generation and verification interact here.
- [Marin generative-curation](https://github.com/marin-community/generative-curation) links experiments to reproducible checks. The local example above follows that approach for rule-based curation.
- [OpenBMB UltraData](https://huggingface.co/collections/openbmb/ultradata) organizes data by domain. Corpus Kit keeps domain and source counts visible through export.
- [NVIDIA NeMo Curator](https://github.com/NVIDIA-NeMo/Curator) documents stage-based curation workflows. Corpus Kit runs its text stages on CPUs and coordinates workers through a shared filesystem.

## License

[Apache-2.0](LICENSE). See [NOTICE](NOTICE) for upstream algorithms, adapted code and third-party licenses. Data and tokenizers retain their own terms.
