# Coverage and verification

This review covers the Linux workers and the optional mixer. The comparisons below are based on source inspection. They are not cross-project performance measurements or claims of identical results.

| Reference and evidence | Corpus Kit implementation | Limits |
| --- | --- | --- |
| [text-dedup MinHash](https://github.com/ChenghaoMou/text-dedup/blob/7538f3ec6a28e72a86de5978e58655175b46a11e/src/text_dedup/minhash.py) maps signatures in processes and clusters band collisions with Polars. Its [algorithm modules](https://github.com/ChenghaoMou/text-dedup/tree/7538f3ec6a28e72a86de5978e58655175b46a11e/src/text_dedup) include SimHash and suffix arrays. | [Rust dedup](../tierdata-rs/src/dedup.rs) partitions band records, verifies candidates and emits per-row decisions. Exact and near matches can span input sources. | No SimHash, suffix-array substring removal or import of text-dedup configuration. Our Bloom filter checks evaluation overlap. |
| [Marin generative-curation CLI](https://github.com/marin-community/generative-curation/blob/fb59f07a469bbaa86e3dd2e2fd7f9db27cfe2556/src/generative_curation/cli.py) supports offline verification and reports for selected artifacts. | [Local checks](../scripts/verify_curation.sh) replay synthetic inputs and [reconcile export counts](../scripts/check_export.py). The Marin profile separately adapts [Marin datakit](https://github.com/marin-community/marin). | No generative rewriting, model training, paper reproduction or guarantee of identical decisions to every Marin version. |
| [OpenBMB UltraData](https://huggingface.co/collections/openbmb/ultradata) separates domain datasets and classifiers. | [L1 rules](../tierdata-rs/src/ops.rs) cover English and Korean web cleaning. [Export](../tierdata-rs/src/export.rs) tracks source and domain counts and tags sequence-like content. | The mixer trains or loads fastText models. Pretrained domain weights, generators and repository-aware code parsing are separate. |
| [NeMo fuzzy workflow](https://github.com/NVIDIA-NeMo/Curator/blob/3dbe029b0dc08ce43cd3a72ed0780dc8af9f3226/nemo_curator/stages/deduplication/fuzzy/workflow.py) separates MinHash, LSH, edge construction and connected components. [Slurm deployment](https://github.com/NVIDIA-NeMo/Curator/blob/3dbe029b0dc08ce43cd3a72ed0780dc8af9f3226/fern/versions/main/pages/admin/deployment/slurm/multi-node-ray.mdx) bootstraps Ray across allocated nodes. | [Dedup workers](../tierdata-rs/scripts/dedup_multinode.sh) coordinate through a shared filesystem. [Tokenization](../python/pt_tokenize_ray.py) can pin actors to live Ray nodes. | Slurm script rendering only. No managed submission, GPU graph execution, embedding-based semantic deduplication or multimodal pipeline. |
| [Dolma deduper](https://github.com/allenai/dolma/blob/669f534823b08d266a8fff01f8a1c916a5a56576/src/deduper.rs) records document or paragraph attributes. Its [mixer](https://github.com/allenai/dolma/blob/669f534823b08d266a8fff01f8a1c916a5a56576/docs/mixer.md) merges attributes, filters records and replaces marked spans. | Corpus Kit separates decisions from Parquet export. The [FineWeb guide](fineweb.md#4-write-and-check-the-text) checks ID alignment before export. | The [mixer](mixer.md) uses its own exact-hash counts, span edits and Parquet attributes. It does not import Dolma streams. |

## What scales across hosts

| Stage | Coordination | Failure and restart |
| --- | --- | --- |
| L1, dedup map and partitioned stages | File claims with heartbeat and ownership checks. Workers share absolute input and run paths. | Stale claims can be reclaimed. Repeating a completed task can waste work. Use immutable inputs. |
| Dedup cluster and simmerge | The launcher chooses one worker, by default on the host with most RAM. | Single-host memory and availability limits apply. Restart the designated worker if it fails. |
| Evaluation index and scan | Build the global index once. Multiple scan workers may use the same index and output queue. | Never build concurrently into the same index directory. Finish index publication before scanning. |
| Export | Launch the same export command on each host with the same batch size and output. Per-batch markers record completion. | Incomplete batches can be retried. Use a fresh output for different inputs or filter settings. |
| Region index | Static ranks split input files and Rust reduction partitions on a shared filesystem. | Resume by rank. Annotation and first-survivor editing remain ordered. |
| Tokenization | Static shards or a Python Ray driver with node affinity. | Previously finished tasks are skipped on a new run. The driver is a coordination point. Do not assume live replacement of failed actors. |

## Verification boundaries

- [Dedup tests](../tests/test_tierdata_dedup.sh) compare a single process with two workers and a three-worker localhost launch, validate the single cluster task and reject an absent single-stage host. Optional datasketch checks compare multiple signature widths.
- [Export tests](../tests/test_export.py) cover filter order, stale claims, interrupted batches, shared workers and row alignment. [Marin tests](../tests/test_marin.py) cover profile behavior, evaluation metadata and decontamination.
- With Ray installed and `PT_TOK_BIN` pointing to the Rust worker, run `python tests/test_two_ray_nodes.py`. This starts two logical nodes on one host and checks file identity and resume. It does not exercise separate physical machines.
- Before a deployment, run [the shared-directory check](binaries.md#shared-filesystem). Compare a small multi-host run with a single-host baseline using `tierdata-rs/scripts/dedup_compare.py`. Inspect `stages.jsonl` for distinct hostnames. Test worker loss on disposable data. Shared filesystem behavior, network partitions and physical node failure remain deployment-specific.

## Inspect participation and recovery

Run the following from the checkout with the shared run directory mounted. The report uses only the Python standard library.

```bash
python3 scripts/worker_report.py /shared/runs/example
python3 scripts/worker_report.py /shared/runs/example --json --min-hosts 2
```

The second command exits with status 1 if fewer than two distinct hostnames reported completed work. An idle process does not count. Container hostnames may differ even on one physical server. These are historical attempts, including retries, and worker seconds can overlap. For live claims use `tierdata-rs dedup status --run /shared/runs/example`.

The [recovery check](../tests/test_worker_recovery.py) terminates its own temporary worker while it holds a map claim. It waits for stale-claim recovery, runs the remaining stages and compares the outputs with a clean run. It uses a short timeout on a local filesystem. Production timeouts must allow for heartbeat delays.

The Ray driver reports the scheduled node ID, host, completed and failed tasks, tokens and timing for each actor. The two-node test requires both distinct node IDs to complete work and compares every output with the single-node baseline. An actor must report its tokenizer engine before receiving work.
