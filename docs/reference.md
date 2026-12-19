# Curation reference

[Choose a profile](profiles.md) by comparing exact keys, candidate windows, thresholds, source priority and the IDs removed from an 11-row fixture.

Run these commands from the checkout root with the Rust binary on your PATH.

## Worker scheduling

The L1 and dedup workers share a filesystem queue. Every task is claimed by creating a
`claims/<task>.claim` file with `O_CREAT|O_EXCL`, the owner refreshes its mtime every `--heartbeat-sec` (30 s), a claim
that has not moved for `--stale-sec` (600 s) is taken over, and outputs are written to temporary files and renamed into
place after checking that the claim is still owned. So any number of processes on any number of hosts can join a run
by starting the same command, a crashed worker's tasks are picked up again, and a rerun skips what is done.
`--shard i/N` (static split), `--max-tasks M` and `--no-wait` limit what one worker takes; `--slots S` tasks run at once
in one process over a `--threads` rayon pool. Progress goes to stdout and `logs/<host>.log`.

### l1

```bash
tierdata-rs l1 --src <dir|glob> --out-dir <dataset dir> --config l1 --lang ko|en [--text-col text] [--threads 16]
    [--rg-per-task K] [--limit-rows N] [--limit-files N] [--shard i/N] [--slots S] ...
tierdata-rs merge-stats --out-dir <dataset dir> --config l1     # after --rg-per-task: one stats file per input
```

Each input parquet file goes through this pipeline (in order; a filter drops the document, a mapper rewrites the text):

| op | kind | rule |
|---|---|---|
| `ud_nobreakspace` | mapper | remove invisible / control characters, turn non-breaking spaces into spaces |
| `ud_clean_invisible_chars` | mapper | remove private-use characters (U+E000-U+F8FF) |
| `ud_en_short_article_without_punctuation_filter` (en) / `ko_short_without_punctuation` (ko) | filter | drop documents of at most 200 characters without `.` `,` (ko also `?` `!` `。` `，`) |
| `ud_remove_en_navigation_bar_mapper`, `ud_remove_en_page_button_mapper`, `ud_remove_en_page_small_button_mapper` | mapper | remove navigation bar, pager and button phrases ("Page 1 of 3", "Back to Top", "Click here", ...) line by line |
| `fw_c4_lines` | both | C4 rules: drop documents containing "lorem ipsum"; remove lines of at most 120 characters that mention javascript / cookie policies (plus Korean equivalents for `ko`) |
| `ud_remove_break_line` | mapper | collapse 3+ consecutive line breaks into one empty line |
| `fw_quality` | filter | FineWeb quality filter: drop if <= 12% of lines end in terminal punctuation (`ko` also accepts lines ending in 다/요/죠/까/음/함/됨/임), >= 10% of characters are in duplicated lines, or >= 67% of lines are short (<= 30 characters; <= 15 for `ko`) |
| `ko_hangul_share` (ko only) | filter | drop if less than 30% of the letters are Hangul |
| `ud_content_length_filter` | filter | keep 80 to 1,000,000 characters |

Output, per input file `i` of `n` (sorted input order): `<out-dir>/data/<config>/train-{i:05}-of-{n:05}.parquet` with
the same columns and schema metadata as the input, only the text column rewritten (string) and dropped rows removed,
zstd, one row group per 4096 input rows (the batch boundaries of pyarrow's `iter_batches`); and `<out-dir>/provenance/.tierdata/<config>/{i:05}.json` with rows/characters in and
out, per-op `dropped`/`changed` counts and the `fw_quality` drop reasons. `--rg-per-task K` splits large files into
tasks of K row groups (`train-{i:05}-of-{n:05}.rg{k:04}.parquet`; `merge-stats` then merges their stats). The ops are a port of a
Python implementation (`ud_*` wrap operators of the UltraData-Math L1 cleaner, `fw_*` follow FineWeb, see NOTICE):
regexes and Unicode tables are extracted from Python (`tierdata-rs/scripts/gen_tables.py`, `tierdata-rs/src/pytables.rs`) so that `str.strip`,
`str.isalpha`, `\s`, `re.I` etc. behave exactly as in Python.

### dedup

How to run it on one or many hosts, the recommended options, and diagrams of the stages and of how a cluster is
decided: [tierdata-rs/docs/dedup.md](../tierdata-rs/docs/dedup.md).

```bash
tierdata-rs dedup plan --run <run dir> --sources "fineweb2=/data/fw2/*.parquet,hplt2=/data/hplt2/*.parquet,web:content=/data/web/,..." \
    [--partitions 256] [--rg-per-task K] [--min-sim 0.7] [--sig-bits 32|16|8] [--text-col text] [--out-dir D] [--limit-rows N] \
    [--profile marin|v6] [--decontam-index DIR] [--minhash perm|oph|superminhash] [--word-bands BxR] [--seq-guard on|off] [--max-chars N] [--id-col id] [--exact-key norm64|raw128|id] [--drop-blank] [--drop-ids FILE] [--shingle word5|char5|auto] [--digits zero|keep] [--char-hash fast|b2b] \
    [--word-hash fast|b2b] [--files-per-task K] [--lsh 14x8|16x7x2] [--min-sim-by ko=X,...] [--min-cont X] [--min-cont-by ...] [--rep-verify] [--text-cont X] [--text-cont-by ...]
tierdata-rs dedup plan --run <next batch> --append-to <earlier run> --sources "..." [--redecide]   # incremental batch
tierdata-rs dedup all --run <run dir> [--threads 48] [--slots S]      # on every host that should help
tierdata-rs dedup <stage> --run <run dir>                             # or one stage at a time
tierdata-rs dedup status --run <run dir>                              # tasks done / claimed / stale per stage
tierdata-rs dedup locate --run <run dir> --doc ID                     # global doc id -> source, file, row
bash tierdata-rs/scripts/dedup_multinode.sh start --run <run dir> --hostfile hosts.txt --bin /shared/tierdata-rs
```

Sources are listed in priority order (`name=glob` or `name:textcol=glob`; a directory is walked recursively for parquet
and JSON lines files). JSON lines inputs (`.jsonl`, `.json`, plain or `.gz` / `.zst`) are one map task per file, and the
plan reads each of them once to count its documents (non-empty lines); a field that is not a string is used as its
JSON text. Every
document gets a global doc id (source order, then sorted file order, then row order; 56 bits). Every stage claims its
tasks under `<run>/claims/<stage>/`, so workers on several hosts can share every stage, and each process holds at most
one task's worth of data per slot:

| stage | task | reads | writes | memory per task |
|---|---|---|---|---|
| **plan** | - | parquet footers | `plan.json`: files, row groups, rows, bytes, doc ids | the file list |
| **map** | input file or `--rg-per-task` row groups | the text column | `map/<t>.bin` (band records split into P partitions), `.sig`, `.meta` | the task's records and signatures |
| **bucket** | band partition q | part q of every `map/*.bin` | exact edges; MinHash buckets with >= 2 docs, routed to verify partition hash(smallest doc) | the partition's records (16 B each) |
| **need** | verify partition v | part v of every bucket output | unique buckets (identical buckets from several bands merged, with their count) and the sorted list of docs whose signatures v needs, indexed by map task | v's buckets |
| **gather** | map task t | t's slice of every need list; its own `.sig` (sequential, skipping 4 MiB blocks with no needed doc) | the requested signatures, split by verify partition | the requests and signatures of t |
| **verify** | verify partition v | v's signatures from every gather output | verified edges | v's signatures and buckets |
| **cluster** | one | all edges (twice) and exact-doc lists, `map/*.meta` | per doc with an edge: kept doc, cluster size, flags | about 33 bytes per doc with an edge + 2 bits per doc |
| **simgather** | map task t | `cluster/` slices, own `.sig` | (doc, kept doc, signature) to partition hash(kept doc) | t's docs with an edge |
| **sim** | partition | its part of every simgather output | similarity of each removed doc to its kept doc | the partition |
| **simmerge** | one | all sim outputs | `cluster/sim.f16`, the similarity histogram | 2 bytes per doc with an edge |
| **write** | input file | `cluster/` slices | `<out_dir>/<source>/<input file stem>.parquet` (default `<run>/out`), `_DONE` markers | one file's rows |
| **summary** | - | task statistics, keep masks, map lengths | `summary.json` | per-file lengths and a keep batch |

The result is the same as verifying every LSH bucket in one process: in each bucket (same band and key), the smallest
doc is the representative and gets an edge to each doc whose signature agrees on >= `min_eq` values; the docs that fail
form the next round with their own representative. Exact-hash buckets give edges without verification. Union-find
then joins all edges, and per cluster the document with the minimum of `(source priority, -characters, doc id)` is
kept (`cluster_id` = its doc id). The output does not depend on the number of partitions, workers or hosts.

- **Cluster** marks the docs that have any edge in a bitmap (rank = compact id; 50B docs = 6 GB of bitmap + rank),
  links compact ids with a lock-free compare-and-swap union-find on all threads (the root of a cluster is its smallest
  id), then sorts (root, doc) pairs to choose the kept doc and compute the statistics. Docs without an edge are
  singletons and never enter the arrays, and the per-doc outputs (`cluster/*.u64|u32|u8|f16`) cover only the docs with
  an edge. One process; run it on the host with the most memory.
- **Partitions** (`--partitions P`, up to 2^20): the bucket stage holds one partition of band records (about
  15 records x 16 bytes x docs / P), verify one partition of signatures. Every partitioned file has a header of
  P + 1 offsets, so a reader of one part does two small reads; a stage reads P x (map tasks) parts in total (open files
  are cached per process). Use large map tasks (whole files of 1-2 GB, or `--rg-per-task`) and P = docs / 10M or so.
- **Signature bits** (`--sig-bits`): the default map computes 32-bit MinHash values and band keys (so LSH candidates are the
  same); `.sig` files and the verification keep only the low b bits of each value (b-bit MinHash; 460 / 236 / 124 bytes
  per document with the exact hash and word count). Two values from documents with Jaccard similarity J agree with
  probability J + (1 - J) / 2^b, so for b < 32 the edge threshold is `min_eq = ceil(112 * (min_sim + (1 - min_sim) / 2^b))`
  and `max_sim_to_kept` is the corrected estimate `(f - 2^-b) / (1 - 2^-b)` of the agreeing fraction f, clipped to
  [0, 1]. 32 bits reproduces the earlier single-process verification exactly.
- `--map-from <run>` plans a new run over the same inputs that reuses another run's map stage (its `map/` is linked;
  `--sig-bits` may be lower than the stored bits). Use it to change `--min-sim` or `--sig-bits` without hashing again.
- `--max-chars N` (default 0 = off) builds words and shingles from the first N characters only; the exact hash and the
  length used by the keep rule still cover the whole text. Very long documents (books, PDFs, dumps) have saturated
  signatures that collide with many others; a cap such as 500,000 avoids the false clusters. Map counts the documents
  above the cap and above 500k characters per source (`summary.json`).
- `--id-col NAME` copies that input column (for example a content-hash `id`) into the keep files as the last column,
  so they join on it as well as on (file, row). Files without the column get none.
- Large clusters and buckets: a cluster is processed by the partition of its kept document, but clusters of 65,536 or
  more documents are spread over all sim partitions (the kept document's signature is sent to each). An LSH bucket is
  verified in one partition; its memory is its documents' signatures (460 bytes each at 32 bits), and verify reports
  the largest bucket per partition (`max_bucket_docs`). With `--rep-verify`, a cluster of more than 4,096 members
  (`TIERDATA_BIG_GROUP`) is re-decided on the large-cluster path: blocks in parallel, then the block representatives
  against each other with every comparison done in parallel before one ordered pass (see docs/dedup.md).
- `--files-per-task K` (default 1): a map task takes up to K consecutive whole files of one source (at most 2^26 - 1
  rows), read as one parallel loop over all their row groups. For pools of many small files; the outputs are the same
  for any K.

#### Script-aware shingles, text verification, LSH layout

The default shingling and keep rules use word 5-gram shingles with digit runs as "0", 14 bands of 8, one kept
document per union-find component. These options change what is compared and how a cluster is decided; recommended
for multilingual or CJK-heavy data:

```bash
tierdata-rs dedup all --run <run dir> --sources "..." --shingle auto --digits keep --lsh 16x7x2 \
    --min-sim 0.7 --min-cont 0.8 --text-cont 0.75 --max-chars 500000
```

- `--shingle auto`: each document is classed by its dominant script (other / Hangul / Han+Kana / Thai, Lao, Myanmar,
  Khmer). Documents of the last three classes get character 5-gram shingles (of the whitespace-collapsed lowercased
  text), the others word 5-grams. Word shingles split CJK text badly (a Chinese or Japanese page is one "word" per
  sentence). `--shingle char5` uses character shingles for every document. The class is stored in the top 2 bits of the
  word count field of `.sig`.
- `--digits keep`: digit runs are kept as they are. With the default ("0"), pages that differ only in numbers
  (filings, phone directories, listings, scores) look identical.
- `--char-hash fast` (default for a new run): a character 5-gram is its 5 code points packed into 105 bits and mixed
  by fmix64, instead of blake2b of its UTF-8 bytes.
  `--map-from` / `--append-to` keep the other run's hash.
- `--word-hash fast`: each word (digits as chosen by `--digits`) is hashed once (FNV-1a over its code points, then
  fmix64) and a word 5-gram is the 5 word hashes combined by multiply and fmix64, instead of blake2b of the joined
  bytes (which hashed every byte five times).
  Not the default, because `scripts/dedup_ref.py` reproduces the blake2b shingles; recommended for new runs.
- MinHash uses AVX-512 when the CPU has it (AVX2, then scalar otherwise; `TIERDATA_SIMD=avx2|scalar` caps it); the
  signatures are identical.
- `--lsh 16x7x2`: the same 112 MinHash values in 32 bands: 16 bands of 7 consecutive values and 16 bands of 7 values at
  stride 16. No extra hashing or signature bytes; 2.3x the band records. Probability that a pair becomes a candidate:

  | Jaccard | 0.6 | 0.65 | 0.7 | 0.75 | 0.8 |
  |---|---:|---:|---:|---:|---:|
  | 14x8 | 0.21 | 0.37 | 0.57 | 0.77 | 0.92 |
  | 16x7x2 | 0.57 | 0.77 | 0.91 | 0.98 | 1.00 |

  Candidates are still verified (signature agreement >= `--min-sim`, or the containment estimate below), so chance
  collisions do not become edges.
- `--min-cont X`: also accept a candidate pair when the containment of the smaller document in the larger one,
  estimated from the signature Jaccard and the shingle counts, is >= X (a short copy inside a longer page).
- `--rep-verify`: decide each union-find component again in keep order (source priority, longer first): a member is
  removed if it is an exact copy of, or similar to, one of the representatives kept so far; otherwise it becomes a new
  representative. Union-find alone chains A~B~C into one cluster even when A and C share nothing.
- `--text-cont X` (turns `--rep-verify` on): the decision uses the documents' own text. Simgather reads the member texts
  again and sends sorted unique 32-bit n-gram hashes (whitespace-split 3-grams for other/Hangul, character 5-grams for
  the other classes; at most 8,192 per document, above that only hashes divisible by 2^s); a member is removed if the
  fraction of its n-grams found in a representative is >= X (0.75 = the containment rule of Marin datakit's fuzzy
  verification). Texts are not written again; only the hashes travel. `max_sim_to_kept` then holds that containment.
- `--min-sim-by`, `--min-cont-by`, `--text-cont-by` (`other=,ko=,cjk=,sea=`): per-class thresholds; a pair uses the
  stricter of its two classes.

`tierdata-rs/scripts/dedup_ref.py` covers the default mode.

#### Marin profile and input filters

The Linux binary links to `libxxhash.so.0` with XXH3 support (xxHash 0.8 or newer).
Use a fresh run directory. Planning persists the selected options, so workers can resume with just `--run`.

```bash
B=tierdata-rs/target/release/tierdata-rs
$B dedup all --run runs/marin --sources "a=/data/a/,b=/data/b/" --profile marin --threads 16
```

`--profile marin` uses these rules.

* Exact matches use XXH3-128 of the raw UTF-8 text. The first occurrence in the supplied source order,
  then sorted file and row order, represents each exact group. List sources in name order to follow Marin's registry.
* The first 500,000 characters go through dupekit CleanText (whole-string lowercase, removal of ASCII
  punctuation, whitespace collapse and trim). All scripts use five-character windows, including one whole
  shingle for shorter inputs. The 286 MinHash values use XXH3-64 and the upper half of wrapping 128-bit
  products with odd Pcg64 coefficients seeded with 42. Any equal XXH3-64 hash of 11 little-endian values
  among 26 bands connects the documents. The band number is absent from the key. Only band keys are needed
  later, so the profile omits the signature payload and skips signature comparisons.
* Within a component, process longer texts first, breaking ties by ascending raw XXH3-128. Compare unique
  XXH3-64 hashes of casefolded, whitespace-split word triples in every language. One or two words form one
  gram. Zero words never trigger a containment removal. The first earlier survivor that covers at least
  `--text-cont 0.75` of the member's grams removes it. Up to 256 documents are searched exhaustively.
  Larger batches probe 32 rare grams, prefer postings of at most 512 documents, and take 32 candidates
  before filtering removed representatives. Equal probe counts use deterministic hash and processing
  order in Rust. NumPy's partition tie order can differ.
* Components above 100,000 eligible documents use `ceil(size / 100000)` splits by minimum casefolded
  word-five-gram hash, each divided into 16 groups by XXH3-64 of the hex ID. The implementation counts
  members directly. Upstream estimates sizes from a stride-256 sample. Each group is verified independently.
  The materialization limit is 64 Mi characters. The verification limits are 8 Mi characters per document
  and 256 Mi characters per batch, measured with Unicode character counts as in Marin's Python code.
  A buffer already over the limit flushes before the next append. The final oversized buffer is packed
  longest first. The simgather files contain bounded text, so plan for storage and memory per partition.
  The existing restriction on `--append-to` with representative verification applies.

#### V6 and signature experiments

* `--profile v6` uses the Marin policy, 500,000-character cap, blank drop and built-in map exemptions.
  The default sketch is OPH. Use `--minhash perm --seq-guard on` to reproduce
  the original V6 runs and `--keep-blank` to keep independent blank rows for an ablation.
* Rust evaluation decontamination uses
  `tierdata-rs decontam build --input DATA --eval EVAL --index DIR` once for the eval
  Bloom filter and per-source DF prefixes. Use `decontam scan --index DIR --out FLAGS`
  on each host for standalone drop-ID Parquet. For new exports, apply the index
  at [export time](#filtered-export). Explicit map-time `--decontam-index DIR` is
  retained for reproducing earlier V6 plans.
* V6 recognizes the [16 normalized domain/dataset prefixes](../tierdata-rs/src/dedup/v6_exempt.txt)
  in the optional `bucket` column, ignoring the language and quality suffixes. An explicit
  `--exempt-col NAME --exempt-values FILE` replaces that list with exact column values.
  The built-in rule is applied during map and recorded in the plan. The optional output column
  `fuzzy_exempt` describes explicit column exemptions only.
* Dedup `--seq-guard on|off` defaults to off. The legacy opt-in guard checks non-exempt raw text before clipping
  or cleaning. Rows with at least 200 non-space characters and at least 90% coverage by long
  sequence-like runs retain just the exact key. See `seq_skipped` in the summary and its source
  records, and `map_exempt` for the separate source count.
* Both Marin profiles accept `--minhash perm|oph|superminhash` with 286 slots. The default uses
  character windows. `--shingle auto` switches the other class to five-word windows after cleaning,
  retaining character windows for ko, cjk and sea. `--shingle word5` selects words for all classes.
  `--word-bands BxR` uses the first B×R signature slots for words (positive product at most 286).
  Character windows always use 26×11. The verifier still uses word triples for every class.

Options for other runs are listed below. The default MinHash layout stays at 112 permutations.

| Plan option | Effect |
|---|---|
| `--max-chars N` | Cap only MinHash input. Default 0 is unlimited. **500000 is recommended** for long or mixed documents. |
| `--clean marin` | Apply CleanText before the selected shingling scheme. Use `--digits keep` to preserve numbers in default shingling. |
| `--edge lsh-only` | Connect an entire LSH bucket without a signature threshold. Default is `signature`. |
| `--text-ngram marin` | Use the word-triple solver and longer-first order, with the default containment threshold of 0.75. |
| `--big-split marin` | Use the min-hash and ID subdivision rule for large components. |
| `--verify-doc-cap N`, `--verify-cluster-cap N` | Set the character limits above. Zero disables a limit. These and `--big-split marin` enable text verification. Add `--text-ngram marin` for the unsampled word rule. |
| `--exact-key norm64\|raw128\|id` | Default normalized BLAKE2b-64, raw text XXH3-128, or XXH3-128 of the string form of `--id-col` (default `id`). Use IDs that uniquely identify the intended content. |
| `--max-ws-run 128` | Keep the first 128 characters of each whitespace run in the judgment view. The default is unlimited. The input, raw exact hash and reported lengths stay unchanged. |
| `--drop-blank` | Remove null and whitespace-only rows at write. They receive no keys in any mode. Default keeps them independently. Marin enables this flag. |
| `--exempt-col NAME --exempt-values FILE` | One exempt value per line. Exempt documents generate exact keys only. The writer retains an exempt survivor and restores an exempt exact root if no exact copy survived. |
| `--drop-ids FILE` | Remove matching input IDs at write, even for exempt documents. Use one literal UTF-8 value per line and `--id-col` for a column other than `id`. Keep the file immutable and accessible to all workers. |

Use `keep` as the final decision. Cluster labels and histograms describe deduplication before write filters.
`summary.json` counts final kept rows and characters from the output masks and the original lengths of the selected
text column. `blank_text` includes `null_text`. `drop_id_matches` counts all matching rows, `dropped_ids` counts
additional removals, and `dropped_blank` counts remaining blank removals. Reusing a map requires matching
hashing, cleaning and exemption settings.

#### Export arbitrary Parquet columns

Use one JSONL record per original file and decision file. Both paths must be absolute.
The decision file needs consecutive zero-based integer `row` values and non-null
boolean `keep` values, one per original row. Verify file identity when making the
manifest. Row checks cannot detect a different input with the same length.

```sh
echo '{"source":"s01","input":"/data/web.parquet","decisions":"/labels/web.parquet"}' > pairs.jsonl
$B export --pairs pairs.jsonl --split-by source --out runs/export --batch 64 --zstd 3 --threads 4 --slots 1
```

Kept rows retain the input columns. The exporter adds `source` and, for inputs with
`bucket`, its first path component as `domain`. Conflicting originals gain repeated
`input_` prefixes until unique. Use `--split-by domain` to pool matching domains
across sources. This requires a bucket on every input. Missing columns become
nulls within a source (globally for domain mode). Incompatible types fail export.

Batch numbers start at zero across the manifest. Each source change starts a
new batch. Workers sharing an output directory claim `claims/00000.claim` and
rename each completed shard to `data/<config>/part-00000.parquet`. Read a batch
only after `_done/00000.json` appears. It records the source, input and kept
counts, and counts per config. Repeat the command to resume. Use identical
paths on all hosts. Each worker runs up to `--slots` batches concurrently.

#### Filtered export

Keep dedup decisions independent of content filters. Use `export` to apply evaluation
overlap and DF exclusions, tag sequence-like text by default, and remove listed IDs in
the pass that writes the data. Run one of these commands on every participating host.

```bash
$B export --pool /data/pool --decisions runs/dedup/out/pool --out runs/kept --batch 64 --seq-guard off
$B export --input 'runs/kept/data/*/part-*.parquet' --out runs/clean --batch 1 \
    --decontam-index runs/index --df-artifact runs/index/df.json --seq-guard tag
```

Use a fresh output for different inputs or filter settings. See the [worked example](../examples/curate.py).

For paired export, the decision path relative to the decisions directory must match the input
path relative to the pool. Dedup names files relative to their deepest common parent.
If all shards are under one worker directory, use that directory as the pool.
Keep file contents and row order unchanged. Row counts and row indices are checked, but a
same-length replacement with different text can invalidate the decisions.

The input needs `id`, `text`, `lang`, `source_id`, `bucket`, `split`, `chars` and `est_tokens`.
The exporter checks dedup decisions first, then evaluation overlap, document frequency rules,
sequence detection and explicit drop IDs. Only the first removal reason counts.
The default sequence policy adds `seq_like`. Use `--seq-guard drop` only after inspecting
examples, particularly for scientific sources.

Each batch produces domain shards in `data/<domain>/`, a removal audit in `drops/`
and a completion record in `_done/`. Run `python scripts/check_export.py runs/clean`
to reconcile the counts. A domain is the first segment of the bucket name.

#### Offline decontamination and chat views

Both Python tools require PyArrow. The following example reproduces the older pre-dedup workflow.
Use a single invocation for all source shards so the global document frequencies include every source.

```bash
python python/dedup_decontam.py /data/pool/ --source-col bucket --eval-root /data/evaluations \
    --output runs/contaminated.ids
$B dedup all --run runs/clean --sources "pool=/data/pool/" --profile marin --drop-ids runs/contaminated.ids
python python/dedup_view.py /data/chat/*.parquet --source-col source --output runs/views/
$B dedup all --run runs/chat --sources "chat:dedup_view=runs/views/" --profile marin --exact-key id --id-col id
```

`--eval-root` resolves the [Marin catalog](../python/marin_evals.json) locally. The tool can also read
`--eval PATH` (repeatable) for prepared Parquet or JSONL records with a `text` field. It never downloads data.
Check the adjacent `.json` manifest for missing sets and revision differences. Without corpus inputs the
command checks coverage only. With no usable features it exits with an error. The default Bloom capacity is
50 million at a target false-positive rate of 1e-9. The filter uses BLAKE2b-64 and dupekit's LCG positions.

The scanner uses contiguous case-sensitive 13-word grams containing a letter and paragraphs separated by
blank lines. A paragraph needs at least 50% overlap and two distinct matching features. A document with one
usable feature can match it directly. Short whole records with 3–12 tokens use guarded exact matching.
For each source, exclude features in at least `max(5, floor(0.005 * sample_size))` of the first 5,000 documents.
Also exclude features in at least 50 documents across at least three sources in their first million rows each.
The default treats all shards as one source. Use globally unique single-line IDs.

`dedup_view.py` reads OpenAI message arrays or serialized JSON in `messages` from Parquet or JSONL. It appends
`dedup_view`, retaining original columns and row order. It removes system and developer messages, tool definitions
and system-reminder blocks, keeps assistant calls and tool results, then removes trimmed lines present in at
least `max(5, ceil(0.005 * source_documents))` documents. Pass all shards together and use `--source-col` for
mixed sources. The two-pass tool holds line fingerprint counts in memory. Without `--exact-key id`, the selected
view also supplies the exact text. The raw input remains available for training.

#### Incremental batches

Data that keeps arriving can be deduplicated in batches without hashing earlier documents again:

```bash
tierdata-rs dedup all  --run b0 --sources "fw=/data/fw/,cc=/data/cc/"                 # first batch
tierdata-rs dedup plan --run b1 --append-to b0 --sources "fw=/data/fw/,cc=/data/cc/,new=/data/new/"
tierdata-rs dedup all  --run b1                                                       # only new files are mapped
```

- Doc ids are stable: the files of the earlier run keep their doc ids, map outputs (linked) and output names, and the
  files of the globs that are not in it get the next ids (append-only ranges). Sources keep their priority; new source
  names come after the earlier ones. `--partitions`, `--rg-per-task`, `--min-sim`, `--sig-bits` and `--max-chars` come
  from the earlier run.
- Default (earlier labels stay): only LSH buckets that contain a new document are verified (new-new and new-old pairs,
  the old signatures fetched by the same gather stage), the earlier run's clusters are loaded into the union-find
  (each earlier doc with an edge unioned with its kept doc), and a cluster with earlier documents keeps their labels:
  the documents kept before stay kept, and new documents are removed in favour of the cluster's best earlier kept
  document. Clusters of new documents only use the keep rule. Only the new files are written, so published labels
  never change; `cluster_size` of earlier documents is not updated.
- `--redecide` verifies everything and applies the keep rule to every cluster, then writes every file (the same
  output as one run over all inputs in that order).
- `<run>/batch.json` lists every batch whose keep files together label all documents (run, mode, doc range, out dir)
  and the files this batch wrote. `tierdata-rs/scripts/dedup_compare_batches.py REF LAST` compares a batch chain with
  one run by (source, file, row).
- Cost: map runs only over new files; the bucket and need stages still read the band records of all batches (about
  180 bytes per document), while gather, verify and sim work only on the buckets and clusters that new documents touch.

Default normalization and hashing follow a Python reference (`tierdata-rs/scripts/dedup_ref.py`, using datasketch): exact hash =
blake2b-64 of the lower-cased text with whitespace runs collapsed; words = `re.findall(r"[^\W_]+", re.sub(r"\d+", "0",
text.lower()))`; shingles = 5 consecutive words, hashed with blake2b-32; MinHash with 112 permutations, the
datasketch-compatible `affine32` scheme with seed 1; LSH with 14 bands x 8 rows. Documents with fewer than 5 words get no
signature and are matched exactly only. Lower-casing and character classes reproduce Python's `str.lower()` and `re`
(tables in `tierdata-rs/src/dedup_tables.rs`, from `tierdata-rs/scripts/gen_dedup_tables.py`).

Output columns (apply with `pq.read_table(input).filter(keep)`):

| column | type | meaning |
|---|---|---|
| `row` | uint64 | row number in the input file |
| `keep` | bool | final decision after verification, exemptions and write filters |
| `cluster_id` | uint64 | global doc id of the representative before write filters |
| `cluster_size` | uint32 | documents in the cluster (1 = no duplicate) |
| `exact_dup` | bool | another document has the same exact hash |
| `max_sim_to_kept` | float16 | signature agreement with the representative or containment for text verification, before write filters |

File stems must be unique within a source (they name the output files); at most 64 sources. Map tasks require fewer than 2^28 rows with 14x8 or 2^26 rows with other layouts.

#### Several hosts

`tierdata-rs/scripts/dedup_multinode.sh start --run RUN (--hostfile FILE | --hosts a,b,c) --bin PATH` starts one
`nice -n 10 tierdata-rs dedup all` worker per listed host (a host listed k times gets k workers) over ssh, with
`--threads` = half of the host's cores by default (`--cpu-frac`, `--threads`), so GPU jobs on the same nodes keep the
rest. The hostfile may be MPI style (`host slots=N`, only the first field is used). This host is recognised by IP
address (`getent hosts` against `hostname -I`) and started without ssh. `cluster` and `simmerge` run on the host with
the most memory (or `--single-host`); the other workers get `--skip-single` and wait for them. Without
`--skip-single`, every `dedup all` worker registers in `RUN/workers` with its memory limit (`TIERDATA_MEM_LIMIT`
bytes overrides it) and the alive worker with the most memory runs them, so they never land on a small host by start
order. Map runs enough tasks at once to give every thread a row group (at least 4, at most one per 3 GiB of memory)
unless `--slots` is given. Workers can join or
leave at any time; a dead worker's claims are retaken after `--stale-sec` (600 s). Plan first (once), and keep the
binary, inputs and run directory at the same paths on every host. `dedup_multinode.sh status --run RUN [--hosts ...]`
prints tasks done / claimed / stale per stage and whether the launched workers are alive; `stop` stops them.

#### Background mode (spare CPU on GPU nodes)

`dedup_multinode.sh start ... --background` (or `tierdata-rs dedup ... --background`) runs workers next to GPU jobs:

- priority: `SCHED_IDLE` for every thread, nice 19, idle I/O class; default threads = the pod's cores (cgroup
  `cpu.max` quota if lower than `nproc`) minus `--cores-per-gpu` (8) per GPU;
- throttle: a monitor thread pauses the compute loops while the pod's CPU pressure (`cpu.pressure` some avg10) is above
  `--cpu-psi-hi` (20%) or its CPU quota is being hit, or memory pressure is above `--mem-psi-hi` (10%); it resumes
  after `--resume-sec` (30 s) below the low marks. Pauses and resumes are logged;
- memory fail-safe: when available memory (host `MemAvailable`, and the pod's `memory.max` minus its non-reclaimable
  usage) falls below `--min-avail-gb` (default 10% of the limit, at most 64 GB) or RSS passes `--max-rss-gb`, the worker
  releases its claims, removes its temp files and exits (code 75);
- SIGTERM / SIGINT (pod expiry, `dedup_multinode.sh stop`): the same clean stop (code 143). Any worker can resume the
  tasks later through the claim queue.

### Build and test

```bash
cd tierdata-rs && cargo build --release --locked        # -> tierdata-rs/target/release/tierdata-rs (stable Rust)
cargo test --release --locked                           # unit tests (Python str/re semantics, BLAKE2b vectors, ops)
cd .. && bash tests/test_tierdata_dedup.sh              # dedup all on examples/data/sample.parquet given twice
```

`tests/test_tierdata_dedup.sh` checks the keep rule and column invariants, `summary.json`, that two workers sharing
one run directory, three workers started by `dedup_multinode.sh`, the stages run one at a time and 64 partitions all
write the same output as one worker, `--sig-bits 16` and `8` runs (with their own map stage and with `--map-from`),
incremental batches (with and without `--redecide`) against one run, `--max-chars` and `--id-col`, and, if `datasketch`
is importable, compares the 32-, 16- and 8-bit and `--max-chars` runs with `tierdata-rs/scripts/dedup_ref.py`. Other
helpers in `tierdata-rs/scripts/`: `dedup_compare.py` (two runs over the same inputs: every output column, the summary
counts, precision/recall of the removed sets), `dedup_compare_batches.py` (a batch chain against one run),
`dedup_multinode.sh` (several hosts), `dedup_inspect.py` (sample pairs and clusters with
their true shingle Jaccard), `dedup_bench_py.py` (speed of the Python reference), `compare.py` / `split_vs_full.py` /
`fuzz_input.py` (compare two `l1` outputs), `gen_tables.py` / `gen_dedup_tables.py` (regenerate the tables).
