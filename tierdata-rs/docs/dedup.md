# tierdata-rs dedup: how to run it, and how it decides

[Choose a profile](../../docs/profiles.md) by comparing exact keys, candidate windows, thresholds, source priority and the IDs removed from an 11-row fixture.

[Try FineWeb end to end](../../docs/fineweb.md) with a small sample, a duplicate control and Parquet export.

This page is the operator's guide to `tierdata-rs dedup` (cross-source exact + fuzzy dedup over parquet / JSON lines):
how to run it on one host or many, the options worth changing, how to watch and resume a run, and, with diagrams, how
the stages move data and how a cluster is decided. The option reference is in the
[curation reference](../../docs/reference.md#dedup).

- [Quick start](#quick-start)
- [Recommended options](#recommended-options)
- [Several hosts](#several-hosts)
- [Watching, stopping, resuming](#watching-stopping-resuming)
- [Tuning knobs](#tuning-knobs)
- [How a run moves data (sequence diagrams)](#how-a-run-moves-data)
- [How a cluster is decided (cluster logic)](#how-a-cluster-is-decided)
- [Correctness guarantees](#correctness-guarantees)

## Quick start

```bash
cd tierdata-rs && cargo build --release --locked
B=$PWD/target/release/tierdata-rs

# one host: plan and run every stage; sources in priority order (the first source keeps a duplicate)
$B dedup all --run /data/runs/web-a \
    --sources "fineweb2=/data/fw2/,hplt=/data/hplt/*.parquet,web:content=/data/web/" \
    --id-col id --threads 48

$B dedup status --run /data/runs/web-a          # tasks done / claimed / stale per stage
ls /data/runs/web-a/out/<source>/                # one keep file per input file
cat /data/runs/web-a/summary.json                # kept / removed per source, cluster sizes, stage times
```

Each output file has one row per input row: `row`, `keep`, `cluster_id` (representative before write filters),
`cluster_size`, `exact_dup`, `max_sim_to_kept`, and the `--id-col` column. Join on (file, row) or on the id and keep
the rows with `keep = true`.

## Recommended options

See the [Marin profile and input filters](../../docs/reference.md#marin-profile-and-input-filters) for the alternative decision rules and verification limits. Blanks stay independent unless dropped. The default mode follows `scripts/dedup_ref.py`. For multilingual web data
use:

```bash
$B dedup plan --run R --sources "..." --id-col id \
    --max-chars 500000 --shingle auto --digits keep --char-hash fast --word-hash fast \
    --lsh 16x7x2 --min-sim 0.7 --min-cont 0.8 --text-cont 0.75 \
    --partitions 2048 --files-per-task 64
```

| option | what it does | why |
|---|---|---|
| `--shingle auto` | character 5-grams for Hangul / Han+Kana / Thai-like pages, word 5-grams for the rest | word shingles split CJK badly |
| `--digits keep` | digit runs stay as they are | pages that differ only in numbers are not merged |
| `--char-hash fast` | 5 code points packed into 105 bits + fmix64 | preserves character windows |
| `--word-hash fast` | one FNV-1a hash per word, 5 word hashes combined by multiply + fmix64 | avoids rehashing overlapping words |
| `--lsh 16x7x2` | 32 bands of 7 over the same 112 MinHash values | candidate probability 0.98 at Jaccard 0.75 (0.77 with 14x8) |
| `--min-cont 0.8` | accept a pair when the smaller doc is >= 80% inside the larger (signature estimate) | short copies inside long pages |
| `--text-cont 0.75` | re-decide every cluster on the documents' own n-grams (turns on `--rep-verify`) | union-find chains A~B~C; this keeps only real copies |
| `--partitions P` | shuffle partitions | about docs / 10-20M |
| `--files-per-task K` | one map task = up to K consecutive whole files of a source (at most 2^26 - 1 rows) | fewer, larger tasks for pools of many small files |

`--char-hash` and `--word-hash` change hash values, so they are plan properties: a run with `--map-from` or
`--append-to` takes them from the other run, and mixing values is refused.

## Several hosts

Every stage is a set of tasks claimed through files in the shared run directory, so any number of workers on any
number of hosts can share a run. Plan once, then start one worker per host:

```bash
$B dedup plan --run R --sources "..." <options>                       # once, from any host
# the host with the most memory runs the two single-task stages (cluster, simmerge):
$B dedup all --run R --threads 96 --slots 10
# every other host:
$B dedup all --run R --threads 96 --slots 10 --skip-single
# hosts that also run GPU jobs:
$B dedup all --run R --threads 72 --slots 8 --skip-single --background
```

or let `scripts/dedup_multinode.sh start --run R --hostfile hosts.txt --bin $B [--background]` do it over ssh.
Binary, inputs and run directory must be at the same paths on every host.

- **Threads**: size them by the pod's CPU quota (`/sys/fs/cgroup/cpu.max`), not by `nproc`. A worker above the quota
  is throttled, and so is everything else in the pod (on a GPU node: the training job and its GPU keepalive).
- **`--background`** (SCHED_IDLE, pauses on CPU / memory pressure or quota throttling, exits cleanly when memory runs
  low) protects a GPU job from starvation, but not from shared caches and memory bandwidth: measure the job's step
  time before and after, and choose the threads by the slowdown you accept (README, "Background mode").
- **Workers can join or leave at any time.** SIGTERM releases a worker's claims; a killed worker's claims are retaken
  after `--stale-sec` (600 s).
- **Upgrading the binary in a running plan**: stop the workers (SIGTERM), replace the binary, start them again. Safe
  when the new binary writes the same bytes for the stages that are left (the tests below check it for the changes
  in this version); finished tasks are not redone.

## Watching, stopping, resuming

```bash
$B dedup status --run R                          # per stage: tasks, done, claimed, stale, todo, live hosts
tail -f R/logs/worker-<host>.log                 # if started by dedup_multinode.sh or your own wrapper
cat R/map/<task>.json                            # per task: docs, bytes, seconds, seconds_read_hash, ...
cat R/sim/p<q>.json                              # per partition: groups, removed, pairs_compared, big_groups, ...
pkill -TERM -f "^$B dedup all"                   # stop this host's worker (claims released)
$B dedup all --run R ...                         # resume: done tasks are skipped
```

`R/stages.jsonl` gets one line per worker and stage (wall, tasks, peak RSS); `summary.json` totals them.

## Tuning knobs

Environment variables (no plan change, results as described):

| variable | default | effect |
|---|---|---|
| `TIERDATA_SIMD` | best available | `avx2` or `scalar` caps the MinHash path (AVX-512 > AVX2 > scalar; identical signatures) |
| `TIERDATA_RV` | `1` | rep-verify candidates: `0` = compare every candidate and take the best; `1` = candidates in order of signature similarity, stop at the first that passes (same keep/remove decisions); `2` = 1 plus a signature pre-filter |
| `TIERDATA_BIG_GROUP` | `4096` | clusters with more members are re-decided on the large-cluster path ([below](#large-clusters)) |

## How a run moves data

### Workers and the claim queue

```mermaid
sequenceDiagram
    autonumber
    participant Op as Operator
    participant FS as Run directory (shared FS)
    participant M as Worker on the large-memory host
    participant W as Worker(s) --skip-single
    Op->>FS: dedup plan → plan.json (files, row groups, doc ids, map tasks)
    Op->>M: dedup all --run R
    Op->>W: dedup all --run R --skip-single [--background]
    loop every partitioned stage (map, bucket, need, gather, verify, simgather, sim, write)
        par each slot of each worker
            M->>FS: claim claims/<stage>/<task> (heartbeat while running)
            M->>FS: read inputs, write <stage>/<task>.tmp → rename, <task>.json stats
        and
            W->>FS: claim the next free task
            W->>FS: write its outputs
        end
        Note over M,W: a claim without heartbeat for --stale-sec is taken over<br/>SIGTERM releases claims
    end
    W-->>FS: wait (poll) while cluster / simmerge run
    M->>FS: cluster: union-find over all edges → cluster/*.u64|u32|u8
    M->>FS: simmerge: sim/*.bin → cluster/rep.u64, sim.f16, repverify.json
    M->>FS: summary.json
```

### Stage data flow

```mermaid
flowchart LR
    subgraph per_input[" per map task (files / row groups) "]
        MAP["map<br/>normalize · shingles · MinHash 112<br/>band keys → P partitions<br/>.bin .sig .meta"]
        GATHER["gather<br/>needed signatures"]
        SIMG["simgather<br/>members' signatures<br/>+ text n-grams"]
        WRITE["write<br/>keep files"]
    end
    subgraph per_part[" per partition "]
        BUCKET["bucket<br/>band buckets ≥ 2 docs<br/>exact edges"]
        NEED["need<br/>which signatures"]
        VERIFY["verify<br/>signature agreement /<br/>containment → edges"]
        SIM["sim<br/>rep-verify per cluster"]
    end
    subgraph single[" one task, large-memory host "]
        CLUSTER["cluster<br/>union-find"]
        SIMMERGE["simmerge"]
    end
    MAP --> BUCKET --> NEED --> GATHER --> VERIFY --> CLUSTER --> SIMG --> SIM --> SIMMERGE --> WRITE
    MAP -. "sig files" .-> GATHER
    MAP -. "sig files" .-> SIMG
```

### What a map task does to one document

```mermaid
sequenceDiagram
    participant R as Parquet reader
    participant N as Normalizer
    participant S as Shingler
    participant H as MinHash (AVX-512 / AVX2)
    participant O as Task outputs
    R->>N: text (row group, read in parallel)
    N->>N: Python-exact lower(), whitespace collapse → exact hash (blake2b 64)
    N->>N: script class (ASCII table, others by code point)
    alt class Hangul / Han+Kana / Thai-like (--shingle auto)
        N->>S: code points (digits kept or "0")
        S->>S: 5-code-point windows → cp5 hash (--char-hash fast)
    else other
        N->>S: words (\w runs, digits kept or "0")
        S->>S: FNV-1a per word → 5-word windows → w5 hash (--word-hash fast)
    end
    S->>H: shingle hashes (u32)
    H->>H: min over 112 permutations a·fmix32(h)+b
    H->>O: band keys (16x7 + 16x7 strided) → partition of each key
    H->>O: signature + exact hash + word count + class → .sig
```

## How a cluster is decided

### From candidates to union-find clusters

```mermaid
flowchart TB
    A["band bucket: docs with the same band key"] --> B{"exact hash equal?"}
    B -- yes --> E["edge (exact)"]
    B -- no --> C["representative = smallest doc of the bucket"]
    C --> D{"signature agreement ≥ min_eq<br/>or containment estimate ≥ --min-cont?"}
    D -- yes --> E2["edge"]
    D -- no --> F["failed docs form the next round<br/>with their own representative"]
    F --> C
    E --> U["cluster: lock-free union-find over<br/>compact ids of docs with an edge"]
    E2 --> U
    U --> K["per component: keep min(source priority, −chars, doc id)"]
    K --> RV{"--rep-verify / --text-cont?"}
    RV -- no --> OUT["every other member removed"]
    RV -- yes --> G["sim: re-decide the component<br/>(next diagram)"]
```

Union-find makes A~B and B~C one component even when A and C share nothing, which is why `--text-cont` re-decides
each component against representatives using the documents' own text.

### Rep-verify of one component

Members (everything but the kept document) are taken in keep order (source priority, longer first, doc id). A member
is removed when it is an exact copy of, or contained (text n-grams, `--text-cont`) in, a representative kept so far;
otherwise it becomes a new representative. Candidates: all representatives while there are at most 256 (1,024 without
`--text-cont`), after that the ones that share a band key (plus the kept document).

```mermaid
flowchart TB
    S["component: kept doc K + members in keep order"] --> Q{"members > TIERDATA_BIG_GROUP (4096)?"}
    Q -- no --> G["one-by-one greedy<br/>(one thread per component,<br/>components in parallel)"]
    Q -- yes --> BIG["large-cluster path (next diagrams)"]
    G --> M1["member m"]
    M1 --> C1["candidates: K + representatives<br/>(all ≤ 256, else by band key)"]
    C1 --> O1["order: exact copies first,<br/>then by signature similarity"]
    O1 --> T1{"first candidate whose<br/>containment ≥ threshold"}
    T1 -- found --> R1["m removed → that representative"]
    T1 -- none --> N1["m becomes a representative<br/>(indexed by its band keys)"]
```

### Large clusters

A component of millions of members cannot go one member at a time. The large-cluster path keeps the decisions the
greedy would make wherever it can, and runs the costly comparisons in parallel:

```mermaid
sequenceDiagram
    autonumber
    participant P as big(base, members)
    participant B as Blocks (parallel)
    participant X as spec (parallel compare, ordered sweep)
    participant O as Orphan check (parallel)
    P->>B: split members (keep order) into blocks of BIG_GROUP/4
    B->>B: greedy per block vs K + base representatives
    B-->>P: removed members (→ a block representative) and block representatives
    alt block representatives ≥ 90% of the members (mostly distinct)
        P->>X: spec(base, block representatives)
        X->>X: every pair (member, earlier member sharing a band key) and (member, K / base) compared in parallel
        X->>X: one ordered sweep: removed if a passing earlier doc is still a representative
        X-->>P: same decisions as the greedy
    else
        P->>P: big(base, block representatives)  (recursive)
    end
    P->>O: members whose block representative was removed in the step above
    O->>O: compare with that representative's own representative
    O-->>P: contained → point there, otherwise "orphans"
    P->>P: big(all representatives so far, orphans)  (recursive)
```

- **spec** is exact: the greedy compares a member only with representatives, spec compares it with every earlier
  member sharing a band key and lets an ordered sweep keep the passes whose target stayed a representative, so the
  set of decisions is the same as the greedy with band-key candidates; the expensive part has no order dependency.
- **Blocks** are an approximation: a member is checked against its own block first. Where that differs from the
  greedy (a member's block representative is later removed and the member is not contained in the final
  representative), it is decided again against all representatives.

### Memory of a large component

| per member | bytes |
|---|---:|
| signature record (32-bit values) | 484 |
| text n-gram hashes (sorted unique u32, at most 8,192) | up to 32,768 |
| band-key index (per representative) | ~800 |

Size sim tasks from the observed distribution of n-gram counts and representative counts.

## Correctness guarantees

| change | guarantee | checked by |
|---|---|---|
| partitions, workers, hosts, `--files-per-task`, resume | byte-identical outputs | `tests/test_tierdata_dedup.sh` (`dedup_compare.py`) |
| AVX-512 / AVX2 / scalar MinHash | identical signatures | unit test `fast_word_same_shingles` |
| script class ASCII table | identical classes | unit test `class_of_fast_path` (all ASCII + random strings) |
| large-cluster path | spec exact; blocks approximate | test (every cluster on the path: same keep set) |
| `--word-hash fast` | same shingle equality pattern; different MinHash randomness | unit test |
