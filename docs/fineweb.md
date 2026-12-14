# Deduplicate FineWeb and write the kept documents

[Choose a profile](profiles.md) by comparing exact keys, candidate windows, thresholds, source priority and the IDs removed from an 11-row fixture.

Start with a small [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) preview. This walkthrough downloads the viewer response for `sample-10BT`, runs the Marin profile, and writes the surviving **text** to Parquet. It also shows how to verify that a second copy loses to the original. No GPU, Hugging Face account or full dataset download is required.

**Already have FineWeb Parquet?** For decisions alone, use the [direct command](#run-directly-on-existing-parquet). For a text export, substitute your file or directory in step 2.

## 1. Install the released binaries

Use Linux x86_64 with Bash, Git, curl, Python 3.12 with venv and xxHash 0.8+ (`libxxhash0` on Ubuntu). Run all steps in one shell. The binaries do not need Python. The format converter and audit script use PyArrow.

```bash
set -euo pipefail
git clone https://github.com/dongs0104/corpus-kit.git
cd corpus-kit
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'pyarrow>=14'
R="$PWD/runs/fineweb"
mkdir -p "$R/bin"
base=https://github.com/dongs0104/corpus-kit/releases/download/v0.1.0
(
  cd "$R/bin"
  curl -fLsS "$base/SHA256SUMS" -o SHA256SUMS
  curl -fLsS "$base/corpus-kit-linux-x86_64.tar.gz" -o corpus-kit-linux-x86_64.tar.gz
  sha256sum -c SHA256SUMS
  tar xzf corpus-kit-linux-x86_64.tar.gz
)
CK="$R/bin/corpus-kit-linux-x86_64/corpus-kit"
"$CK" --version
```

## 2. Prepare the input

```bash
curl -fLsS 'https://datasets-server.huggingface.co/first-rows?dataset=HuggingFaceFW%2Ffineweb&config=sample-10BT&split=train' \
  -o "$R/preview.json"
python examples/prepare_fineweb.py "$R/preview.json" "$R/pool"
```

For your own data, **replace both commands above** with `python examples/prepare_fineweb.py /data/fineweb "$R/pool"`. Choose a directory containing only the shards you intend to compare. For a first run, point to one file. The converter reads batches of 2,048 rows and writes one part per input shard. It refuses to overwrite a pool.

The [converter](../examples/prepare_fineweb.py) preserves `id` and `text`, maps `language` to `lang`, `dump` to `source_id` and FineWeb's GPT-2 `token_count` to `est_tokens`. It counts characters and adds `split=train` and `bucket=web/fineweb/<language>`. The estimate can differ from your training tokenizer's count. Keep original shards for URL, date, language score and file path metadata. The pool's `sources.manifest` records the mapping, preview SHA-256 and number of skipped rows with truncated cells.

## 3. Find duplicates

```bash
"$CK" dedup all --sources "fineweb=$R/pool/part-*.parquet" \
  --run "$R/run" --profile marin --id-col id --threads 2 --partitions 4
"$CK" dedup status --run "$R/run"
```

Quote the glob so the worker expands it. The source name `fineweb` determines the output subdirectory. The profile hashes raw text for exact matches, proposes similar pairs using character MinHash and verifies word-triple containment. `--id-col id` carries IDs into the decisions. It does not make the ID the duplicate key. See [profile limits](reference.md#marin-profile-and-input-filters).

Look for `summary    done`. Inspect `$R/run/summary.json` for total counts. Each file under `$R/run/out/fineweb/` contains row-aligned decisions including `keep`, `cluster_id` and `exact_dup`. Keep the pool immutable.

## 4. Write and check the text

Check the ID sequence before applying decisions. A same-length reorder can pass a row-count check. The [ID check](../scripts/check_decisions.py) reads only ID columns. It cannot detect edited text with unchanged IDs. If the check fails, rebuild the decisions from the exact pool you intend to export.

```bash
python scripts/check_decisions.py "$R/pool" "$R/run/out/fineweb"
"$CK" export --pool "$R/pool" --decisions "$R/run/out/fineweb" \
  --out "$R/kept" --batch 1 --threads 2 --seq-guard tag
python scripts/check_export.py "$R/kept"
python - "$R" <<'PY'
import json, sys
from pathlib import Path
import pyarrow.parquet as pq
root = Path(sys.argv[1])
stats = json.loads((root / "run/summary.json").read_text())
parts = list((root / "kept/data/web").glob("part-*.parquet"))
rows = sum(pq.ParquetFile(p).metadata.num_rows for p in parts)
assert rows == stats["kept"]
print(f"{rows} kept documents in {len(parts)} files")
PY
```

Use **`$R/kept/data/web/part-*.parquet`** as training input. Removal records live under `$R/kept/drops/` and batch counters under `$R/kept/_done/`. The sequence guard adds a tag. No evaluation questions, external exclusion lists or quality classifier are applied here.

## 5. Prove that duplicate detection works

FineWeb already deduplicates each crawl. Zero removals in a small sample are plausible. Give the same files a second source name to create known exact matches. Keep this control separate from your training run.

```bash
"$CK" dedup all \
  --sources "fineweb=$R/pool/part-*.parquet,copy=$R/pool/part-*.parquet" \
  --run "$R/control" --profile marin --id-col id --threads 2 --partitions 4
python - "$R" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
normal = json.loads((root / "run/summary.json").read_text())
control = json.loads((root / "control/summary.json").read_text())
sources = {s["source"]: s for s in control["sources"]}
assert sources["copy"]["kept"] == 0
assert sources["fineweb"]["kept"] == normal["kept"]
print("Removed from the second source:", sources["copy"]["removed"])
PY
```

| Tested input with v0.1.0 | Rows | Kept | Removed |
| --- | ---: | ---: | ---: |
| Viewer response, 66 complete rows | 66 | 66 | 0 |
| Same rows under two source names | 132 | 66 | 66 |

The preview can change. The tested response had SHA-256 `e6ada123742ad16d526816dd75cf85267b0012e1f57ea0fdd0ca02f892d14fe1`. This control tests exact duplicates and source order. It does not estimate corpus-wide duplicate rates or near-duplicate recall.

## Run directly on existing Parquet

If you only need keep flags, point the binary at the original shards. This command uses no Python. Replace the input path and choose a new run directory.

```bash
"$CK" dedup all --sources 'fineweb=/data/fineweb/*.parquet' \
  --run "$R/direct" --profile marin --id-col id --threads 8
```

Resume the same plan with `"$CK" dedup all --run "$R/direct" --threads 8`. Use a fresh run for changed shards or settings. For paired export, normalize **before** deduplication as in step 2. A different file layout, sort or row filter invalidates the mapping.

## Move to multiple hosts

Use a shared absolute path for the executable, pool, run and output. Create a hostfile with one SSH hostname per line. Replace step 3 with the following commands. The four partitions in the preview are only for a tiny local test. See [partition sizing](../tierdata-rs/docs/dedup.md#recommended-options).

```bash
"$CK" dedup plan --sources "fineweb=$R/pool/part-*.parquet" \
  --run "$R/run" --profile marin --id-col id
"$CK" multinode check --run "$R/run" --hostfile hosts
"$CK" multinode start --run "$R/run" --hostfile hosts --threads 8
"$CK" multinode status --run "$R/run" --hostfile hosts
```

Start returns while workers run. Wait for `summary    done` before step 4. Check [host participation](coverage.md#inspect-participation-and-recovery) with `python scripts/worker_report.py "$R/run" --min-hosts 2`. A small sample may finish on one host.

## How this relates to the upstream pipelines

- [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) is English web data released under ODC-By 1.0. Credit the dataset when redistributing derived data. A single run across crawls introduces an additional global deduplication policy. Compare per-crawl counts and inspect removals before applying it to a full corpus.
- [Marin's Datakit example](https://github.com/marin-community/marin/blob/a88760cfe1a6e9b77ca1592e9a0dda8d197d55f6/experiments/ferries/datakit_ferry.py) normalizes **FineWeb-Edu** before running its reference pipeline. Here we use the original FineWeb and the Corpus Kit Marin dedup profile. The two datasets and complete pipelines differ.
- [OpenBMB Ultra-FineWeb](https://huggingface.co/datasets/openbmb/Ultra-FineWeb) separates basic cleaning and deduplication from [learned quality scoring](https://huggingface.co/openbmb/Ultra-FineWeb-classifier). Its published text column is `content`. For decisions only, use `--sources 'ultra:content=/data/ultra/*.parquet'` and omit `--id-col id`. The FineWeb converter expects the original schema. A keep flag records duplicate selection. Evaluate educational quality separately.
- [AllenAI Dolma](https://github.com/allenai/dolma/blob/669f534823b08d266a8fff01f8a1c916a5a56576/docs/data-format.md) keeps documents and their attributes in matching order. Step 4 checks this alignment for FineWeb. [Dolma dedupe](https://github.com/allenai/dolma/blob/669f534823b08d266a8fff01f8a1c916a5a56576/docs/deduplication.md) can mark repeated paragraph spans using a Bloom filter. Steps 1–5 make whole-document decisions and preserve the text of retained documents.

## Optional v0.5 pass over the kept text

From the current source checkout, continue with the existing PyArrow environment. Keep each output outside the input folder. These commands reuse the v0.1 data and run the v0.5 source CLI.

```bash
./scripts/corpus-kit mix annotate --input "$R/kept/data/web" --min-chars 80 \
  --span-words 32 --out "$R/attrs"
./scripts/corpus-kit mix build --input "$R/kept/data/web" --attributes "$R/attrs" \
  --paragraph tag --span tag --out "$R/tagged"
./scripts/corpus-kit mix build --input "$R/kept/data/web" --attributes "$R/attrs" \
  --paragraph remove --span remove --out "$R/trimmed"
```

The preview above had one repeated normalized line key and 15 repeated 32-word window keys. These windows overlap. Tagging preserved the 66 IDs and texts. Removing later matches edited two documents and retained all 66, reducing 164,345 characters to 163,958. Inspect the audit before deciding which variant to tokenize. Use [the mixer guide](mixer.md) for scoring, token budgets and training plans.
