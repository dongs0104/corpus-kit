# Which dedup profile should I use?

A profile sets how Corpus Kit finds candidate pairs and decides which documents survive. Set it on `dedup plan` or on the first `dedup all`. The worker stores the settings in `RUN/plan.json`. Omit the flag for `default`. Use a new run directory when changing a setting.

| If your priority is… | Start with | Check before scaling |
| --- | --- | --- |
| English prose with a simple similarity threshold | `default` | Digits collapse in fuzzy matching. Inspect numbered records and chains of near copies. |
| Web text from several languages, including FineWeb | `marin` | Check short documents, representative length and containment of quoted passages. |
| Exploring an alternative sketch or protecting specific dataset buckets | `v6` | Compare the IDs kept by Marin and V6. Inspect the exemption list and the actual bucket values. |
| Forms, tables, filings and scorecards | `default --digits keep` or `marin` | Both can still merge similar pages with important numerical differences. Audit examples. |

## First run

From the extracted Linux archive, use the included sample. The two sources below intentionally contain the same rows.

```bash
./corpus-kit dedup all --run runs/first --profile marin \
  --sources "original=$PWD/sample.parquet,copy=$PWD/sample.parquet" \
  --threads 2 --partitions 4
./corpus-kit dedup status --run runs/first
cat runs/first/summary.json
```

Replace the argument with `--sources 'web=/data/web/*.parquet,other:content=/data/other/'` for a second source whose text column is named `content`. Quote the whole mapping. Add `--id-col id` if all files have a stable string ID you want in the results. The default text column is `text`.

- **Decisions:** `runs/first/out/original/sample.parquet` and `runs/first/out/copy/sample.parquet` have one row per original row. Keep rows where `keep` is true. `exact_dup` marks exact group membership and can also be true on a survivor.
- **Counts:** use `summary.json` for overall and per-source retention. Check stage completion before consuming the result. Resume with `./corpus-kit dedup all --run runs/first`.
- **Clean text:** use the [FineWeb walkthrough](https://github.com/dongs0104/corpus-kit/blob/main/docs/fineweb.md) to prepare an exportable pool and write retained Parquet. Pass those text files to `corpus-kit tokenizer`, never the decision files.

## What changes in each stage?

| Setting | default | marin | v6 |
| --- | --- | --- | --- |
| Exact identity | BLAKE2b-64 of lowercased, trimmed, whitespace-collapsed text | XXH3-128 of raw UTF-8 | Same as Marin |
| Fuzzy input | Lowercase, digit runs folded to 0, punctuation separates words | CleanText lowercases, removes ASCII punctuation, collapses whitespace, keeps digits | Same as Marin |
| Windows | 5 words, shorter texts get exact matching only | 5 characters, one whole window for shorter nonempty text | Same as Marin |
| Fuzzy character limit | Unlimited by default | First 500,000 characters | First 500,000 characters |
| Sketch | 112 permutations, 32 bits | 286 permutation minima, 64 bits | 286 one-permutation hashing (OPH) slots, 64 bits |
| Band layout | 14 bands × 8 rows | 26 × 11 | 26 × 11 |
| Candidate verification | Matching band and at least 79 of 112 signature entries at the default 0.70 | A band collision connects candidates. Verify actual text in each component. | Same verifier as Marin. OPH can propose different pairs. |
| Selection | One winner per connected component. Source priority, then longer text, then smaller global ID. | First raw exact copy by source, file and row. Fuzzy candidates are considered longest first, breaking ties by raw hash. Multiple survivors possible. | Same as Marin plus exact-only exemptions |
| Blank documents | Kept independently | Dropped | Dropped |
| Automatic exemptions | None | None | 16 configured domain/dataset prefixes in `bucket` |

### Why can two settings disagree?

**Default** estimates resemblance from matching signature slots. If A matches B and B matches C, all three can join one component even if A and C differ. Add `--rep-verify` to compare members against surviving representatives. Use `--digits keep` to preserve numbers in fuzzy windows. The normalized exact hash already preserves them.

**Marin** checks whether a surviving document covers at least 75% of the candidate's unique casefolded whitespace word triples. A short passage can therefore be removed in favor of a longer article containing it. With one or two words, the verifier uses a single gram. Text with no words cannot lose by containment. Candidate generation still happens first. Raising `--text-cont` makes this stage stricter. Changing `--min-sim` does not tune Marin's LSH-only candidate edges.

**V6** changes the sketch and adds source exceptions. For example, `science/marin-hero::biocorpus/en` matches an [exempt prefix](https://github.com/dongs0104/corpus-kit/blob/main/tierdata-rs/src/dedup/v6_exempt.txt), so the map stage emits only an exact key. Exact copies can still be dropped. Ordinary `web/fineweb/en` has no such exemption. To isolate exemptions from sketch changes, compare `--profile marin` with `--profile v6 --minhash perm`. Supplying an explicit exemption column replaces the built-in list.

### Boundaries and tuning

- Both Marin profiles restrict verification for large components. Above 256 candidates the verifier uses bounded probes and a shortlist. Very large components can be split before verification. Their output can differ from an exhaustive comparison. See [verification limits](https://github.com/dongs0104/corpus-kit/blob/main/docs/reference.md#marin-profile-and-input-filters).
- For Korean, Chinese, Japanese and Thai, character windows often give more candidates than whitespace word windows. Marin's final containment check still uses word triples. Test on your own segmentation. `--shingle auto` changes candidate windows by script.
- Both Marin profiles reject explicit `--digits`, `--lsh` and `--sig-bits`. They preserve digits automatically. `--keep-blank` overrides their blank policy. `--id-col` carries an identifier. Only `--exact-key id` changes exact identity to that identifier.
- The optional map switch `--seq-guard on` bypasses fuzzy matching for qualifying sequence-like text. It is off by default. Export's `--seq-guard tag` instead annotates kept rows. No profile enables a quality classifier, paragraph removal or evaluation index by itself.

## Reproduce the differences

The bundled fixture uses 11 synthetic rows with explicit IDs. From an archive with PyArrow installed, run

```bash
python compare_profiles.py --worker ./tierdata-rs
```

From source use `python examples/compare_profiles.py` after building tierdata-rs. These are the checked results for this fixture.

| Profile | Kept | Removed IDs |
| --- | ---: | --- |
| default | 7 | copy, year_b, short_b, korean_copy |
| marin | 6 | copy, short_b, blank, korean_copy, study |
| v6 | 7 | copy, short_b, blank, korean_copy |

All profiles remove an exact English copy and an exact Korean copy. The short pair differs in case and whitespace. Default folds the numbers in two reports, while Marin and V6 retain both. Marin removes a shorter study in favor of a longer version. V6 keeps both studies in the exempt bucket. Default and V6 keep the same count but disagree on **which** rows survive.

## Compare a real shard

```bash
for profile in default marin v6; do
  ./corpus-kit dedup all --sources 'web=/data/pilot/*.parquet' \
    --profile "$profile" --run "runs/pilot-$profile" --id-col id --threads 8
done
```

Use identical inputs and source order. Compare kept IDs per source and inspect disagreements. In a checkout with NumPy and PyArrow, run `python tierdata-rs/scripts/dedup_compare.py runs/pilot-marin runs/pilot-v6 --procs 2`. It exits nonzero when decisions or compared statistics differ. A higher removal rate alone is not evidence of better data.
