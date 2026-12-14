# Compare training mixtures in TensorBoard

Export one snapshot per run. Any TensorBoard reader can overlay runs by tag.
A separate evaluation reader can use the final checkpoint's `results.json`.
The exporter runs locally with Python 3.11+ and TensorBoard. It needs no
training framework, account or server.

## Try the four-step example

Start with the [mixer demo](mixer.md) in `runs/example`. From a checkout run

```bash
python -m pip install tensorboard
./scripts/corpus-kit experiments export \
  --plan runs/example/plan/training-plan.json \
  --log examples/canary_events.jsonl \
  --axis tokens --out runs/tb/baseline
tensorboard --logdir runs/tb
```

In a Linux archive containing this command use `./corpus-kit` and
`canary_events.jsonl` at the archive root. Open TensorBoard's Scalars view.
The example contains **invented measurements**. At 256 tokens the science
share is 177/256. The repeat group falls from 7/10 to 5/10 correct, a
0.20 drop in hit rate. These numbers test the export format only.

## Log from the trainer

Use the same JSONL as `mix track`. After each successful optimizer update,
reduce actual per-source token counts across the global batch and have one
writer append a line. Exclude retries. After resuming, keep one record per
committed step in ascending order starting at 1. For example

```json
{"step":1,"tokens":{"science":44,"algebra":20},"metrics":{"loss":3.2},"canary":{"repeat":{"probes":10,"hits":1,"mean_logprob":-4.2}}}
```

* Supply counts for this step only. They must add up to
  `seq_length * global_batch_size`. Missing sources contribute zero.
* `metrics` is optional. Use finite scalar values and public metric names.
  `train/tokens` is cumulative. `mix/<source>/` includes cumulative tokens,
  realized fraction, target fraction, epochs and an over-capacity flag.
* `canary` is optional. Supply aggregate exact-match counts for fixed probe
  groups only on evaluation steps. Keep prompts, answers and example IDs out
  of this log. Use the same probes and scoring procedure every time. The
  exporter checks group size but cannot verify probe identity. Optional
  `mean_logprob` is the mean log probability of the expected answer.
  `drop_from_peak` measures a change in group accuracy. Tracking individual
  forgotten examples requires separate per-example evaluation.
* Use public labels for the output basename, sources, groups and metrics.
  Those labels appear in the export. Input paths and plan arguments are
  omitted. Review labels and aggregate results before sharing them.

## Compare runs

Export each plan and its own log into a fresh sibling directory such as
`runs/tb/blend-b`. Use the same axis for every run. The default is optimizer
step. Use `--axis tokens` for different global batch sizes and compare at
shared token counts. TensorBoard wall time records export time. Scalar values
use float32, so use the JSON snapshot for exact final integer counts.

For a canary study, keep a never-inserted control group and compare single,
repeated and paraphrased exposures of fictional facts. Count actual exposures
after filtering and sampling. Keep model, tokenizer, budget, evaluation
schedule and decoding fixed. Repeat across seeds. Compare validation loss
alongside hit rates to distinguish improved task performance from recall.
The exporter consumes trainer measurements. It does not inject examples,
train models or run probes.

Each output directory contains `events.out.tfevents.*` and `results.json`.
The latter maps task names to numeric metrics under `results` and includes
the run label, step, token count and axis under `config`. It includes only
measurements from the last committed step. Earlier evaluations stay in
TensorBoard. Existing directories are never overwritten.
