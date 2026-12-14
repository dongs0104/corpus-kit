"""Write a portable snapshot of one training run."""
import argparse
import json
import math
from pathlib import Path
import re
import time

from .common import fresh, write
from .planning import committed_steps, keys, positive


def label(name):
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,95}", name):
        raise ValueError("Use short public labels with letters, digits, dots, underscores or hyphens")
    return name


def scalar(value):
    if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 3.40282346e38:
        raise ValueError("Expected a finite TensorBoard scalar")
    return value


def summarize(row, sources, totals, cohorts):
    keys(row, "step tokens metrics canary")
    total = sum(totals.values())
    results = {"train": {"tokens": total}}
    for key, value in row.get("metrics", {}).items():
        if key in ("tokens", "alias") or "stderr" in key:
            raise ValueError("Reserved metric name")
        results["train"][label(key)] = scalar(value)
    for name, src in sources.items():
        count = totals[name]
        results["mix/" + label(name)] = dict(
            tokens=count, fraction=count / total, target_fraction=scalar(src["fraction"]),
            epochs=count / positive(src["available_tokens"], "available_tokens"),
            over_capacity=int(count > src["capacity"]))
    for group, obs in row.get("canary", {}).items():
        keys(obs, "hits probes mean_logprob")
        n = positive(obs["probes"], "probes")
        hits = obs["hits"]
        if type(hits) is not int or not 0 <= hits <= n:
            raise ValueError("Expected 0 <= hits <= probes")
        previous_n, peak = cohorts.get(group, (n, 0))
        if n != previous_n:
            raise ValueError("Keep the same probe cohort across checkpoints")
        rate = hits / n
        peak = max(peak, rate)
        cohorts[group] = n, peak
        stats = dict(probes=n, hits=hits, hit_rate=rate, drop_from_peak=peak-rate)
        if "mean_logprob" in obs:
            stats["mean_logprob"] = scalar(obs["mean_logprob"])
            if stats["mean_logprob"] > 0:
                raise ValueError("Log probability must be nonpositive")
        results["canary/" + label(group)] = stats
    return results


def export(args):
    try:
        from tensorboard.compat.proto.event_pb2 import Event
        from tensorboard.compat.proto.summary_pb2 import Summary
        from tensorboard.summary.writer.record_writer import RecordWriter
    except ImportError as exc:
        raise ValueError("Install tensorboard to use experiments export") from exc

    cfg = json.loads(args.plan.read_text())
    totals = {label(k): 0 for k in cfg["sources"]}
    cohorts = {}
    step = 0
    with fresh(args.out) as stage:
        name = label(args.out.name)
        # Avoid embedding the machine hostname in the event filename.
        with (stage / f"events.out.tfevents.{int(time.time())}.corpus-kit").open("wb") as stream:
            writer = RecordWriter(stream)
            writer.write(Event(wall_time=time.time(), file_version="brain.Event:2").SerializeToString())
            for row in committed_steps(cfg, args.log, totals):
                step = row["step"]
                results = summarize(row, cfg["sources"], totals, cohorts)
                values = [Summary.Value(tag=f"{task}/{key}", simple_value=scalar(value))
                          for task, metrics in results.items() for key, value in metrics.items()]
                axis = step if args.axis == "step" else sum(totals.values())
                event = Event(wall_time=time.time(), step=axis, summary=Summary(value=values))
                writer.write(event.SerializeToString())
        if not step:
            raise ValueError("Empty training log")
        config = dict(model_name=name, step=step, tokens=sum(totals.values()), axis=args.axis)
        write(stage / "results.json", dict(config=config, results=results))
    print(f"{name} exported {step} steps and {sum(totals.values())} tokens to {args.out}")


def main():
    cli = argparse.ArgumentParser(prog="corpus-kit experiments")
    commands = cli.add_subparsers(required=True)
    parser = commands.add_parser("export", help="Write TensorBoard events and final-step results.json")
    parser.add_argument("--plan", type=Path, required=True, help="Mixer training-plan.json")
    parser.add_argument("--log", type=Path, required=True, help="One committed global step per JSONL line")
    parser.add_argument("--out", type=Path, required=True, help="New directory whose basename labels the run")
    parser.add_argument("--axis", choices=["step", "tokens"], default="step")
    args = cli.parse_args()
    try:
        export(args)
    except (OSError, KeyError, AttributeError, TypeError, OverflowError, ValueError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
