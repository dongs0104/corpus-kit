import argparse
from pathlib import Path

from . import planning, runner


def main():
    cli = argparse.ArgumentParser(prog="corpus-kit mix")
    commands = cli.add_subparsers(dest="action", required=True)

    def command(name, help_text, *paths):
        parser = commands.add_parser(name, help=help_text)
        for key in paths:
            parser.add_argument("--" + key, type=Path, required=True)
        return parser

    train = command("train", "Train a supervised fastText classifier", "input", "out")
    train.add_argument("--epochs", type=int, default=10)
    route_cmd = command("route", "Group by existing cluster or fastText class", "input", "out")
    origin = route_cmd.add_mutually_exclusive_group(required=True)
    origin.add_argument("--model", type=Path)
    origin.add_argument("--column")
    route_cmd.add_argument("--pairs", type=Path, help="JSONL mapping inputs to ordered label shards")
    route_cmd.add_argument("--max-topics", type=int, default=4096)
    idx = command("index", "Partition region hashes for bounded Rust reduction", "input", "out")
    idx.add_argument("--stage", choices=["map", "reduce", "all"], default="all")
    for param, default in [("min-chars", 80), ("span-words", 0), ("workers", 1),
                           ("rank", 0), ("partitions", 16), ("memory-mib", 128)]:
        idx.add_argument("--"+param, type=int, default=default)
    ann = command("annotate", "Count paragraph and span occurrences and optionally score text", "input", "out")
    ann.add_argument("--min-chars", type=int, help="Default 80 or use the index setting")
    ann.add_argument("--span-words", type=int, help="Sliding window width in words, 0 disables")
    ann.add_argument("--index", type=Path, help="Use precomputed region settings and counts")
    ann.add_argument("--model", type=Path)
    ann.add_argument("--label", default="__label__good")
    build = command("build", "Apply policies and write Parquet plus an audit", "input", "attributes", "out")
    for kind, default in (("paragraph", "tag"), ("span", "keep")):
        build.add_argument("--" + kind, choices=["keep", "tag", "remove", "drop"], default=default)
    build.add_argument("--min-quality", type=float)
    build.add_argument("--min-frequency", type=int, default=2)
    build.add_argument("--min-remaining", type=int, default=1)
    build.add_argument("--replacement", default="")
    plan = command("plan", "Allocate an auto or manual blend", "config", "out")
    plan.add_argument("--tokenize", action="store_true", help="Run pt-tok for configured Parquet inputs first")
    command("validate", "Recompute and check a training plan", "config", "plan")
    command("track", "Compare committed token counts with a plan", "plan", "log")
    render = command("render", "Write a launcher and optional Slurm script without submitting", "plan", "out")
    render.add_argument("--backend", choices=["local", "slurm"], default="slurm")
    render.add_argument("--name", default="corpus-kit")
    render.add_argument("--nodes", type=int, default=1)
    render.add_argument("--gpus", type=int, default=0, help="GPUs per node")
    render.add_argument("--cpus", type=int, default=8, help="CPUs per node")
    render.add_argument("--time", default="01:00:00")
    render.add_argument("command", nargs=argparse.REMAINDER)
    args = cli.parse_args()
    try:
        if args.action == "route":
            from .route import route
            return route(args)
        if args.action == "index":
            from .region_index import index
            return index(args)
        if args.action == "annotate":
            if args.index and (args.min_chars is not None or args.span_words is not None):
                raise ValueError("Set --min-chars and --span-words at index creation only")
            args.min_chars = 80 if args.min_chars is None else args.min_chars
            args.span_words = 0 if args.span_words is None else args.span_words
        if args.action in ("train", "annotate", "build"):
            from . import attributes, mixer
            return dict(train=attributes.train, annotate=attributes.annotate, build=mixer.build)[args.action](args)
        if args.action == "render":
            return runner.render(args)
        getattr(planning, args.action)(args)
    except (OSError, ImportError, ValueError, TypeError, KeyError, ArithmeticError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
