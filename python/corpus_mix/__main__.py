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
    ann = command("annotate", "Count paragraph and span occurrences and optionally score text", "input", "out")
    ann.add_argument("--min-chars", type=int, default=80)
    ann.add_argument("--span-words", type=int, default=0, help="Sliding window width in words, 0 disables")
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
