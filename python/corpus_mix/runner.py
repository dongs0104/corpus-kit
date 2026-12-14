"""Render a scheduler-independent command and optionally a Slurm job. Never submit."""
import json
import re
import shlex
import shutil

from .common import digest, fresh, write


def render(args):
    plan = json.loads(args.plan.read_text())
    if plan.get("format_version") != 1 or not plan["megatron_args"]:
        raise ValueError("Unsupported training plan")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
        raise ValueError("Invalid job name")
    if not re.fullmatch(r"(?:[0-9]+-)?[0-9]+:[0-5][0-9]:[0-5][0-9]", args.time):
        raise ValueError("Use [days-]HH:MM:SS")
    if min(args.nodes, args.cpus) < 1 or args.gpus < 0:
        raise ValueError("Invalid resources")
    command = args.command
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        raise ValueError("Supply a training entrypoint after --")
    if args.backend == "local" and args.nodes != 1:
        raise ValueError("Local rendering only supports one node")
    with fresh(args.out) as out:
        shutil.copyfile(args.plan, out / "training-plan.json")
        write(out / "job.json", dict(backend=args.backend, name=args.name, nodes=args.nodes,
              cpus_per_node=args.cpus, gpus_per_node=args.gpus, time=args.time,
              plan_sha256=digest(args.plan), command=command))
        launch = out / "launch.sh"
        launch.write_text("#!/usr/bin/env bash\nset -euo pipefail\n"
                          'export CORPUS_PLAN="$(cd "$(dirname "$0")" && pwd)/training-plan.json"\n'
                          + "exec " + shlex.join(command + plan["megatron_args"]) + "\n")
        launch.chmod(0o755)
        if args.backend == "slurm":
            sbatch = out / "job.sbatch"
            lines = ["#!/usr/bin/env bash", f"#SBATCH --job-name={args.name}",
                     f"#SBATCH --nodes={args.nodes}", "#SBATCH --ntasks-per-node=1",
                     f"#SBATCH --cpus-per-task={args.cpus}", f"#SBATCH --time={args.time}"]
            if args.gpus:
                lines.append(f"#SBATCH --gpus-per-node={args.gpus}")
            # Translate scheduler variables at the boundary, once per allocated node.
            lines.extend(["set -euo pipefail",
                          'hosts=$(scontrol show hostnames "$SLURM_JOB_NODELIST")',
                          'export MASTER_ADDR="${hosts%%$\'\\n\'*}"',
                          'export MASTER_PORT="${MASTER_PORT:-$((20000 + SLURM_JOB_ID % 20000))}"',
                          'export NNODES="$SLURM_JOB_NUM_NODES"',
                          f"export GPUS_PER_NODE={args.gpus}",
                          """exec srun --kill-on-bad-exit=1 bash -c 'export NODE_RANK="$SLURM_NODEID"; exec bash "$1"' _ """ +
                          shlex.quote(str(args.out.resolve() / "launch.sh"))])
            sbatch.write_text("\n".join(lines) + "\n")
