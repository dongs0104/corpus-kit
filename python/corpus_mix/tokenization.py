"""High-level Parquet interface to the bundled pt-tok worker."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import pt_tokenize as driver

from .common import files


def settings(tokenizer, eod, threads, key):
    tokenizer = Path(driver.tokenizer_file(str(tokenizer))).resolve(strict=True)
    if not eod:
        config = tokenizer.with_name("tokenizer_config.json")
        value = json.loads(config.read_text()).get("eos_token") if config.exists() else None
        eod = value.get("content") if isinstance(value, dict) else value
    if not isinstance(eod, str) or not eod:
        raise ValueError("Pass --eod or supply eos_token in tokenizer_config.json")
    if type(threads) is not int or threads <= 0 or not key:
        raise ValueError("Expected positive threads and a text column name")
    return tokenizer, eod, threads, key


def tokenize(source, out, options, run):
    tokenizer, eod, threads, key = options
    source, out = source.resolve(strict=True), out.resolve()
    if source.is_relative_to(out) or out.is_relative_to(source):
        raise ValueError("Use separate input and token directories")
    paths = files(source) if source.is_dir() else [source]
    if any(p.suffix != ".parquet" for p in paths):
        raise ValueError("Expected Parquet inputs")
    # One whole-file task per shard keeps the direct path free of PyArrow.
    spec = argparse.Namespace(out=str(out), src=[str(source)], chunk_gb=0, parquet_chunk_mb=0, max_docs=0)
    tasks = driver.make_tasks([str(p) for p in paths], spec)
    expected = {Path(t["prefix"] + ".manifest.json") for t in tasks}
    if len(expected) != len(paths) or set(out.rglob("*.manifest.json")) - expected:
        raise ValueError(f"Unexpected or colliding token prefixes. Choose a fresh directory: {out}")
    if run:
        binary = driver.find_pt_tok()
        if not binary:
            raise ValueError("Build pt-tok or set PT_TOK_BIN to the worker executable")
        result = subprocess.run([sys.executable, driver.__file__, "--engine", "rust", "--pt-tok", binary,
                                 "--parquet-only", "--src", source, "--out", out, "--tokenizer", tokenizer, "--eod", eod,
                                 "--procs", str(threads), "--key", key, "--parquet-chunk-mb", "0"])
        if result.returncode:
            raise ValueError(f"pt-tok failed for {source}")
    driver._dir.clear()
    sha = driver.tok_sha(str(tokenizer))
    if any(not driver.done(t, sha, key, eod=eod) for t in tasks):
        raise ValueError(f"Incomplete or stale token inventory for {source}. Run mix plan --tokenize")
    return len(tasks)


def prepare(path, config, run=False):
    options = config.get("tokenizer")
    inputs = [s for s in config["sources"].values() if "input" in s]
    if not inputs:
        if run or options:
            raise ValueError("Set input and tokens on at least one source")
        return
    if not isinstance(options, dict) or set(options) - {"path", "eod", "threads", "key"}:
        raise ValueError("Expected tokenizer settings: path, eod, threads, key")
    opts = settings(path.parent / options["path"], options.get("eod"), options.get("threads", 4),
                    options.get("key", "text"))
    destinations = [(path.parent / s["tokens"]).resolve() for s in config["sources"].values()]
    for i, dest in enumerate(destinations):
        if any(dest.is_relative_to(other) or other.is_relative_to(dest) for other in destinations[:i]):
            raise ValueError("Token directories must be disjoint")
    for s in inputs:
        tokenize(path.parent / s["input"], path.parent / s["tokens"], opts, run)


def main():
    cli = argparse.ArgumentParser(prog="corpus-kit tokenizer", description=__doc__)
    cli.add_argument("--input", "--src", type=Path, required=True, help="Parquet file or directory")
    cli.add_argument("--out", "--output", type=Path, required=True, help="Directory for Megatron prefixes")
    cli.add_argument("--tokenizer", type=Path, required=True, help="Local tokenizer.json or model directory")
    cli.add_argument("--eod", help="End token, defaults to tokenizer_config.json eos_token")
    cli.add_argument("--threads", "--procs", type=int, default=4)
    cli.add_argument("--key", default="text")
    args = cli.parse_args()
    try:
        opts = settings(args.tokenizer, args.eod, args.threads, args.key)
        count = tokenize(args.input, args.out, opts, True)
        print(f"Verified {count} token prefixes in {args.out}")
    except (OSError, ValueError, KeyError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
