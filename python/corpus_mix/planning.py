"""Allocate integer training-token targets subject to per-source exposure limits."""
from decimal import Decimal
import json
from pathlib import Path
import shlex
import struct

from .common import digest, fresh, write

D = Decimal


def positive(value, key):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{key} must be a positive integer")
    return value


def number(value, key):
    x = D(str(value))
    if not x.is_finite() or x < 0:
        raise ValueError(f"Invalid {key}")
    return x


def keys(config, allowed):
    extra = set(config) - set(allowed.split())
    if extra:
        raise ValueError(f"Unknown settings: {sorted(extra)}")


def allocate(total, weights, caps):
    """Water-fill saturated sources, then apportion integer remainders by name."""
    result = {k: 0 for k in weights}
    active = sorted(k for k in weights if weights[k] > 0 and caps[k] > 0)
    capacity = sum(caps[k] for k in active)
    if total > capacity:
        raise ValueError(f"Token budget exceeds usable capacity by {total-capacity} tokens")
    while total:
        norm = sum(weights[k] for k in active)
        ideal = {k: total * weights[k] / norm for k in active}
        full = [k for k in active if ideal[k] >= caps[k]]
        if full:
            for k in full:
                result[k] = caps[k]
                total -= caps[k]
            active = [k for k in active if not result[k]]
            continue
        for k in active:
            result[k] = int(ideal[k])
            total -= result[k]
        for k in sorted(active, key=lambda k: (result[k] - ideal[k], k))[:total]:
            result[k] += 1
        break
    return result


def check_index(prefix, m):
    idx, data = Path(prefix + ".idx"), Path(prefix + ".bin")
    with idx.open("rb") as f:
        magic, version, dtype, n, docs = struct.unpack("<9sQBQQ", f.read(34))
        if (magic != b"MMIDIDX\0\0" or version != 1 or dtype not in (4, 8)
                or n != m["docs"] or docs != n + 1 or idx.stat().st_size != 34 + 12*n + 8*docs):
            raise ValueError(f"Invalid Corpus Kit index: {prefix}")
        width = 2 if dtype == 8 else 4
        end = 0
        if n:
            f.seek(34 + (n-1)*4)
            length, = struct.unpack("<i", f.read(4))
            f.seek(34 + 4*n + (n-1)*8)
            pointer, = struct.unpack("<q", f.read(8))
            end = pointer + length*width
        if end != m["tokens"]*width or end != data.stat().st_size:
            raise ValueError(f"Token count mismatch: {prefix}")
    return dtype


def make_plan(path, tokenize=False):
    import yaml
    cfg = yaml.safe_load(path.read_text())
    keys(cfg, "target_tokens seq_length global_batch_size seed mode alpha sources tokenizer weights_file")
    target, seq, batch = [positive(cfg[k], k) for k in ("target_tokens", "seq_length", "global_batch_size")]
    if target % (seq*batch):
        raise ValueError(f"target_tokens must be a multiple of {seq*batch} (tokens per step)")
    seed = positive(cfg.get("seed", 42), "seed")
    mode = cfg.get("mode", "auto")
    alpha = number(cfg.get("alpha", 0.5), "alpha")
    if mode not in ("auto", "manual") or alpha > 1:
        raise ValueError("Expected auto or manual and alpha in [0,1]")
    weights_hash = None
    if "weights_file" in cfg:
        weights_path = path.parent / cfg["weights_file"]
        weights_hash = digest(weights_path)
        external = json.loads(weights_path.read_text())
        if mode != "manual" or external["mode"] != mode or set(external["sources"]) != set(cfg["sources"]):
            raise ValueError("External weights require manual mode and matching sources")
        for name, spec in cfg["sources"].items():
            if "weight" in spec:
                raise ValueError("Choose either inline weights or weights_file")
            spec["weight"] = external["sources"][name]["weight"]
    from .tokenization import prepare
    prepare(path, cfg, run=tokenize)
    sources, weights, caps = {}, {}, {}
    used, encoders = set(), set()
    for name, spec in sorted(cfg["sources"].items()):
        keys(spec, "input tokens max_epochs weight multiplier quality_report")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Expected nonempty source names")
        directory = (path.parent / spec["tokens"]).resolve()
        shards = {}
        inputs = {}
        for manifest in sorted(directory.rglob("*.manifest.json")):
            m = json.loads(manifest.read_text())
            prefix = str(manifest.resolve()).removesuffix(".manifest.json")
            if prefix in used:
                raise ValueError(f"Repeated prefix {prefix}")
            used.add(prefix)
            dtype = check_index(prefix, m)
            inputs[Path(m["src"]).resolve()] = m["src_size"]
            if not m["tokens"]:
                continue
            encoders.add((m["tokenizer_sha"], m["eod"], dtype))
            shards[prefix] = dict(tokens=positive(m["tokens"], "tokens"), docs=m["docs"],
                                  manifest_sha256=digest(manifest))
        size = sum(s["tokens"] for s in shards.values())
        if not size:
            raise ValueError(f"No usable tokens in {directory}")
        epochs = number(spec.get("max_epochs", 1), "max_epochs")
        caps[name] = int(epochs * size)
        quality = D(1)
        report_hash = None
        if mode == "auto":
            if "weight" in spec:
                raise ValueError("Use multiplier in auto mode or weight in manual mode")
            if "quality_report" in spec:
                report = path.parent / spec["quality_report"]
                report_hash = digest(report)
                stats = json.loads(report.read_text())
                expected = {(report.parent / "data" / name).resolve(): part["size"]
                            for name, part in stats["outputs"].items()}
                if expected != inputs:
                    raise ValueError(f"Quality report does not match token inputs for {name}")
                if stats["mean_quality"] is None:
                    raise ValueError("Score with fastText before using quality_report")
                quality = number(stats["mean_quality"], "mean_quality")
                if quality > 1:
                    raise ValueError("Quality must be in [0,1]")
            weights[name] = D(size)**alpha * quality * number(spec.get("multiplier", 1), "multiplier")
        else:
            if "multiplier" in spec or "quality_report" in spec:
                raise ValueError("Manual mode only accepts weight")
            weights[name] = number(spec["weight"], "weight")
        sources[name] = dict(available_tokens=size, capacity=caps[name], quality=float(quality),
                             report_sha256=report_hash, shards=shards)
    if len(encoders) != 1:
        raise ValueError("Use one tokenizer, EOD and token dtype across nonempty sources")
    alloc = allocate(target, weights, caps)
    argv = ["--seq-length", str(seq), "--global-batch-size", str(batch), "--train-iters",
            str(target//(seq*batch)), "--seed", str(seed), "--split", "100,0,0", "--data-path"]
    for name, source in sources.items():
        total = alloc[name]
        source.update(planned_tokens=total, fraction=total/target, planned_epochs=total/source["available_tokens"])
        shards = source["shards"]
        sizes = {p: D(s["tokens"]) for p, s in shards.items()}
        amounts = allocate(total, sizes, {p: total for p in sizes})
        for prefix, count in amounts.items():
            shards[prefix]["planned_tokens"] = count
            if count:
                argv.extend([str(count), prefix])
    sha, eod, dtype = encoders.pop()
    result = dict(format_version=1, config_sha256=digest(path), mode=mode, seed=seed, tokenizer_sha=sha,
                eod=eod, dtype=dtype, target_tokens=target, seq_length=seq, global_batch_size=batch,
                train_iters=target//(seq*batch), sources=sources, megatron_args=argv)
    if weights_hash:
        result["weights_sha256"] = weights_hash
    return result


def plan(args):
    with fresh(args.out) as out:
        result = make_plan(args.config, args.tokenize)
        write(out / "training-plan.json", result)
        (out / "megatron.args").write_text(shlex.join(result["megatron_args"]) + "\n")
    for name, s in result["sources"].items():
        print(f"{name} {s['planned_tokens']:,} tokens {s['fraction']:.2%} {s['planned_epochs']:.4f} epochs")


def validate(args):
    if make_plan(args.config) != json.loads(args.plan.read_text()):
        raise ValueError("Plan differs from the current config or token inventory")
    print("Plan matches the config, manifests and index sizes")


def committed_steps(cfg, log, totals):
    batch = cfg["seq_length"] * cfg["global_batch_size"]
    with log.open() as stream:
        for step, line in enumerate(stream, 1):
            row = json.loads(line)
            if type(row["step"]) is not int or row["step"] != step or step > cfg["train_iters"]:
                raise ValueError("Expected consecutive committed steps starting at 1")
            for name, value in row["tokens"].items():
                if name not in totals or type(value) is not int or value < 0:
                    raise ValueError("Invalid source or token count")
                totals[name] += value
            if sum(row["tokens"].values()) != batch:
                raise ValueError("Expected one complete global batch")
            yield row


def track(args):
    cfg = json.loads(args.plan.read_text())
    totals = {k: 0 for k in cfg["sources"]}
    step = 0
    for row in committed_steps(cfg, args.log, totals):
        step = row["step"]
    result = {}
    for name, count in totals.items():
        s = cfg["sources"][name]
        result[name] = dict(consumed=count, epochs=count/s["available_tokens"],
                            target=s["planned_tokens"], exceeded_capacity=count > s["capacity"])
    print(json.dumps(dict(steps=step, sources=result), indent=2))
