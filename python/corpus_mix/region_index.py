"""Partitioned exact region counts. One immutable map per input and one reducer per partition."""
from contextlib import ExitStack
import hashlib
import json
import mmap
import os
import subprocess
import sys

from .common import digest, files, fresh, write

KINDS = ("paragraph", "span")
WIDTH = 41  # kind byte, SHA-256 digest, little endian u64 count


def binary(kind, key):
    return bytes([KINDS.index(kind)]) + bytes.fromhex(key)


def map_file(path, dst, spec):
    from .attributes import batches, regions
    before = digest(path)
    n = spec["partitions"]
    with fresh(dst) as tmp:
        with ExitStack() as stack:
            streams = [stack.enter_context((tmp / str(i)).open("wb")) for i in range(n)]
            for batch in batches(path):
                for row in batch:
                    for kind, _, _, key in regions(row["text"], spec["min_chars"], spec["span_words"]):
                        k = binary(kind, key)
                        streams[k[1] % n].write(k)
        if digest(path) != before:
            raise ValueError("Input changed during map")
        blocks = []
        with (tmp / "pack").open("wb") as out:
            for i in range(n):
                p = tmp / str(i)
                start = out.tell()
                h = hashlib.sha256()
                with p.open("rb") as src:
                    while buf := src.read(1 << 20):
                        h.update(buf)
                        out.write(buf)
                blocks.append([start, out.tell() - start, h.hexdigest()])
                p.unlink()
        write(tmp / "map.json", dict(spec=spec, sha256=before, blocks=blocks))


def read_maps(root, names):
    records, specs = [], []
    for i, name in enumerate(names):
        data = json.loads((root / "map" / str(i) / "map.json").read_text())
        if data["spec"]["file"] != name:
            raise ValueError("Mismatched map shard")
        records.append(dict(file=name, sha256=data["sha256"]))
        specs.append(data["spec"])
    return records, specs


def reduce_part(root, part, meta, memory):
    with fresh(root / "reduce" / str(part)) as tmp:
        cmd = [os.environ.get("TIERDATA_RS", "tierdata-rs"), "region-reduce", tmp, str(memory)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            with proc.stdin as sink:
                for i in range(len(meta["records"])):
                    base = root / "map" / str(i)
                    info = json.loads((base / "map.json").read_text())
                    pos, remaining, expected = info["blocks"][part]
                    h = hashlib.sha256()
                    with (base / "pack").open("rb") as src:
                        src.seek(pos)
                        while remaining:
                            buf = src.read(min(remaining, 1 << 20))
                            if not buf:
                                raise ValueError("Truncated region map")
                            h.update(buf)
                            sink.write(buf)
                            remaining -= len(buf)
                    if h.hexdigest() != expected:
                        raise ValueError("Corrupt region map")
            report = proc.stdout.read()
            if proc.wait():
                raise ValueError("Rust region reducer failed")
        # Each partition has its own Bloom filter. Always confirm positives against the full key.
        path = tmp / "keys"
        bits = bytearray(min(memory << 20, max(1, 2 * (path.stat().st_size // WIDTH))))
        with path.open("rb") as f:
            while row := f.read(WIDTH):
                for bit in positions(row, len(bits)*8):
                    bits[bit >> 3] |= 1 << (bit & 7)
        (tmp / "bloom").write_bytes(bits)
        write(tmp / "counts.json", dict(counts=json.loads(report), keys=digest(path),
              bloom=digest(tmp / "bloom"), manifest=identity(meta)))


def positions(key, size):
    a = int.from_bytes(key[2:10], "little")
    b = int.from_bytes(key[10:18], "little") | 1
    return ((a + i*b) % size for i in range(7))


def identity(meta):
    return hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()


def index(args):
    root = args.out
    paths = files(args.input)
    names = [str(p.relative_to(args.input)) for p in paths]
    if not 0 <= args.rank < args.workers or not 1 <= args.partitions <= 256:
        raise ValueError("Invalid rank, worker count or partitions")
    if args.min_chars < 1 or args.span_words < 0 or not 1 <= args.memory_mib <= 65536:
        raise ValueError("Invalid length or sort buffer size")
    if args.stage == "all" and args.workers != 1:
        raise ValueError("Use distinct map and reduce stages for multiple workers")
    config = dict(version=1, partitions=args.partitions, min_chars=args.min_chars,
                  span_words=args.span_words, files=names, unicode=sys.version_info.minor)
    # Bind the run to one manifest before any worker publishes a task.
    try:
        with fresh(root / "manifest") as tmp:
            write(tmp / "config.json", config)
    except (OSError, ValueError):
        if json.loads((root / "manifest/config.json").read_text()) != config:
            raise ValueError("Index settings or shard list changed")
    specs = [dict(file=name, **{k:v for k,v in config.items() if k != "files"}) for name in names]
    if args.stage in ("map", "all"):
        for i in range(args.rank, len(paths), args.workers):
            dst = root / "map" / str(i)
            if dst.exists():
                old = json.loads((dst / "map.json").read_text())
                if old["spec"] != specs[i] or old["sha256"] != digest(paths[i]):
                    raise ValueError("Changed input on resume")
            else:
                map_file(paths[i], dst, specs[i])
    if args.stage in ("reduce", "all"):
        records, actual = read_maps(root, names)
        if actual != specs:
            raise ValueError("Incompatible maps")
        meta = dict(config=config, records=records)
        for part in range(args.rank, args.partitions, args.workers):
            dst = root / "reduce" / str(part)
            if dst.exists():
                verify(dst, identity(meta))
            else:
                reduce_part(root, part, meta, args.memory_mib)


def verify(base, manifest):
    stats = json.loads((base / "counts.json").read_text())
    if stats["manifest"] != manifest or any(digest(base / k) != stats[k] for k in ("keys", "bloom")):
        raise ValueError("Index does not match manifest or is corrupt")
    return stats["counts"]


class Index:
    def __init__(self, root, names, stack):
        config = json.loads((root / "manifest/config.json").read_text())
        if config["version"] != 1 or names != config["files"] or config["unicode"] != sys.version_info.minor:
            raise ValueError("Index input list or Python version mismatch")
        self.records, specs = read_maps(root, names)
        expected = {k:v for k,v in config.items() if k != "files"}
        if any(spec != dict(file=name, **expected) for spec,name in zip(specs,names,strict=True)):
            raise ValueError("Index map settings mismatch")
        self.config = config
        tag = identity(dict(config=config, records=self.records))
        self.parts, self.counts, self.size = [], {}, 0
        for part in range(config["partitions"]):
            base = root / "reduce" / str(part)
            stats = verify(base, tag)
            for kind, counts in zip(KINDS, stats, strict=True):
                if counts[0]:
                    total = self.counts.setdefault(kind, dict(unique=0, occurrences=0, repeated_keys=0))
                    for key, n in zip(total, counts, strict=True):
                        total[key] += n
            def mapped(name):
                with (base / name).open("rb") as f:
                    if not os.fstat(f.fileno()).st_size:
                        return b""
                    return stack.enter_context(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))
            keys = mapped("keys")
            self.parts.append((mapped("bloom"), keys, self.size))
            self.size += len(keys) // WIDTH

    def lookup(self, kind, fingerprint):
        key = binary(kind, fingerprint)
        bits, data, offset = self.parts[key[1] % len(self.parts)]
        for bit in positions(key, len(bits)*8):
            if not bits[bit >> 3] & (1 << (bit & 7)):
                return 1, None
        lo, hi = 0, len(data) // WIDTH
        while lo < hi:
            mid = (lo + hi) // 2
            start = mid * WIDTH
            found = data[start:start+33]
            if found == key:
                return int.from_bytes(data[start+33:start+WIDTH], "little"), offset+mid
            if found < key:
                lo = mid+1
            else:
                hi = mid
        return 1, None
