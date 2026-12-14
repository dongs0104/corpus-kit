"""Portable, atomic output directories shared by preparation and planning."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import tempfile


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


@contextmanager
def fresh(out):
    out = Path(out).resolve()
    if out.exists():
        raise ValueError(f"Choose a new output directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "output"
        stage.mkdir()
        yield stage
        stage.rename(out)


def files(root):
    parts = sorted(p for p in root.rglob("*.parquet") if not any(
        s.startswith((".", "_")) for s in p.relative_to(root).parts))
    if not parts:
        raise ValueError(f"No Parquet inputs under {root}")
    return parts
