"""Collect attribution from the locked crates used by the two Linux builds."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

out = Path(sys.argv[1])
out.mkdir()
packages = {}
for binary in ("tierdata-rs", "pt-tok"):
    data = subprocess.check_output(["cargo", "metadata", "--locked", "--format-version", "1",
                                    "--filter-platform", "x86_64-unknown-linux-gnu"], cwd=binary)
    for pkg in json.loads(data)["packages"]:
        if pkg["source"]:
            packages[pkg["name"] + "-" + pkg["version"]] = pkg

with (out / "INDEX.txt").open("w") as index:
    for key, pkg in sorted(packages.items()):
        print(key, pkg["license"], pkg["repository"] or "", file=index)
        base = Path(pkg["manifest_path"]).parent
        dest = out / key
        dest.mkdir()
        for path in base.rglob("*"):
            if path.is_file() and path.name.lower().startswith(("license", "licence", "notice", "copying", "unlicense")):
                target = dest / path.relative_to(base)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
        if pkg["name"] == "alloc-stdlib":
            # Companion crates in the same Dropbox repository share the BSD license.
            peer = next(p for p in packages.values() if p["name"] == "alloc-no-stdlib"
                        and p["repository"] == pkg["repository"])
            shutil.copyfile(Path(peer["manifest_path"]).parent / "LICENSE", dest / "LICENSE")
        if pkg["name"] == "flatbuffers":
            shutil.copyfile("LICENSE", dest / "LICENSE")
        if not any(dest.iterdir()):
            raise RuntimeError(f"Missing license for {key}")
