"""Kill a disposable map worker mid-claim, resume, and compare with a clean run."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def test_worker_recovery():
    root = Path(__file__).resolve().parents[1]
    binary = os.getenv("TIERDATA_RS", str(root / "tierdata-rs/target/release/tierdata-rs"))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        data = path / "fixture.jsonl"
        with data.open("w") as f:
            for i in range(2000):
                print(json.dumps({"text": f"record {i} " + "read write compare document " * 24}), file=f)
        clean, resume = path / "clean", path / "resume"
        args = ["--sources", f"test={data}", "--partitions", "4", "--profile", "marin"]
        cmd = [binary, "dedup"]

        def run(stage, out, *opts):
            subprocess.run([*cmd, stage, "--run", out, "--threads", "2", *opts],
                           check=True, timeout=120, stdout=subprocess.DEVNULL)

        run("plan", resume, *args)
        with subprocess.Popen([*cmd, "map", "--run", resume, "--threads", "1"],
                              stdout=subprocess.DEVNULL) as worker:
            try:
                deadline = time.monotonic() + 15
                while not list((resume / "claims/map").glob("*.claim")):
                    if worker.poll() is not None or time.monotonic() > deadline:
                        raise AssertionError("no active claim observed")
                    time.sleep(0.001)
            finally:
                worker.kill()
                worker.wait()
        assert list((resume / "claims/map").glob("*.claim"))
        run("all", resume, "--stale-sec", "2", "--heartbeat-sec", "1", "--poll-sec", "1")
        assert not list((resume / "claims").rglob("*.claim"))
        run("all", clean, *args)
        subprocess.run([sys.executable, root / "tierdata-rs/scripts/dedup_compare.py",
                        clean, resume, "--procs", "2"], check=True)


if __name__ == "__main__":
    test_worker_recovery()
