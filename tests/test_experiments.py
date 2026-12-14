"""Round-trip public snapshots through the TensorBoard reader."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parents[1]


class Experiments(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plan = self.root / "plan.json"
        self.plan.write_text(json.dumps(dict(
            global_batch_size=4, seq_length=16, train_iters=4, megatron_args=["private-path"],
            sources={k: dict(fraction=n/256, capacity=n, available_tokens=n)
                     for k, n in [("science", 177), ("algebra", 79)]})))
        self.rows = [json.loads(s) for s in (ROOT/"examples/canary_events.jsonl").read_text().splitlines()]

    def run_export(self, name="demo", axis="step", ok=True):
        log = self.root/"log"
        log.write_text("".join(json.dumps(row)+"\n" for row in self.rows))
        out = self.root/name
        result = subprocess.run([ROOT/"scripts/corpus-kit", "experiments", "export",
                                 "--log", log, "--plan", self.plan, "--out", out, "--axis", axis],
                                env=dict(os.environ, PYTHON=sys.executable), capture_output=True)
        self.assertEqual(result.returncode == 0, ok, result.stderr)
        return out

    def test_round_trip(self):
        out = self.run_export()
        for path in out.iterdir():
            self.assertNotIn(b"private-path", path.read_bytes())
        data = EventAccumulator(str(out)).Reload()
        self.assertEqual([p.step for p in data.Scalars("train/loss")], [1, 2, 3, 4])
        self.assertEqual([p.step for p in data.Scalars("canary/repeat/hit_rate")], [1, 3, 4])
        self.assertAlmostEqual(data.Scalars("canary/repeat/drop_from_peak")[-1].value, 0.2)
        self.assertAlmostEqual(data.Scalars("mix/science/fraction")[-1].value, 177/256)
        snapshot = (out/"results.json").read_bytes()
        self.assertEqual(json.loads(snapshot)["results"]["canary/repeat"]["hits"], 5)
        self.run_export(ok=False)
        self.assertEqual(snapshot, (out/"results.json").read_bytes())

    def test_token_axis(self):
        for name, batch in [("first", 64), ("second", 128)]:
            if batch == 128:
                plan = json.loads(self.plan.read_text())
                plan.update(global_batch_size=8, train_iters=2)
                self.plan.write_text(json.dumps(plan))
                self.rows = [dict(step=i+1, tokens=dict(science=n, algebra=128-n))
                             for i, n in enumerate([80, 97])]
            out = self.run_export(name, "tokens")
            data = EventAccumulator(str(out)).Reload()
            points = data.Scalars("mix/science/tokens")
            self.assertEqual([p.step for p in points], list(range(batch, 257, batch)))
            self.assertEqual(points[-1].value, 177)

    def test_no_stale_evaluation(self):
        self.rows = self.rows[:2]
        report = json.loads((self.run_export()/"results.json").read_text())
        self.assertNotIn("canary/repeat", report["results"])
        self.assertEqual(report["config"]["tokens"], 128)

    def test_invalid(self):
        for patch in (dict(step=1), dict(tokens={"other": 64}), dict(tokens={"science": 62}),
                      dict(metrics={"loss": float("nan")}), dict(prompt="private"),
                      dict(canary={"repeat": dict(hits=1, probes=9)})):
            self.rows[1] = dict(step=2, tokens={"science": 64}) | patch
            self.assertFalse(self.run_export(ok=False).exists())


if __name__ == "__main__":
    unittest.main()
