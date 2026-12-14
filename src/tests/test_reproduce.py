import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from src.experiments.reproduce import run_module


class ReproductionTests(unittest.TestCase):
    def test_figure3_standalone_writes_a_portable_report(self):
        entry = Path(__file__).resolve().parents[1] / "main.py"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            subprocess.run(
                [sys.executable, str(entry), "reproduce", "figure3",
                 "--data-root", "unused-data", "--output-root", "runs"],
                cwd=root, check=True, capture_output=True, text=True,
                env={**os.environ, "PYTHONIOENCODING": "ascii"},
            )
            report, = (root / "runs").glob("*/report")
            charts = report / "figure3"
            log = (report.parent / "work/figure3/commands.log").read_text(encoding="utf-8")
            self.assertIn("整體", log)
            with (charts / "sensor_matches.csv").open() as stream:
                matches = {row["id"]: row["match"] for row in csv.DictReader(stream)}
            self.assertEqual(matches, {"1": "True", "2": "False", "3": "True", "6": "False"})
            index = (report / "README.md").read_text(encoding="utf-8")
            for name in ("fig3ab.png", "heatmap_window.png", "events.csv", "sensor_matches.csv", "overall_metrics.csv"):
                self.assertTrue((charts / name).is_file())
                self.assertIn(f"(figure3/{name})", index)
            self.assertFalse((root / "unused-data").exists())

    def test_figure3_without_events(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            np.savez(root / "test.npz", x=np.zeros((20, 6)), y=["normal"] * 20)
            (root / "events.json").write_text('{"events": []}', encoding="utf-8")
            config = root / "config.json"
            config.write_text('{"model": {}}', encoding="utf-8")
            run_module(root, "src.experiments.figure3.detection", "--config", config, "--data-dir", root, "--output-dir", root)
            with np.load(root / "detection.npz") as saved:
                np.testing.assert_array_equal(saved["labels"], np.zeros(20))
            with (root / "events.csv").open() as stream:
                events = csv.DictReader(stream)
                self.assertEqual(events.fieldnames, ["id", "name", "length", "max_score",
                                                     "threshold_at_start", "hit", "hit_after"])
                self.assertEqual(list(events), [])
            self.assertIn("整體", (root / "commands.log").read_text(encoding="utf-8"))
