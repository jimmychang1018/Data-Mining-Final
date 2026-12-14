import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.utils.config import load_config
from src.step4.evaluation import evaluate_result, compare_with_paper, write_comparison_report

ROOT = Path(__file__).resolve().parents[2]


class ComparisonTests(unittest.TestCase):
    def test_paper_transcription_and_percent_conversion(self):
        with (ROOT / "docs/paper_table1.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 18)
        self.assertEqual(len({(r["dataset"], r["method"]) for r in rows}), 18)
        actual = {"precision": .5, "recall": .25, "f1": 1 / 3}
        for dataset, expected in (("SWaT", (.2457, .7336, .37)),
                                  ("WADI", (.1966, .4653, .28))):
            comparisons = compare_with_paper(actual, ROOT / "docs/paper_table1.csv", dataset)
            self.assertEqual(len(comparisons), 9)
            row = next(r for r in comparisons if r["paper_method"] == "TOPOMA")
            for metric, reference in zip(("precision", "recall", "f1"), expected):
                self.assertAlmostEqual(row[f"paper_{metric}"], reference)
                self.assertAlmostEqual(row[f"delta_{metric}"], actual[metric] - reference)
                self.assertAlmostEqual(row[f"delta_{metric}_pp"], 100 * (actual[metric] - reference))

    def test_dataset_must_match_all_recorded_sources(self):
        table = ROOT / "docs/paper_table1.csv"
        metrics = {"precision": .5, "recall": .5, "f1": .5}
        for manifest, expected, wrong in (
            ({"source": "iTrust official SWaT 2015 Excel"}, "SWaT", "WADI"),
            ({"source": "iTrust official WADI A1 2017 via team Drive; sensor CSV hashes match CCM-TAD"}, "WADI", "SWaT"),
            ({"dataset": "WADI"}, "WADI", "SWaT"),
        ):
            with self.subTest(manifest=manifest):
                metadata = {"input_preprocessing": manifest}
                metrics["metadata"] = metadata
                self.assertEqual(len(compare_with_paper(metrics, table, expected)), 9)
                with self.assertRaisesRegex(ValueError, "does not match"):
                    compare_with_paper(metrics, table, wrong)
                metadata["dataset"] = wrong
                with self.assertRaisesRegex(ValueError, "does not match"):
                    compare_with_paper(metrics, table, wrong)

    def test_recompute_ignores_saved_metrics_and_writes_report(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "run.npz"
            np.savez(path, labels=[1, 1, 0, 0], predictions=[1, 0, 1, 0])
            path.with_suffix(".json").write_text('{"metrics": {"f1": 0.99}}')
            metrics = evaluate_result(path)
            self.assertEqual(metrics["f1"], .5)
            self.assertEqual(metrics["samples"], 4)
            self.assertEqual(metrics["tp"], 1)
            comparison = compare_with_paper(metrics, ROOT / "docs/paper_table1.csv", "SWAT")
            paths = write_comparison_report(metrics, comparison, Path(folder) / "report", "test")
            self.assertEqual(len(paths), 4)
            report = json.loads(Path(paths["report.json"]).read_text())
            self.assertEqual(report["experiment"]["f1"], .5)
            self.assertEqual(report["comparison_status"], "reference_only")
            with self.assertRaises(FileExistsError):
                write_comparison_report(metrics, comparison, Path(folder) / "report", "test")

    def test_invalid_results_are_not_silently_scored(self):
        cases = [
            {"predictions": [0, 1]},
            {"labels": [], "predictions": []},
            {"labels": [1], "predictions": [0, 1]},
            {"labels": [-1, 1], "predictions": [0, 1]},
            {"labels": [0, 1], "predictions": [0, np.nan]},
            {"labels": [0, 1], "predictions": [0, 1], "scores": [0., 1.], "thresholds": [0., 1.]},
        ]
        with tempfile.TemporaryDirectory() as folder:
            for index, arrays in enumerate(cases):
                with self.subTest(case=index):
                    path = Path(folder) / f"case{index}.npz"
                    np.savez(path, **arrays)
                    with self.assertRaises(ValueError):
                        evaluate_result(path)


class ConfigTests(unittest.TestCase):
    def test_config_sets_model_and_preprocessing(self):
        config = json.loads((ROOT / "config.json").read_text())
        config["model"]["history_size"] = 2
        config["model"]["probability"] = .05
        config["model"]["norm"] = "l2"
        config["preprocessing"]["downsample"] = 10
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            path.write_text(json.dumps(config))
            detector, downsample = load_config(path)
        self.assertEqual(detector.history_size, 2)
        self.assertEqual(detector.probability, .05)
        self.assertEqual(detector.norm, "l2")
        self.assertEqual(downsample, 10)

    def test_invalid_configs_fail_before_running(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            for section, key, value in (("model", "alphaa", .9),
                                        ("model", "probability", 0),
                                        ("model", "history_size", True),
                                        ("preprocessing", "downsample", 0)):
                config = json.loads((ROOT / "config.json").read_text())
                config[section][key] = value
                path.write_text(json.dumps(config))
                with self.assertRaises(ValueError):
                    load_config(path)


if __name__ == "__main__":
    unittest.main()
