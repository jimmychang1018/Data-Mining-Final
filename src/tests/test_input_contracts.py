import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.main import build_parser, run_experiment
from src.plot.common import load_result
from src.plot.relationships import policy_label, result_times
from src.step1.data import input_provenance, load_pair
from src.step1.wadi import load_wadi_cache
from src.utils.checksum import sha256


class InputContractTests(unittest.TestCase):
    def test_detection_rejects_attack_labels_in_normal_reference(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            train, test = root / "reference.npz", root / "test.npy"
            np.savez(train, x=[[0.], [0.], [1000.]], y=["normal", "normal", "attack"])
            np.save(test, np.zeros((20, 1)))
            args = build_parser().parse_args(["--train", str(train), "--test", str(test)])
            with self.assertRaisesRegex(ValueError, "all-normal reference"):
                run_experiment(args, root)

    def test_custom_label_key_only_requires_labels_on_test_stream(self):
        with tempfile.TemporaryDirectory() as folder:
            train, test = Path(folder) / "train.npz", Path(folder) / "test.npz"
            x = np.zeros((2, 1))
            np.savez(test, x=x, truth=[0, 1])
            np.savez(train, x=x, truth=[1, 0])
            with self.assertRaisesRegex(ValueError, "all-normal reference"):
                load_pair(train, test, label_key="truth")
            np.savez(train, x=x)
            reference, stream = load_pair(train, test, label_key="truth")
            self.assertIsNone(reference.labels)
            np.testing.assert_array_equal(stream.labels, [0, 1])

    def test_csv_pair_aligns_sensor_names_and_rejects_ambiguous_headers(self):
        with tempfile.TemporaryDirectory() as folder:
            train = Path(folder) / "train.csv"
            test = Path(folder) / "test.csv"
            train.write_text("A,B\n1,4\n2,5\n")
            test.write_text("B,A,label\n4,1,0\n5,2,1\n")
            reference, stream = load_pair(train, test)
            np.testing.assert_array_equal(reference.values, stream.values)
            np.testing.assert_array_equal(stream.labels, [0, 1])
            for header in ("A,C,label", "A,A,label", "A, A,label"):
                with self.subTest(header=header):
                    test.write_text(header + "\n1,4,0\n2,5,1\n")
                    with self.assertRaises(ValueError):
                        load_pair(train, test)

    def test_csv_rejects_labels_that_would_leak_into_sensor_values(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "series.csv"
            path.write_text("A,B,label,attack\n1,2,0,0\n3,4,1,1\n")
            with self.assertRaisesRegex(ValueError, "Multiple CSV label columns"):
                load_pair(path, path)

    def test_cache_manifest_only_identifies_its_own_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = {"source": "iTrust official SWaT 2015 Excel"}
            (root / "preprocessing.json").write_text(json.dumps(manifest))
            train, test = root / "train.npy", root / "test.npz"
            self.assertEqual(input_provenance(train, test), {"dataset": "SWaT", "input_preprocessing": manifest})
            self.assertEqual(input_provenance(train, root / "custom.npz"), {})
            self.assertEqual(input_provenance(root / "custom.npy", test), {})

    def test_single_column_csv_keeps_sensor_name(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "one.csv"
            path.write_text("sensor_1\n1\n2\n")
            train, test = load_pair(path, path)
            self.assertEqual(train.sensor_names, ("sensor_1",))
            np.testing.assert_array_equal(test.values, [[1], [2]])

    def test_plots_use_selected_labels_and_embedded_timestamps(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            values = np.random.default_rng(3).normal(size=(80, 3))
            times = np.datetime64("2026-01-01") + np.arange(80).astype("timedelta64[s]")
            labels = np.repeat([0, 1, 1, 0], 20)
            np.save(root / "train.npy", values)
            path = root / "test.npz"
            np.savez(path, x=values, y=1-labels, truth=labels, timestamps=times)
            args = build_parser().parse_args(["--train", str(root / "train.npy"), "--test", str(path),
                                               "--label-key", "truth", "--limit", "69"])
            run_experiment(args, root)
            arrays, report = load_result(root / "detection.npz")
            self.assertEqual(report["metadata"]["label_key"], "truth")
            np.testing.assert_array_equal(arrays["labels"], labels[:60:10])
            np.testing.assert_array_equal(result_times(report, arrays["labels"]), times[:60:10])
            report["metadata"].pop("label_key")
            (root / "run.json").write_text(json.dumps({"arguments": {"label_key": "truth"}}))
            np.testing.assert_array_equal(result_times(report, arrays["labels"]), times[:60:10])
            path.unlink()
            np.testing.assert_array_equal(result_times(report, arrays["labels"], arrays["timestamps"]), times[:60:10])

    def test_wadi_cache_checks_manifest_and_legacy_shapes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            train, test = root / "train.npy", root / "test.npz"
            np.save(train, np.zeros((5, 127)))
            np.savez(test, x=np.zeros((4, 127)), y=[0, 1, 0, 0])
            names = [f"sensor_{i}" for i in range(127)]
            manifest = {"sensor_names": names, "test_shape": [4, 127], "train_shape": [5, 127]}
            meta = root / "preprocessing.json"
            for change in ({"sensor_names": ["x"] * 127}, {"train_shape": [5, 126]},
                           {"test_shape": [5, 127]}, {"true_anomalies": 3}):
                meta.write_text(json.dumps({**manifest, **change}))
                with self.assertRaises(ValueError):
                    load_wadi_cache(root)
            meta.write_text(json.dumps(manifest))
            self.assertEqual(load_wadi_cache(root)[3], names)
            manifest["output_sha256"] = {p.name: sha256(p) for p in (train, test)}
            meta.write_text(json.dumps(manifest))
            load_wadi_cache(root)
            np.save(train, np.ones((5, 127)))
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_wadi_cache(root)
            manifest.pop("output_sha256")
            meta.write_text(json.dumps(manifest))
            np.savez(test, x=np.zeros((4, 127)), y=[0, 1])
            with self.assertRaisesRegex(ValueError, "length"):
                load_wadi_cache(root)

    def test_weight_label_matches_run_metadata(self):
        self.assertIn("0.2", policy_label({"threshold_update": "slow_anomaly", "anomaly_update_weight": .2}))
        self.assertNotIn("0.5", policy_label({"threshold_update": "slow_anomaly"}))
