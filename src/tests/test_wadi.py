import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.step1.compression import compress_above_bound, normal_upper_bounds
from src.step1.wadi import causal_fill, interval_labels, load_wadi_cache, prepare_wadi


class WadiTests(unittest.TestCase):
    def write_raw_fixture(self, folder):
        times = ["12:00:00.000 AM", "12:00:01.000 AM"]
        rows = {"Row": [1, 2], "Date": ["10/09/2017"] * 2, "Time": times}
        rows.update({f"S{i}": [float(i), float(i + 1)] for i in range(127)})
        values = pd.DataFrame(rows).to_csv(index=False)
        (folder / "WADI_14days.csv").write_text("\n" * 4 + values)
        (folder / "WADI_attackdata.csv").write_text(values)
        (folder / "WADI_attacklabels.csv").write_text(
            "Date,Start Time,End Time\n10/09/2017,00:00:01,00:00:01\n")
        (folder / "Attack_label.csv").write_text(
            "Date,Time,Attack\n10/09/2017,00:00:00,0\n10/09/2017,00:00:01,1\n")

    def test_cache_checks_raw_sources_and_legacy_arrays(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.write_raw_fixture(folder)
            manifest = prepare_wadi(folder)
            np.testing.assert_array_equal(load_wadi_cache(folder)[2], [0, 1])
            labels = folder / "Attack_label.csv"
            original = labels.read_bytes()
            labels.write_bytes(original + b"\n")
            with self.assertRaisesRegex(ValueError, "raw checksum"):
                load_wadi_cache(folder)
            labels.write_bytes(original)

            del manifest["output_sha256"]
            (folder / "preprocessing.json").write_text(json.dumps(manifest))
            np.testing.assert_array_equal(load_wadi_cache(folder)[2], [0, 1])
            archive = folder / "test.npz"
            with np.load(archive) as data:
                values, truth, times = data["x"], data["y"], data["timestamps"]
            np.savez(archive, x=values, y=truth, timestamps=times + np.timedelta64(1, "s"))
            with self.assertRaisesRegex(ValueError, "legacy cache disagrees"):
                load_wadi_cache(folder)
            np.savez(archive, x=values, y=truth)
            np.testing.assert_array_equal(load_wadi_cache(folder)[2], truth)
            np.save(folder / "train.npy", np.ones((2, 127)))
            with self.assertRaisesRegex(ValueError, "legacy cache disagrees"):
                load_wadi_cache(folder)

    def test_interrupted_conversion_can_retry_in_place(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.write_raw_fixture(folder)
            with patch("src.step1.wadi.np.savez_compressed", side_effect=OSError("disk full")):
                with self.assertRaisesRegex(OSError, "disk full"):
                    prepare_wadi(folder)
            self.assertFalse((folder / "train.npy").exists())
            prepare_wadi(folder)
            np.testing.assert_array_equal(load_wadi_cache(folder)[2], [0, 1])

    def test_compression_uses_reference_windows_and_skips_constant_sensors(self):
        train = np.array([[0, 7], [4, 7], [2, 7], [4, 7], [100, 7]], dtype=float)
        std = train.std(axis=0)
        upper = normal_upper_bounds(train, 2, std)
        np.testing.assert_array_equal(upper, [3., np.inf])
        bound = 3 + 3 * std[0]
        windows = np.array([[bound, 99.], [bound + std[0], 100.]])
        changed, triggered = compress_above_bound(windows, upper, std, margin=3)
        np.testing.assert_array_equal(triggered, [[False, False], [True, False]])
        np.testing.assert_allclose(changed[:, 0], [bound, bound + std[0] * np.log(2)])
        np.testing.assert_array_equal(changed[:, 1], windows[:, 1])

    def test_missing_values_never_use_future_test_values(self):
        frame = pd.DataFrame({"sensor": [np.nan, 2., np.nan, 99.],
                              "inactive": [np.nan] * 4})
        fallback = pd.Series({"sensor": 7., "inactive": 0.})
        actual = causal_fill(frame, fallback)
        np.testing.assert_array_equal(actual["sensor"], [7., 2., 2., 99.])
        np.testing.assert_array_equal(actual["inactive"], np.zeros(4))
        pd.testing.assert_frame_equal(causal_fill(frame.iloc[:3], fallback), actual.iloc[:3])

    def test_attack_interval_includes_both_endpoints(self):
        times = pd.Series(pd.date_range("2017-10-09 18:00:00", periods=5, freq="s"))
        events = pd.DataFrame({"Date": ["10/09/2017"], "Start Time": ["18:00:01"],
                               "End Time": ["18:00:03"]})
        np.testing.assert_array_equal(interval_labels(times, events), [0, 1, 1, 1, 0])

    def test_reversed_attack_interval_rejected(self):
        times = pd.Series(pd.date_range("2017-10-09", periods=2, freq="s"))
        events = pd.DataFrame({"Date": ["10/09/2017"], "Start Time": ["18:00:03"],
                               "End Time": ["18:00:01"]})
        with self.assertRaises(ValueError):
            interval_labels(times, events)


if __name__ == "__main__":
    unittest.main()
