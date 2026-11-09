"""WADI preprocessing assumptions: causal filling and inclusive labels."""

import unittest

import numpy as np
import pandas as pd

from src.step1.wadi import causal_fill, interval_labels


class WadiTests(unittest.TestCase):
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
