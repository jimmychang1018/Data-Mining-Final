import unittest

from src.experiments.swat_report import sensitivity_points


class SensitivityReportTests(unittest.TestCase):
    def test_unequal_baseline_does_not_replace_measured_equal_pair(self):
        baseline = dict(version="v0", group="anomaly_update_weight", value=1, f1=.6)
        sweep = dict(version="v0", group="threshold_alpha", value=.999,
                     alpha_mean=.999, alpha_variance=.999, f1=.4)
        points = dict(sensitivity_points([baseline, sweep], "threshold_alpha", "v0", (.999, .9999)))
        self.assertEqual(points, {"0.999": sweep, "(0.999, 0.9999)": baseline})
