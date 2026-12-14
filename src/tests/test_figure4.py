from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from src.plot import figure4
from src.experiments.figure4 import analyze_peak


class Figure4Tests(unittest.TestCase):
    def test_threshold_replay_uses_detector_defaults(self):
        readings = np.random.default_rng(4).normal(size=(30, 6))
        readings[15] *= 1000
        peak, result, means, stds, _ = analyze_peak(SimpleNamespace(measurements=readings), {})
        self.assertEqual(peak, 15)
        np.testing.assert_allclose(result.thresholds, means + stds / np.sqrt(2 * .1))

    def test_report_uses_ema_even_when_local_is_last(self):
        values = np.arange(48).reshape(8, 6)
        series = SimpleNamespace(measurements=values, labels=np.zeros(8),
                                 sensor_names=list("abcdef"))
        detection = SimpleNamespace(scores=np.arange(8), thresholds=np.ones(8))
        changes = {"ema": np.eye(6) / 10000, "local": np.eye(6)}
        orders = {name: np.arange(6) for name in changes}
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(figure4, "plot_paper_scale", wraps=figure4.plot_paper_scale) as draw:
                figure4.render_figure4(Path(folder), series, detection, 3, np.zeros(8), np.ones(8),
                                       changes, orders, [], .8, report_only=True)
            self.assertIs(draw.call_args.kwargs["ema_change"], changes["ema"])
            self.assertEqual({p.name for p in Path(folder).iterdir()}, {
                "figure4_a.png", "figure4_b.png", "figure4_c_local.png", "figure4_d_local.png",
                "figure4_c_ema_paper_scale.png", "figure4_d_ema.png",
            })
