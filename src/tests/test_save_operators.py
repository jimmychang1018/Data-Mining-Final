import unittest

import numpy as np

from src.save_operators import event_pairs, run_with_snapshots
from src.step2 import projection_operator
from src.step4 import TOPOMA


class SaveOperatorsTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(3).normal(size=(40, 4))
        self.model = TOPOMA(history_size=3, alpha=0.9)

    def test_scores_match_detect(self):
        times, _, _, scores = run_with_snapshots(self.x, self.model, [5, 39])
        expected = self.model.detect(self.x).scores
        np.testing.assert_allclose(scores, expected, rtol=0, atol=1e-12)
        self.assertEqual(times.tolist(), [5, 39])

    def test_operator_reproduces_score(self):
        # 存下的 O 拿來算分數，要等於那一步的分數
        times, operators, _, scores = run_with_snapshots(self.x, self.model, [7, 20, 33])
        for t, op in zip(times, operators):
            self.assertAlmostEqual(np.linalg.norm(op @ self.x[t] - self.x[t]), scores[t])

    def test_first_operator_is_identity_and_times_sorted(self):
        times, operators, windows, _ = run_with_snapshots(self.x, self.model, [10, 0, 10])
        self.assertEqual(times.tolist(), [0, 10])
        np.testing.assert_array_equal(operators[0], np.eye(4))
        np.testing.assert_array_equal(windows[0], np.eye(4))

    def test_window_is_eq2_and_average_mixes_it(self):
        # 視窗 O = 式 (2) 用 x[t-3:t]；移動平均 O_t = α·O_(t-1) + (1-α)·視窗 O_t
        times, operators, windows, _ = run_with_snapshots(self.x, self.model, [19, 20])
        np.testing.assert_allclose(windows[1], projection_operator(self.x[17:20].T), atol=1e-12)
        alpha = self.model.alpha
        np.testing.assert_allclose(operators[1], alpha * operators[0] + (1 - alpha) * windows[1],
                                   atol=1e-12)

    def test_out_of_range_time_rejected(self):
        with self.assertRaises(ValueError):
            run_with_snapshots(self.x, self.model, [40])

    def test_event_pairs_use_start_and_offset(self):
        events = [dict(id=1, name="a", start=10, end=11)]
        self.assertEqual(event_pairs(events, 3, 40),
                         [dict(id=1, name="a", before=10, after=13)])
        with self.assertRaises(ValueError):
            event_pairs(events, 30, 40)


if __name__ == "__main__":
    unittest.main()
