import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.step1.data import load_array, prepare_data, downsample_median_mode
from src.step2 import projection_operator, anomaly_score, update_operator
from src.step3 import AdaptiveThreshold
from src.step4 import TOPOMA, binary_metrics


class EquationTests(unittest.TestCase):
    def test_eq4_identity_at_first_observation(self):
        actual = update_operator(np.zeros((2, 2)), np.empty((2, 0)), 2, .25, 1.)
        np.testing.assert_array_equal(actual, np.eye(2))

    def test_eq4_short_history_uses_o_prime(self):
        actual = update_operator(np.eye(2), np.array([[1.], [0.]]), 2, .25, 1.)
        np.testing.assert_allclose(actual, np.diag([.625, .25]))

    def test_eq4_full_history_boundary_and_sliding_window(self):
        previous = np.diag([.625, .25])
        actual = update_operator(previous, np.eye(2), 2, .25, 1.)
        np.testing.assert_allclose(actual, np.diag([.53125, .4375]))
        history = np.array([[1., 0., 0.], [0., 1., 1.]])
        actual = update_operator(previous, history, 2, .25, 1.)
        np.testing.assert_allclose(actual, np.diag([.15625, .5625]))

    def test_eq4_refactor_preserves_previous_detection(self):
        data = np.random.default_rng(31).normal(size=(25, 4))
        operator = np.eye(4)
        expected = []
        for index, observation in enumerate(data):
            if index > 0:
                current = projection_operator(data[max(0, index-3):index].T, .01)
                operator = .8 * operator + .2 * current
            expected.append(anomaly_score(operator, observation, "linf"))
        actual = TOPOMA(history_size=3, alpha=.8, epsilon=.01, norm="linf").detect(data)
        np.testing.assert_allclose(actual.scores, expected, rtol=1e-14, atol=1e-14)

    def test_axis_projection_and_residual(self):
        operator = projection_operator(np.array([[2.0], [0.0]]), epsilon=1.0)
        np.testing.assert_allclose(operator, [[0.8, 0.0], [0.0, 0.0]])
        self.assertAlmostEqual(anomaly_score(operator, np.array([5., 3.])), np.sqrt(10))
        self.assertAlmostEqual(anomaly_score(operator, np.array([5., 3.]), "linf"), 3.)

    def test_singular_history(self):
        operator = projection_operator(np.ones((3, 5)))
        np.testing.assert_allclose(operator, np.full((3, 3), 1 / 3), atol=1e-7)
        np.testing.assert_allclose(operator @ operator, operator, atol=1e-7)
        np.testing.assert_array_equal(projection_operator(np.zeros((3, 2))), np.zeros((3, 3)))

    def test_large_dependent_history_does_not_lose_ridge(self):
        operator = projection_operator(np.full((3, 5), 55000.), epsilon=1e-8)
        self.assertTrue(np.isfinite(operator).all())
        np.testing.assert_allclose(operator, np.full((3, 3), 1/3), atol=1e-10)

    def test_svd_ridge_matches_equation2_on_well_conditioned_history(self):
        history = np.random.default_rng(7).normal(size=(12, 5))
        epsilon = .02
        expected = history @ np.linalg.solve(history.T @ history + epsilon * np.eye(5), history.T)
        np.testing.assert_allclose(projection_operator(history, epsilon), expected, atol=1e-13)

    def test_moments_with_different_decay_weights(self):
        moments = AdaptiveThreshold(0.1, 0.5, 0.75)
        self.assertEqual(moments.threshold(), 0.)
        self.assertEqual(moments.update(0.), (0., 0.))
        self.assertEqual(moments.update(4.), (2., 2.))
        self.assertAlmostEqual(moments.threshold(), 2. + np.sqrt(10))
        self.assertEqual(moments.update(2.), (2., 1.5))

    def test_startup_exact_hand_calculation(self):
        data = np.array([[1., 0.], [0., 1.], [1., 1.]])
        result = TOPOMA(history_size=1, alpha=0.5, alpha_mean=0.5,
                        alpha_variance=0.5, epsilon=1., norm="linf").detect(data)
        np.testing.assert_allclose(result.scores, [0., 0.5, 0.625])
        np.testing.assert_allclose(result.thresholds, [0., 0., 0.25 + np.sqrt(0.3125)])
        np.testing.assert_array_equal(result.predictions, [0, 1, 0])

    def test_future_observations_do_not_change_past_decisions(self):
        data = np.random.default_rng(41).normal(size=(30, 6))
        detector = TOPOMA(history_size=3)
        prefix = detector.detect(data[:12])
        full = detector.detect(data)
        for name in ("scores", "thresholds", "predictions"):
            np.testing.assert_array_equal(getattr(prefix, name), getattr(full, name)[:12])

    def test_equal_threshold_is_normal_and_invalid_config_rejected(self):
        result = TOPOMA().detect(np.zeros((8, 3)))
        self.assertEqual(result.predictions.sum(), 0)
        for kwargs in ({"alpha": 1.}, {"probability": 0.}, {"epsilon": float("nan")},
                       {"history_size": 0}, {"norm": "invalid"}):
            with self.assertRaises(ValueError):
                TOPOMA(**kwargs)

    def test_threshold_replay_rejects_nonfinite_scores(self):
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "finite"):
                TOPOMA().apply_threshold([0, value, 1e6])


class DataTests(unittest.TestCase):
    def test_median_mode_tie_and_partial_tail(self):
        values = np.array([[0.], [4.], [2.], [100.], [9.]])
        reduced, labels = downsample_median_mode(values, np.array([0, 1, 1, 1, 0]), 2)
        np.testing.assert_array_equal(reduced, [[2.], [51.]])
        np.testing.assert_array_equal(labels, [0, 1])

    def test_scaling_uses_all_train_rows_only(self):
        train = np.array([[0., 2.], [0., 2.], [9., 2.]])
        prepared = prepare_data(train, np.array([[100., 2.], [200., 2.]]), downsample=2)
        np.testing.assert_allclose(prepared.mean, [3., 2.])
        np.testing.assert_allclose(prepared.scale, [np.sqrt(18), 1.])
        np.testing.assert_allclose(prepared.test, [[147 / np.sqrt(18), 0.]])

    def test_npz_keys_and_binary_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.npz"
            np.savez(path, x=np.ones((2, 3)), y=np.array([0, 1]))
            values, labels = load_array(path)
            self.assertEqual(values.shape, (2, 3))
            np.testing.assert_array_equal(labels, [0, 1])

    def test_csv_swat_and_wadi_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "swat.csv"
            path.write_text("Timestamp,FIT101,Normal/Attack\na,3,Normal\nb,4,A ttack\n")
            values, labels = load_array(path)
            np.testing.assert_array_equal(values, [[3.], [4.]])
            np.testing.assert_array_equal(labels, [0, 1])
            path = Path(folder) / "wadi.csv"
            path.write_text('Row,Date,Time,sensor,"Attack LABLE (1:No Attack, -1:Attack)"\n'
                            '1,day,time,3,1\n2,day,time,4,-1\n')
            values, labels = load_array(path)
            np.testing.assert_array_equal(values, [[3.], [4.]])
            np.testing.assert_array_equal(labels, [0, 1])

    def test_invalid_data_rejected(self):
        for test, labels in ((np.array([[np.nan, 0.]]), None),
                             (np.ones((2, 2)), np.array([0])),
                             (np.ones((2, 2)), np.array([-1, 1]))):
            with self.assertRaises(ValueError):
                prepare_data(np.ones((3, 2)), test, labels, downsample=1)

    def test_pointwise_metrics(self):
        result = binary_metrics(np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0]))
        self.assertEqual(result, {"precision": .5, "recall": .5, "f1": .5,
                                  "tp": 1, "fp": 1, "fn": 1, "tn": 1})

    def test_metrics_use_binary_label_contract(self):
        metrics = binary_metrics(["normal", "attack"], [1, 1])
        self.assertEqual((metrics["tp"], metrics["fp"]), (1, 1))
        self.assertAlmostEqual(metrics["f1"], 2 / 3)
        with self.assertRaises(ValueError):
            binary_metrics(["normal", "unknown"], [0, 1])
        with self.assertRaises(ValueError):
            binary_metrics([0, 1], [0, 2])


if __name__ == "__main__":
    unittest.main()
