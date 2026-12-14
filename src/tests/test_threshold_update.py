import unittest
import numpy as np
from src.step4 import TOPOMA
from src.step3 import AdaptiveThreshold


class ThresholdUpdateTests(unittest.TestCase):
    def test_weight_endpoints_match_existing_policies(self):
        x = np.random.default_rng(82).normal(size=(45, 4))
        x[30] *= 10000
        model = TOPOMA(history_size=2, alpha=.8, alpha_mean=.9, alpha_variance=.9)
        for weight, policy in [(0., 'normal_only'), (1., 'all')]:
            expected = model.detect(x, threshold_update=policy, warmup_points=20)
            actual = model.detect(x, threshold_update='slow_anomaly', warmup_points=20,
                                  anomaly_update_weight=weight)
            np.testing.assert_array_equal(expected.thresholds, actual.thresholds)
            np.testing.assert_array_equal(expected.predictions, actual.predictions)

    def test_custom_weight_matches_moment_recurrence(self):
        x = np.random.default_rng(82).normal(size=(45, 4))
        x[30] *= 10000
        model = TOPOMA(history_size=2, alpha=.8, alpha_mean=.9, alpha_variance=.9)
        result = model.detect(x, threshold_update='slow_anomaly', warmup_points=20,
                              anomaly_update_weight=.2)
        mean = variance = 0.
        for i, score in enumerate(result.scores):
            self.assertAlmostEqual(result.thresholds[i], mean + np.sqrt(variance / .2))
            weight = .2 if i >= 20 and result.predictions[i] else 1.
            decay = .9 if weight == 1 else .98
            old = mean
            mean = score if i == 0 else decay * mean + (1-decay) * score
            variance = 0. if i == 0 else decay * variance + (1-decay)*(score-mean)*(score-old)

    def test_invalid_weights_rejected(self):
        for weight in (-.1, 1.1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                TOPOMA().detect(np.zeros((5, 3)), anomaly_update_weight=weight)

    def test_half_weight_moments_hand_calculation(self):
        moments=AdaptiveThreshold(alpha_mean=.5,alpha_variance=.5)
        moments.update(0.)
        mean,variance=moments.update(4.,update_weight=.5)
        self.assertEqual(mean,1.)
        self.assertEqual(variance,3.)

    def test_slow_anomaly_updates_instead_of_freezing(self):
        x=np.random.default_rng(82).normal(size=(25,4))
        x[20]*=10000
        detector=TOPOMA(history_size=2,alpha=.8,alpha_mean=.9,alpha_variance=.9)
        original=detector.detect(x)
        slow=detector.detect(x,threshold_update='slow_anomaly',warmup_points=20)
        np.testing.assert_array_equal(original.scores,slow.scores)
        np.testing.assert_array_equal(original.thresholds[:21],slow.thresholds[:21])
        self.assertEqual(slow.predictions[20],1)
        self.assertGreater(slow.thresholds[21],slow.thresholds[20])
        self.assertLess(slow.thresholds[21],original.thresholds[21])

    def test_gate_skips_anomaly_without_changing_scores_or_warmup(self):
        x=np.random.default_rng(82).normal(size=(45,4))
        x[30]*=10000
        detector=TOPOMA(history_size=2,alpha=.8,alpha_mean=.9,alpha_variance=.9)
        original=detector.detect(x)
        gated=detector.detect(x,threshold_update='normal_only',warmup_points=20)
        np.testing.assert_array_equal(original.scores,gated.scores)
        np.testing.assert_array_equal(original.thresholds[:21],gated.thresholds[:21])
        self.assertEqual(gated.predictions[30],1)
        self.assertEqual(gated.thresholds[30],gated.thresholds[31])
        self.assertGreater(original.thresholds[31],original.thresholds[30])

    def test_zero_warmup_applies_the_weight_at_the_first_score(self):
        model = TOPOMA()
        result = model.apply_threshold([2., 1.], threshold_update="slow_anomaly",
                                       warmup_points=0, anomaly_update_weight=0.)
        np.testing.assert_array_equal(result.thresholds, [0., 0.])
        np.testing.assert_array_equal(result.predictions, [1, 1])

    def test_invalid_policy_rejected(self):
        for kwargs in ({'threshold_update':'other'},{'warmup_points':-1}):
            with self.assertRaises(ValueError): TOPOMA().detect(np.zeros((5,3)),**kwargs)
