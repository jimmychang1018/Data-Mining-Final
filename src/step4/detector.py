from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.step1.data import normalize_labels
from src.step2.projection import anomaly_score, projection_step
from src.step3 import AdaptiveThreshold


@dataclass(frozen=True)
class DetectionResult:
    predictions: np.ndarray
    scores: np.ndarray
    thresholds: np.ndarray


@dataclass(frozen=True)
class TOPOMA:
    history_size: int = 5
    probability: float = 0.1
    alpha: float = 0.95
    alpha_mean: float = 0.999
    alpha_variance: float = 0.999
    norm: str = "l2"
    epsilon: float = 1e-8

    def __post_init__(self) -> None:
        if not isinstance(self.history_size, int) or self.history_size < 1:
            raise ValueError("history_size must be a positive integer")
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must be between 0 and 1")
        if not np.isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")
        if self.norm not in {"l2", "linf"}:
            raise ValueError("norm must be 'l2' or 'linf'")
        AdaptiveThreshold(self.probability, self.alpha_mean, self.alpha_variance)

    def detect(self, measurements: np.ndarray, *, threshold_update: str = "all",
               warmup_points: int = 1000, anomaly_update_weight: float = 0.5) -> DetectionResult:

        return self.apply_threshold(self.projection_scores(measurements),
                                    threshold_update=threshold_update, warmup_points=warmup_points,
                                    anomaly_update_weight=anomaly_update_weight)

    def projection_scores(self, measurements: np.ndarray) -> np.ndarray:
        return np.fromiter((score for score, _, _ in self.projection_steps(measurements)), dtype=np.float64)

    def projection_steps(self, measurements: np.ndarray):
        values = np.asarray(measurements, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
            raise ValueError("measurements must be a non-empty (time, sensors) matrix")
        if self.history_size < 1:
            raise ValueError("history_size must be at least 1")
        if not np.isfinite(values).all():
            raise ValueError("measurements must contain only finite values")

        sensor_count = values.shape[1]
        average_operator = np.eye(sensor_count, dtype=np.float64)

        for index, observation in enumerate(values):
            history = values[max(0, index - self.history_size):index].T
            average_operator, local_operator = projection_step(
                average_operator, history, self.history_size, self.alpha, self.epsilon
            )

            yield anomaly_score(average_operator, observation, self.norm), average_operator, local_operator

    def apply_threshold(self, scores: np.ndarray, *, threshold_update: str = "all",
                        warmup_points: int = 1000, anomaly_update_weight: float = 0.5) -> DetectionResult:
        if threshold_update not in {"all", "normal_only", "slow_anomaly"}:
            raise ValueError("threshold_update must be all, normal_only or slow_anomaly")
        if type(warmup_points) is not int or warmup_points < 0:
            raise ValueError("warmup_points must be a nonnegative integer")
        if not 0.0 <= anomaly_update_weight <= 1.0:
            raise ValueError("anomaly_update_weight must be finite and in [0, 1]")
        scores = np.asarray(scores, dtype=np.float64)
        if scores.ndim != 1 or scores.size == 0:
            raise ValueError("scores must be a non-empty one-dimensional array")
        if not np.isfinite(scores).all():
            raise ValueError("scores must be finite")
        moments = AdaptiveThreshold(self.probability, self.alpha_mean, self.alpha_variance)
        thresholds = np.empty_like(scores)
        predictions = np.empty(len(scores), dtype=np.int8)
        for index, value in enumerate(scores):
            score = float(value)
            threshold = moments.threshold()
            thresholds[index] = threshold
            predictions[index] = int(score > threshold)
            if threshold_update == "all" or index < warmup_points or not predictions[index]:
                moments.update(score)
            elif threshold_update == "slow_anomaly" and anomaly_update_weight > 0:
                moments.update(score, update_weight=anomaly_update_weight)

        return DetectionResult(predictions, scores, thresholds)


def binary_metrics(labels: np.ndarray, predictions: np.ndarray) -> dict[str, float | int]:

    truth = normalize_labels(labels).astype(bool)
    predicted = normalize_labels(predictions).astype(bool)
    if truth.shape != predicted.shape:
        raise ValueError("labels and predictions must have equal shapes")
    tp = int(np.sum(truth & predicted))
    fp = int(np.sum(~truth & predicted))
    fn = int(np.sum(truth & ~predicted))
    tn = int(np.sum(~truth & ~predicted))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }
