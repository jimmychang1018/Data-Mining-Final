"""TOPOMA Algorithm 1 and basic point-wise evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.step2 import anomaly_score, update_operator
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

    def detect(self, measurements: np.ndarray) -> DetectionResult:
        """Run Algorithm 1 on ``(time, sensors)`` measurements."""

        values = np.asarray(measurements, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
            raise ValueError("measurements must be a non-empty (time, sensors) matrix")
        if self.history_size < 1:
            raise ValueError("history_size must be at least 1")
        if not np.isfinite(values).all():
            raise ValueError("measurements must contain only finite values")

        length, sensor_count = values.shape
        average_operator = np.eye(sensor_count, dtype=np.float64)
        moments = AdaptiveThreshold(
            probability=self.probability,
            alpha_mean=self.alpha_mean,
            alpha_variance=self.alpha_variance,
        )
        scores = np.empty(length, dtype=np.float64)
        thresholds = np.empty(length, dtype=np.float64)
        predictions = np.zeros(length, dtype=np.int8)

        for index, observation in enumerate(values):
            # t=index+1; Eq. (4), including initialization, belongs to step2.
            history = values[max(0, index - self.history_size):index].T
            average_operator = update_operator(
                average_operator, history, self.history_size, self.alpha, self.epsilon
            )

            score = anomaly_score(average_operator, observation, self.norm)
            threshold = moments.threshold()
            scores[index] = score
            thresholds[index] = threshold
            predictions[index] = int(score > threshold)
            moments.update(score)

        return DetectionResult(predictions, scores, thresholds)


def binary_metrics(labels: np.ndarray, predictions: np.ndarray) -> dict[str, float | int]:
    """Return point-wise precision, recall, F1, and confusion counts."""

    truth = np.asarray(labels).reshape(-1).astype(bool)
    predicted = np.asarray(predictions).reshape(-1).astype(bool)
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

