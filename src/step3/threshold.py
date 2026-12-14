from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass
class AdaptiveThreshold:

    probability: float = 0.1
    alpha_mean: float = 0.999
    alpha_variance: float = 0.999
    mean: float = 0.0
    variance: float = 0.0
    count: int = 0

    def __post_init__(self) -> None:
        if not 0.0 < self.probability < 1.0:
            raise ValueError("probability must be between 0 and 1")
        if not 0.0 < self.alpha_mean < 1.0:
            raise ValueError("alpha_mean must be between 0 and 1")
        if not 0.0 < self.alpha_variance < 1.0:
            raise ValueError("alpha_variance must be between 0 and 1")

    def threshold(self) -> float:

        return self.mean + math.sqrt(max(self.variance, 0.0) / (2.0 * self.probability))

    def update(self, score: float, *, update_weight: float = 1.0) -> tuple[float, float]:

        if not 0 < update_weight <= 1:
            raise ValueError("update_weight must be in (0, 1]")
        a_mean = self.alpha_mean if update_weight == 1 else 1 - (1-self.alpha_mean)*update_weight
        a_var = self.alpha_variance if update_weight == 1 else 1 - (1-self.alpha_variance)*update_weight
        if self.count == 0:
            self.mean = float(score)
            self.variance = 0.0
        else:
            old_mean = self.mean
            new_mean = a_mean * old_mean + (1.0 - a_mean) * score
            new_variance = a_var * self.variance + (
                (1.0 - a_var)
                * (score - new_mean)
                * (score - old_mean)
            )
            self.mean = new_mean
            self.variance = max(float(new_variance), 0.0)
        self.count += 1
        return self.mean, self.variance


def threshold_statistics(scores, model_cfg):
    moments = AdaptiveThreshold(model_cfg["probability"], model_cfg["alpha_mean"],
                                model_cfg["alpha_variance"])
    mean_stat = np.empty_like(scores)
    std_stat = np.empty_like(scores)
    thresholds = np.empty_like(scores)
    for i, s in enumerate(scores):
        mean_stat[i] = moments.mean
        std_stat[i] = np.sqrt(max(moments.variance, 0.0))
        thresholds[i] = moments.threshold()
        moments.update(s)
    return mean_stat, std_stat, thresholds
