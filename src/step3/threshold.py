"""Equations (6), (7), and (8) from TOPOMA Section 3.3."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class AdaptiveThreshold:
    """Online exponentially weighted score moments used by TOPOMA."""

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
        """Return Eq. (8) using moments of scores strictly before the current one."""

        return self.mean + math.sqrt(max(self.variance, 0.0) / (2.0 * self.probability))

    def update(self, score: float) -> tuple[float, float]:
        """Consume a score and return updated ``(mean, variance)`` from Eqs. (6)-(7)."""

        if self.count == 0:
            self.mean = float(score)
            self.variance = 0.0
        else:
            old_mean = self.mean
            new_mean = self.alpha_mean * old_mean + (1.0 - self.alpha_mean) * score
            new_variance = self.alpha_variance * self.variance + (
                (1.0 - self.alpha_variance)
                * (score - new_mean)
                * (score - old_mean)
            )
            self.mean = new_mean
            # Roundoff can make a theoretically non-negative estimate slightly negative.
            self.variance = max(float(new_variance), 0.0)
        self.count += 1
        return self.mean, self.variance

