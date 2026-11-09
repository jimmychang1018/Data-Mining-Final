"""Normal-only PCA fit, held-out calibration, squared reconstruction error."""

from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA

from src.step4.detector import DetectionResult


@dataclass(frozen=True)
class PCAConfig:
    n_components: int | float = .95
    calibration_fraction: float = .2
    threshold_quantile: float = .99
    svd_solver: str = "full"
    batch_size: int = 8192

    def __post_init__(self):
        n = self.n_components
        if not ((type(n) is int and n >= 1) or (type(n) is float and 0 < n < 1)):
            raise ValueError("n_components must be a positive integer or a float in (0,1)")
        for name in ("calibration_fraction", "threshold_quantile"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not 0 < value < 1:
                raise ValueError(f"{name} must be a number in (0,1)")
        if self.svd_solver != "full":
            raise ValueError("svd_solver must be 'full' for this deterministic PCA baseline")
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer")


def finite_matrix(values: np.ndarray) -> np.ndarray:
    """Validate and return a nonempty float64 (time, sensors) matrix."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or 0 in values.shape or not np.isfinite(values).all():
        raise ValueError("Expected a nonempty finite (time, sensors) matrix")
    return values


class PCAAnomalyDetector:
    """Our SPE baseline, not an exact reproduction of the paper's cited PCA."""

    def __init__(self, config: PCAConfig):
        self.config = config
        self.pca = None
        self.threshold = None

    def fit(self, fit_data: np.ndarray, calibration_data: np.ndarray) -> "PCAAnomalyDetector":
        """Fit PCA on standardized normal fit_data; calibrate on disjoint normals.

        Inputs: fit_data (F,N), calibration_data (C,N), neither containing labels.
        Returns: self with fitted PCA, scalar threshold, and calibration scores.
        """
        self.threshold = None
        self.pca = None
        fit_data, calibration_data = finite_matrix(fit_data), finite_matrix(calibration_data)
        if fit_data.shape[0] < 2 or fit_data.shape[1] < 2:
            raise ValueError("PCA requires at least two fit rows and two sensors")
        if fit_data.shape[1] != calibration_data.shape[1]:
            raise ValueError("Fit/calibration sensor counts differ")
        if not np.any(np.var(fit_data, axis=0) > 0):
            raise ValueError("PCA cannot fit an entirely constant training matrix")
        n = self.config.n_components
        if type(n) is int and (n >= fit_data.shape[1] or n > fit_data.shape[0]):
            raise ValueError("n_components must leave a residual subspace and not exceed fit rows")
        model = PCA(n_components=n, svd_solver=self.config.svd_solver, whiten=False)
        model.fit(fit_data)
        if model.n_components_ >= fit_data.shape[1]:
            raise ValueError("PCA retained all sensors; lower n_components to leave a residual subspace")
        self.pca = model
        self.calibration_scores = self.score_samples(calibration_data)
        self.threshold = float(np.quantile(self.calibration_scores, self.config.threshold_quantile,
                                           method="linear"))
        return self

    def score_samples(self, values: np.ndarray) -> np.ndarray:
        """Return SPE scores (L,): sum over sensors of squared reconstruction residuals."""
        if self.pca is None:
            raise RuntimeError("Fit PCA before scoring")
        values = finite_matrix(values)
        if values.shape[1] != self.pca.n_features_in_:
            raise ValueError("Sensor count differs from fitted PCA")
        scores = np.empty(len(values), dtype=np.float64)
        for start in range(0, len(values), self.config.batch_size):
            block = values[start:start+self.config.batch_size]
            reconstructed = self.pca.inverse_transform(self.pca.transform(block))
            residual = block - reconstructed
            scores[start:start+len(block)] = np.einsum("ij,ij->i", residual, residual)
        if not np.isfinite(scores).all():
            raise ValueError("PCA reconstruction scores overflowed")
        return scores

    def detect(self, values: np.ndarray) -> DetectionResult:
        """Return fixed-threshold predictions, scores and thresholds, each shape (L,)."""
        if self.threshold is None:
            raise RuntimeError("Fit and calibrate PCA before detection")
        scores = self.score_samples(values)
        thresholds = np.full(scores.shape, self.threshold)
        return DetectionResult((scores > thresholds).astype(np.int8), scores, thresholds)
