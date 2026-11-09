"""Chronological normal-only split and fit-only scaling for the PCA baseline."""

from dataclasses import dataclass

import numpy as np

from src.step1.data import downsample_median_mode, prepare_data
from .detector import finite_matrix


@dataclass(frozen=True)
class PCAData:
    fit: np.ndarray
    calibration: np.ndarray
    test: np.ndarray
    labels: np.ndarray | None
    mean: np.ndarray
    scale: np.ndarray
    split_index: int


def prepare_pca_data(normal_train, test, labels, calibration_fraction, downsample) -> PCAData:
    """Return PCAData; train prefix fits/scales, suffix calibrates, test only evaluates.

    Keep the prefix at its input resolution for fitting. Reduce calibration and
    test by the same median factor. Never share a block across the train split.
    """
    normal_train = finite_matrix(normal_train)
    if type(calibration_fraction) not in (float, int) or not 0 < calibration_fraction < 1:
        raise ValueError("calibration_fraction must be in (0,1)")
    if type(downsample) is not int or downsample < 1:
        raise ValueError("downsample must be a positive integer")
    split = int(len(normal_train) * (1-calibration_fraction))
    if split < 2 or len(normal_train)-split < downsample:
        raise ValueError("Insufficient normal rows for PCA fit/calibration at this downsample")
    prepared = prepare_data(normal_train[:split], test, labels, downsample=downsample)
    calibration, _ = downsample_median_mode(normal_train[split:], None, downsample)
    calibration = (calibration - prepared.mean) / prepared.scale
    return PCAData(prepared.train, calibration, prepared.test, prepared.labels,
                   prepared.mean, prepared.scale, split)
