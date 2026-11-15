"""Strict JSON configuration for PCA; independent from TOPOMA parameters."""

from dataclasses import fields
import json
from pathlib import Path

from src.utils.config import load_logging_config
from .detector import PCAConfig


def load_pca_config(path: str | Path) -> tuple[PCAConfig, int, dict]:
    """Return (validated PCAConfig, downsample, complete JSON config)."""
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict) or set(config) != {"model", "preprocessing", "logging"}:
        raise ValueError("PCA config requires exactly model, preprocessing, logging")
    model = config["model"]
    if not isinstance(model, dict) or set(model) != {field.name for field in fields(PCAConfig)}:
        raise ValueError("PCA config.model keys must match PCAConfig fields")
    preprocessing = config["preprocessing"]
    if not isinstance(preprocessing, dict) or set(preprocessing) != {"downsample"}:
        raise ValueError("PCA preprocessing requires exactly downsample")
    factor = preprocessing["downsample"]
    if type(factor) is not int or factor < 1:
        raise ValueError("PCA downsample must be a positive integer")
    load_logging_config(path)
    return PCAConfig(**model), factor, config
