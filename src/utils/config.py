"""Load the experiment's model and preprocessing settings from config.json."""

from __future__ import annotations

from dataclasses import fields
import json
from pathlib import Path

from src.step4 import TOPOMA


def load_logging_config(path: str | Path) -> dict:
    """Read logger settings; log_dir is relative to each timestamped run folder."""
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("config must be a JSON object")
    settings = config.get("logging")
    required = {"log_level", "log_dir", "log_to_console", "console_log_level"}
    if not isinstance(settings, dict) or set(settings) != required:
        raise ValueError(f"config.logging must contain exactly: {sorted(required)}")
    for key in ("log_level", "console_log_level"):
        if settings[key] not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
            raise ValueError(f"config.logging.{key} is not a supported log level")
    if not isinstance(settings["log_dir"], str) or not settings["log_dir"]:
        raise ValueError("config.logging.log_dir must be a nonempty relative path")
    directory = Path(settings["log_dir"])
    if directory.is_absolute() or ".." in directory.parts:
        raise ValueError("config.logging.log_dir must stay inside the run directory")
    if type(settings["log_to_console"]) is not bool:
        raise ValueError("config.logging.log_to_console must be a boolean")
    return settings


def load_config(path: str | Path) -> tuple[TOPOMA, int]:
    """Return a validated (detector, downsample) pair from the exact JSON schema."""
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict) or set(config) != {"model", "preprocessing", "logging"}:
        raise ValueError("config must contain exactly 'model', 'preprocessing' and 'logging'")
    load_logging_config(path)
    model = config["model"]
    required = {field.name for field in fields(TOPOMA)}
    if not isinstance(model, dict) or set(model) != required:
        raise ValueError(f"config.model must contain exactly: {sorted(required)}")
    for name in required - {"norm", "history_size"}:
        if isinstance(model[name], bool) or not isinstance(model[name], (int, float)):
            raise ValueError(f"config.model.{name} must be numeric")
    if type(model["history_size"]) is not int:
        raise ValueError("config.model.history_size must be an integer")
    preprocessing = config["preprocessing"]
    if not isinstance(preprocessing, dict) or set(preprocessing) != {"downsample"}:
        raise ValueError("config.preprocessing must contain exactly 'downsample'")
    downsample = preprocessing["downsample"]
    if type(downsample) is not int or downsample < 1:
        raise ValueError("config.preprocessing.downsample must be a positive integer")
    if not isinstance(model["norm"], str):
        raise ValueError("config.model.norm must be a string ('l2' or 'linf')")
    return TOPOMA(**model), downsample
