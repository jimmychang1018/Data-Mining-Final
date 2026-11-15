"""Data preparation for the formulation in Section 3.1 and experiments in 4.2."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class PreparedData:
    """Standardized train/test measurements and optional test labels."""

    train: np.ndarray
    test: np.ndarray
    labels: np.ndarray | None
    mean: np.ndarray
    scale: np.ndarray


def normalize_labels(labels: np.ndarray) -> np.ndarray:
    """Return binary labels; reject missing or ambiguous label encodings."""
    raw = np.asarray(labels)
    if raw.ndim not in (1, 2) or (raw.ndim == 2 and raw.shape[1] != 1):
        raise ValueError("Labels must have shape (time,) or (time, 1)")
    raw = raw.reshape(-1)
    if raw.dtype.kind in "biuf":
        if not np.isin(raw, [0, 1]).all():
            raise ValueError("Numeric labels must be 0=normal, 1=anomaly")
        return raw.astype(np.int8)
    mapping = {"normal": 0, "attack": 1, "0": 0, "1": 1,
               "false": 0, "true": 1, "anomaly": 1}
    names = ["".join(str(value).lower().split()) for value in raw]
    unknown = set(names) - mapping.keys()
    if unknown:
        raise ValueError(f"Unknown labels: {sorted(unknown)}")
    return np.array([mapping[name] for name in names], dtype=np.int8)


def _load_csv(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover - only reached without optional CSV dep
        raise RuntimeError("Reading CSV files requires pandas") from exc

    frame = pd.read_csv(path, sep=None, engine="python")
    frame.columns = [str(column).strip() for column in frame.columns]
    label_column = next(
        (
            column
            for column in frame.columns
            if (column.lower().replace("_", " ").strip()
                in {"label", "labels", "normal/attack", "attack", "anomaly"}
                or column.lower().startswith("attack lable"))
        ),
        None,
    )
    labels = None
    if label_column is not None:
        raw_labels = frame.pop(label_column)
        if label_column.lower().startswith("attack lable"):
            # WADI A2 explicitly uses 1=normal, -1=attack.
            numeric = pd.to_numeric(raw_labels, errors="raise").to_numpy()
            if not np.isin(numeric, [-1, 1]).all():
                raise ValueError("WADI Attack LABLE must use 1=normal, -1=attack")
            labels = (numeric == -1).astype(np.int8)
        else:
            labels = normalize_labels(raw_labels.to_numpy())

    ignored = {"timestamp", "date", "time", "row", "row number", "unnamed: 0"}
    frame = frame.drop(
        columns=[column for column in frame if column.lower().strip() in ignored],
        errors="ignore",
    )
    for column in frame.columns:
        if frame[column].dtype.kind not in "biufc":
            frame[column] = pd.to_numeric(
                frame[column].astype(str).str.replace(",", ".", regex=False),
                errors="raise",
            )
    if frame.empty:
        raise ValueError(f"No numeric sensor columns found in {path}")
    return frame.to_numpy(dtype=np.float64), labels


def load_array(
    path: str | Path,
    *,
    data_key: str | None = None,
    label_key: str | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Load an ``(time, sensors)`` array and optional labels from NPY/NPZ/CSV."""

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() in {".csv", ".txt"}:
        values, labels = _load_csv(path)
    elif path.suffix.lower() == ".npy":
        values = np.load(path, allow_pickle=False)
        labels = None
    elif path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            keys = archive.files
            selected_data_key = data_key or next(
                (key for key in ("x", "data", "test", "train") if key in keys), None
            )
            if selected_data_key is None:
                raise ValueError(f"Cannot infer data key from {keys}; pass --data-key")
            selected_label_key = label_key or next(
                (key for key in ("y", "label", "labels", "test_label") if key in keys), None
            )
            values = archive[selected_data_key]
            labels = archive[selected_label_key] if selected_label_key else None
    else:
        raise ValueError(f"Unsupported input type: {path.suffix}")

    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or 0 in values.shape:
        raise ValueError(f"Expected a 2-D (time, sensors) array, got {values.shape}")
    if labels is not None:
        labels = normalize_labels(labels)
        if labels.shape[0] != values.shape[0]:
            raise ValueError("Labels and measurements have different time lengths")
    return values, labels


def downsample_median_mode(
    values: np.ndarray,
    labels: np.ndarray | None,
    factor: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Downsample by sensor median and binary-label mode, as in Section 4.2."""

    if factor < 1:
        raise ValueError("downsample factor must be at least 1")
    if factor == 1:
        return values, labels
    groups = values.shape[0] // factor
    if groups == 0:
        raise ValueError("downsample factor is larger than the dataset")
    usable = groups * factor
    reduced = np.median(values[:usable].reshape(groups, factor, -1), axis=1)
    if labels is None:
        return reduced, None
    label_groups = labels[:usable].reshape(groups, factor)
    # np.argmax([zero_count, one_count]) resolves an exact tie to normal (0).
    ones = label_groups.sum(axis=1)
    reduced_labels = (ones > factor - ones).astype(np.int8)
    return reduced, reduced_labels


def prepare_data(
    train: np.ndarray,
    test: np.ndarray,
    labels: np.ndarray | None = None,
    *,
    downsample: int = 10,
) -> PreparedData:
    """First downsample test rows, then standardize with normal-train statistics (§4.2).

    Inputs must have matching sensor columns, in the same order. Missing values
    must be handled explicitly upstream; no future-dependent imputation is used.
    Normal training rows stay at their original resolution as the source of
    per-sensor mean and scale. The test median is computed before applying them.
    """
    train = np.asarray(train, dtype=np.float64)
    test = np.asarray(test, dtype=np.float64)
    for name, values in (("train", train), ("test", test)):
        if values.ndim != 2 or 0 in values.shape:
            raise ValueError(f"{name} must be a non-empty (time, sensors) matrix")
        if not np.isfinite(values).all():
            raise ValueError(f"{name} contains NaN/Inf; clean missing values explicitly")
    if labels is not None:
        labels = normalize_labels(labels)
        if len(labels) != len(test):
            raise ValueError("Labels and test data must have the same length")
    if train.shape[1] != test.shape[1]:
        raise ValueError("Train and test arrays have different sensor counts")
    # Step 1a: compress raw test rows and labels before any scaling.
    test_reduced, labels_reduced = downsample_median_mode(test, labels, downsample)
    # Step 1b: estimate scale from the normal training set and apply it afterward.
    mean = np.mean(train, axis=0)
    scale = np.std(train, axis=0, ddof=0)
    scale = np.where(scale > 0.0, scale, 1.0)
    return PreparedData(
        train=(train - mean) / scale,
        test=(test_reduced - mean) / scale,
        labels=labels_reduced,
        mean=mean,
        scale=scale,
    )

