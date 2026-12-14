from __future__ import annotations

import csv
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

LABEL_KEYS = ("y", "label", "labels", "test_label")
LEGACY_DATASET_SOURCES = {
    "iTrust official SWaT 2015 Excel": "SWaT",
    "CCM-TAD public USF Box / WADI 2017 raw CSV mirror": "WADI",
    "iTrust official WADI A1 2017 via team Drive; sensor CSV hashes match CCM-TAD": "WADI",
}


def input_provenance(train_path, test_path):
    train = Path(train_path).resolve()
    test = Path(test_path).resolve()
    manifest_path = test.parent / "preprocessing.json"
    if train.parent != test.parent or not manifest_path.is_file():
        return {}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_dataset = LEGACY_DATASET_SOURCES.get(manifest.get("source"))
    if source_dataset and (train.name, test.name) != ("train.npy", "test.npz"):
        return {}
    provenance = {"input_preprocessing": manifest}
    dataset = manifest.get("dataset") or source_dataset
    if dataset:
        provenance["dataset"] = dataset
    return provenance


@dataclass(frozen=True)
class PreparedData:

    train: np.ndarray
    test: np.ndarray
    labels: np.ndarray | None
    mean: np.ndarray
    scale: np.ndarray


def normalize_labels(labels: np.ndarray) -> np.ndarray:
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


@dataclass(frozen=True)
class Measurements:
    values: np.ndarray
    labels: np.ndarray | None
    sensor_names: tuple[str, ...] | None = None
    label_key: str | None = None
    timestamps: np.ndarray | None = None

    def window_timestamps(self, samples, factor):
        if self.timestamps is None:
            return {}
        return {"timestamps": self.timestamps[:samples * factor:factor]}


def _load_csv(path: Path) -> Measurements:
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Reading CSV files requires pandas") from exc

    with path.open(encoding="utf-8-sig", newline="") as handle:
        first = next((line for line in handle if line.strip()), "")
        try:
            delimiter = csv.Sniffer().sniff(first, delimiters=",;\t|").delimiter
        except csv.Error:
            sample = first + handle.readline()
            try:
                delimiter = csv.Sniffer().sniff(sample, delimiters=" :^~").delimiter
            except csv.Error:
                delimiter = ","
        handle.seek(0)
        header = next((row for row in csv.reader(handle, delimiter=delimiter) if row), [])
    names = [name.strip() or f"Unnamed: {i}" for i, name in enumerate(header)]
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate CSV column names in {path}")
    frame = pd.read_csv(path, header=0, names=names, sep=delimiter, encoding="utf-8-sig", engine="python")
    label_columns = [
        column for column in frame.columns
        if (column.lower().replace("_", " ").strip()
            in {"label", "labels", "normal/attack", "attack", "anomaly"}
            or column.lower().startswith("attack lable"))
    ]
    if len(label_columns) > 1:
        raise ValueError(f"Multiple CSV label columns in {path}: {label_columns}. Keep one label column.")
    label_column = next(iter(label_columns), None)
    labels = None
    if label_column is not None:
        raw_labels = frame.pop(label_column)
        if label_column.lower().startswith("attack lable"):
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
    return Measurements(frame.to_numpy(dtype=np.float64), labels, tuple(frame.columns), label_column)


def load_measurements(
    path: str | Path,
    *,
    data_key: str | None = None,
    label_key: str | None = None,
    label_candidates: tuple[str, ...] = LABEL_KEYS,
) -> Measurements:

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    selected_label_key = None
    timestamps = None
    if path.suffix.lower() in {".csv", ".txt"}:
        return _load_csv(path)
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
                (key for key in label_candidates if key in keys), None
            )
            if "timestamps" in keys:
                timestamps = archive["timestamps"]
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
    if timestamps is not None and timestamps.shape != (len(values),):
        raise ValueError("Timestamps and measurements have different time lengths")
    return Measurements(values, labels, label_key=selected_label_key, timestamps=timestamps)


def load_array(path, *, data_key=None, label_key=None):
    data = load_measurements(path, data_key=data_key, label_key=label_key)
    return data.values, data.labels


def load_pair(train_path, test_path, *, data_key=None, label_key=None):
    # Reference labels are optional, including when a custom test key was requested.
    candidates = (label_key, *LABEL_KEYS) if label_key else LABEL_KEYS
    train = load_measurements(train_path, data_key=data_key, label_candidates=candidates)
    if train.labels is not None and train.labels.any():
        raise ValueError("Expected an all-normal reference training dataset")
    test = load_measurements(test_path, data_key=data_key, label_key=label_key)
    if train.sensor_names is not None and test.sensor_names is not None:
        if set(train.sensor_names) != set(test.sensor_names):
            raise ValueError("CSV training and test sensor names differ")
        if train.sensor_names != test.sensor_names:
            order = [test.sensor_names.index(name) for name in train.sensor_names]
            test = replace(test, values=test.values[:, order], sensor_names=train.sensor_names)
    return train, test


def downsample_median_mode(
    values: np.ndarray,
    labels: np.ndarray | None,
    factor: int,
) -> tuple[np.ndarray, np.ndarray | None]:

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
    ones = label_groups.sum(axis=1)
    reduced_labels = (ones > factor - ones).astype(np.int8)
    return reduced, reduced_labels


def validated_matrix(values, name):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or 0 in values.shape:
        raise ValueError(f"{name} must be a non-empty (time, sensors) matrix")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains NaN/Inf; clean missing values explicitly")
    return values


def normal_mean_std(train):
    train = validated_matrix(train, "train")
    return np.mean(train, axis=0), np.std(train, axis=0, ddof=0)


def reference_statistics(train):
    mean, scale = normal_mean_std(train)
    return mean, np.where(scale > 0, scale, 1.0)


def prepare_test(test, labels, mean, scale, downsample):
    test = validated_matrix(test, "test")
    if test.shape[1] != len(mean):
        raise ValueError("Train and test arrays have different sensor counts")
    if labels is not None:
        labels = normalize_labels(labels)
        if len(labels) != len(test):
            raise ValueError("Labels and test data must have the same length")
    reduced, labels = downsample_median_mode(test, labels, downsample)
    return (reduced - mean) / scale, labels


def prepare_data(train, test, labels=None, *, downsample=10) -> PreparedData:
    mean, scale = reference_statistics(train)
    values, truth = prepare_test(test, labels, mean, scale, downsample)
    return PreparedData((train - mean) / scale, values, truth, mean, scale)
