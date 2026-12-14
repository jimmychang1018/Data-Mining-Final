import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.checksum import sha256
from .cache import stage_cache
from .data import normalize_labels

RAW_FILES = ("WADI_14days.csv", "WADI_attackdata.csv", "Attack_label.csv", "WADI_attacklabels.csv")
ARRAY_FILES = ("train.npy", "test.npz")


def cache_needs_raw_verification(folder, manifest):
    return (not {"output_sha256", "raw_sha256"}.issubset(manifest)
            and all((folder / name).is_file() for name in RAW_FILES))


def causal_fill(frame: pd.DataFrame, fallback: pd.Series) -> pd.DataFrame:
    return frame.ffill().fillna(fallback)


def interval_labels(timestamps: pd.Series, intervals: pd.DataFrame) -> np.ndarray:
    labels = np.zeros(len(timestamps), dtype=np.int8)
    for _, event in intervals.iterrows():
        start = pd.to_datetime(event["Date"] + " " + event["Start Time"], format="%m/%d/%Y %H:%M:%S")
        end = pd.to_datetime(event["Date"] + " " + event["End Time"], format="%m/%d/%Y %H:%M:%S")
        if end < start:
            raise ValueError("Attack interval ends before it starts")
        labels[(timestamps >= start) & (timestamps <= end)] = 1
    return labels


def load_wadi_cache(folder):
    meta = json.loads((folder / "preprocessing.json").read_text(encoding="utf-8"))
    if "raw_sha256" in meta:
        for name in RAW_FILES:
            path = folder / name
            if path.is_file() and meta["raw_sha256"].get(name) != sha256(path):
                raise ValueError(f"WADI raw checksum mismatch for {name}; rebuild the cache in a new directory")
    if "output_sha256" in meta:
        if meta["output_sha256"] != {name: sha256(folder / name) for name in ARRAY_FILES}:
            raise ValueError("WADI cache checksum mismatch")
    verify_from_raw = cache_needs_raw_verification(folder, meta)
    train = np.load(folder / ARRAY_FILES[0], mmap_mode="r", allow_pickle=False)
    with np.load(folder / ARRAY_FILES[1], allow_pickle=False) as archive:
        test, labels = archive["x"], normalize_labels(archive["y"])
        timestamps = archive["timestamps"] if verify_from_raw and "timestamps" in archive else None
    names = meta.get("sensor_names")
    if (not isinstance(names, list) or len(names) != 127
            or not all(isinstance(name, str) and name.strip() for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("Expected 127 unique WADI sensor names")
    for key, values in (("train_shape", train), ("test_shape", test)):
        if values.ndim != 2 or len(values) == 0 or values.shape[1] != len(names):
            raise ValueError(f"Invalid WADI sensor dimensions: {key}")
        if key in meta and list(values.shape) != meta[key]:
            raise ValueError(f"WADI cache disagrees with manifest: {key}")
    if len(labels) != len(test):
        raise ValueError("WADI labels and test data have different lengths")
    if "true_anomalies" in meta and int(labels.sum()) != meta["true_anomalies"]:
        raise ValueError("WADI label count disagrees with manifest")
    if verify_from_raw:
        normal, attack, raw_labels, raw_times, raw_meta = _read_raw(folder)
        if (names != raw_meta["sensor_names"] or not np.array_equal(train, normal)
                or not np.array_equal(test, attack) or not np.array_equal(labels, raw_labels)
                or (timestamps is not None and not np.array_equal(timestamps, raw_times))):
            raise ValueError("WADI legacy cache disagrees with the raw data; rebuild in a new directory")
    return train, test, labels, names


def _read_raw(folder):
    source_hashes = {name: sha256(folder / name) for name in RAW_FILES}
    print("Reading WADI raw CSVs (normal header at line 5)...")
    train = pd.read_csv(folder / "WADI_14days.csv", skiprows=4)
    test = pd.read_csv(folder / "WADI_attackdata.csv")
    for frame in (train, test):
        frame.columns = [str(name).strip().split("\\")[-1] for name in frame.columns]
        if frame.columns.duplicated().any():
            raise ValueError("Duplicate WADI sensor names")
    timestamps = pd.to_datetime(test["Date"] + " " + test["Time"], format="%m/%d/%Y %I:%M:%S.%f %p")
    if not timestamps.diff().dropna().eq(pd.Timedelta(seconds=1)).all():
        raise ValueError("WADI test is not a consecutive 1-second series")
    labels = interval_labels(timestamps, pd.read_csv(folder / "WADI_attacklabels.csv"))
    published = pd.read_csv(folder / "Attack_label.csv")
    published_time = pd.to_datetime(published["Date"] + " " + published["Time"])
    if not np.array_equal(timestamps.to_numpy(), published_time.to_numpy()):
        raise ValueError("WADI label and sensor timestamps are not aligned")
    if not np.array_equal(labels, published["Attack"].to_numpy()):
        raise ValueError("WADI interval labels disagree with provided point labels")
    train = train.drop(columns=["Row", "Date", "Time"])
    test = test.drop(columns=["Row", "Date", "Time"])
    if set(train.columns) != set(test.columns):
        raise ValueError("Train/test WADI sensors differ")
    test = test[train.columns]
    missing_train = train.isna().sum()
    missing_test = test.isna().sum()
    inactive = train.columns[train.isna().all()].tolist()
    fallback = train.mean().fillna(0.)
    train = causal_fill(train, fallback)
    test = causal_fill(test, fallback)
    train[inactive] = 0.
    test[inactive] = 0.
    if not np.isfinite(train.to_numpy()).all() or not np.isfinite(test.to_numpy()).all():
        raise ValueError("Non-finite WADI values remain")
    manifest = {
        "dataset": "WADI",
        "source": "CCM-TAD public USF Box / WADI 2017 raw CSV mirror",
        "source_url": "https://usf.box.com/s/rov7qj1234o6yxzgnj41mpj0560bvtqe",
        "raw_sampling_seconds": 1,
        "train_shape": list(train.shape), "test_shape": list(test.shape),
        "sensor_names": train.columns.tolist(), "true_anomalies": int(labels.sum()),
        "inactive_all_missing_train_sensors": inactive,
        "missing_train": {k: int(v) for k, v in missing_train.items() if v},
        "missing_test": {k: int(v) for k, v in missing_test.items() if v},
        "policy": "forward-fill then train-only mean; all-missing training sensors zeroed on both splits",
        "label_verification": "exact match to inclusive interval labels AND all sensor timestamps",
        "paper_missing_value_policy": "not specified; this explicit policy is an implementation assumption",
    }
    if any(sha256(folder / name) != expected for name, expected in source_hashes.items()):
        raise ValueError("WADI raw data changed during conversion; retry with stable inputs")
    manifest["raw_sha256"] = source_hashes
    return (train.to_numpy(dtype=np.float64), test.to_numpy(dtype=np.float64),
            labels, timestamps.to_numpy(dtype="datetime64[ns]"), manifest)


def prepare_wadi(folder: Path, output_dir: Path | None = None) -> dict:
    output_dir = folder if output_dir is None else output_dir
    with stage_cache(output_dir) as staging:
        train, test, labels, timestamps, manifest = _read_raw(folder)
        np.save(staging / "train.npy", train)
        np.savez_compressed(staging / "test.npz", x=test, y=labels, timestamps=timestamps)
        manifest["output_sha256"] = {name: sha256(staging / name) for name in ARRAY_FILES}
        (staging / "preprocessing.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    details = ("train_shape", "test_shape", "true_anomalies", "inactive_all_missing_train_sensors",
               "label_verification")
    print(json.dumps({name: manifest[name] for name in details}, indent=2))
    return manifest
