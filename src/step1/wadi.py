"""Explicit, train-only missing-value policy and timestamp-verified WADI labels."""

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


def causal_fill(frame: pd.DataFrame, fallback: pd.Series) -> pd.DataFrame:
    """Forward-fill each sensor; leading missing entries use train-only fallback."""
    return frame.ffill().fillna(fallback)


def interval_labels(timestamps: pd.Series, intervals: pd.DataFrame) -> np.ndarray:
    """Return inclusive point labels for the published WADI attack intervals."""
    labels = np.zeros(len(timestamps), dtype=np.int8)
    for _, event in intervals.iterrows():
        start = pd.to_datetime(event["Date"] + " " + event["Start Time"], format="%m/%d/%Y %H:%M:%S")
        end = pd.to_datetime(event["Date"] + " " + event["End Time"], format="%m/%d/%Y %H:%M:%S")
        if end < start:
            raise ValueError("Attack interval ends before it starts")
        labels[(timestamps >= start) & (timestamps <= end)] = 1
    return labels


def prepare_wadi(folder: Path) -> dict:
    """Create train.npy/test.npz with 127 aligned sensors and an audit manifest.

    Input: original 2017 CSVs, interval table and the mirror's point labels.
    Missing readings use only preceding readings, then training means. Sensors
    missing throughout training are kept but disabled (zero on both splits).
    No downsampling or scaling here: these remain the detection config's job.
    """
    outputs = [folder / name for name in ("train.npy", "test.npz", "preprocessing.json")]
    if any(path.exists() for path in outputs):
        raise FileExistsError("Prepared WADI files already exist; use them or choose a new data folder")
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
    np.save(outputs[0], train.to_numpy(dtype=np.float64))
    np.savez_compressed(outputs[1], x=test.to_numpy(dtype=np.float64), y=labels)
    manifest = {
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
    hashes = {}
    for name in ("WADI_14days.csv", "WADI_attackdata.csv", "Attack_label.csv", "WADI_attacklabels.csv"):
        digest = hashlib.sha256()
        with (folder / name).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        hashes[name] = digest.hexdigest()
    manifest["raw_sha256"] = hashes
    outputs[2].write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("train_shape", "test_shape", "true_anomalies", "inactive_all_missing_train_sensors", "label_verification")}, indent=2))
    return manifest
