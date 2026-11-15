"""Run the WADI paper baseline and the single-channel log-compression variant."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src.config import load_config
from src.step1.data import downsample_median_mode
from src.step4 import binary_metrics

SENSOR = "2B_AIT_002_PV"
ROOT = Path(__file__).resolve().parents[1]


def load_a1(directory):
    manifest = json.loads((directory / "preprocessing.json").read_text(encoding="utf-8"))
    train = np.load(directory / "train.npy", mmap_mode="r")
    with np.load(directory / "test.npz") as test:
        return train, test["x"], test["y"], manifest["sensor_names"]


def read_csv(archive, filename, skiprows=0):
    member, = [name for name in archive.namelist() if Path(name).name == filename]
    with archive.open(member) as stream:
        frame = pd.read_csv(stream, skiprows=skiprows, low_memory=False)
    frame.columns = frame.columns.str.strip()
    return frame


def load_a2(path):
    with ZipFile(path) as archive:
        train = read_csv(archive, "WADI_14days_new.csv")
        test = read_csv(archive, "WADI_attackdataLABLE.csv", skiprows=1)
    label_column, = [name for name in test.columns if name.startswith("Attack LABLE")]
    metadata = ["Row", "Date", "Time"]
    empty = test.drop(columns=label_column).isna().all(axis=1)
    test = test.loc[~empty].copy()
    if not np.array_equal(test["Row"].to_numpy(), np.arange(1, len(test) + 1)):
        raise ValueError("A2 test row IDs must be consecutive starting at 1")
    labels = test.pop(label_column)
    if not labels.isin([-1, 1]).all():
        raise ValueError("A2 labels must be 1 (normal) or -1 (anomaly)")
    train = train.drop(columns=metadata)
    test = test.drop(columns=metadata)
    if set(train.columns) != set(test.columns):
        raise ValueError("A2 train/test sensor columns differ")
    names = train.columns.tolist()
    inactive = train.columns[train.isna().all()]
    fallback = train.mean().fillna(0)
    train = train.ffill().fillna(fallback)
    test = test[names].ffill().fillna(fallback)
    test[inactive] = 0
    return train.to_numpy(), test.to_numpy(), (labels.to_numpy() == -1).astype(np.int8), names


def compress_upper_tail(values, knee, scale):
    """Compress the excess over knee with a monotone logarithm."""
    compressed = values.copy()
    above = values > knee
    compressed[above] = knee + scale * np.log1p((values[above] - knee) / scale)
    return compressed


def evaluate(train, test, labels, names, method):
    if len(names) != 127 or len(set(names)) != 127:
        raise ValueError("Expected 127 distinct WADI sensor columns")
    if train.shape[1] != len(names) or test.shape[1] != len(names):
        raise ValueError("Sensor manifest and measurement dimensions differ")
    model, factor = load_config(ROOT / "configs/wadi/config.json")
    reduced, truth = downsample_median_mode(test, labels, factor)
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale == 0] = 1
    details = {}
    if method == "log-tail":
        index = names.index(SENSOR)
        usable = len(train) // factor * factor
        normal = np.median(train[:usable, index].reshape(-1, factor), axis=1)
        knee = float(np.quantile(normal, 0.999))
        column = reduced[:, index]
        details = dict(sensor=SENSOR, quantile=0.999, knee=knee,
                       scale=float(scale[index]), modified_points=int(np.sum(column > knee)))
        reduced[:, index] = compress_upper_tail(column, knee, scale[index])
    result = model.detect((reduced - mean) / scale)
    cutoff = 86400 // factor
    segments = {
        "full": slice(None), "first_24h": slice(0, cutoff), "after_24h": slice(cutoff, None),
    }
    return dict(method=method, seconds_per_point=factor, sensors=len(names),
                train_rows=len(train), test_rows=len(test), **details, metrics={
        name: binary_metrics(truth[segment], result.predictions[segment])
        for name, segment in segments.items()
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--a1-dir", type=Path, help="Prepared A1 train.npy, test.npz, and preprocessing.json")
    source.add_argument("--a2-zip", type=Path, help="Inner WaDi.A2_19 Nov 2019.zip archive")
    parser.add_argument("--method", choices=("baseline", "log-tail", "both"), default="both")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = load_a1(args.a1_dir) if args.a1_dir else load_a2(args.a2_zip)
    methods = ("baseline", "log-tail") if args.method == "both" else (args.method,)
    version = "A1" if args.a1_dir else "A2"
    output = dict(version=version, results=[evaluate(*data, method) for method in methods])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
