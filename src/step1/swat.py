"""Convert official SWaT Excel files to aligned, unscaled, full-resolution arrays."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from .data import normalize_labels


@dataclass(frozen=True)
class SWaTTable:
    values: np.ndarray
    labels: np.ndarray
    timestamps: np.ndarray
    sensors: tuple[str, ...]
    sheet: str
    header_row: int


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_swat_excel(path: str | Path) -> SWaTTable:
    """Read the official single-sheet workbook, including its optional stage header.

    Preserve row order and all 51 sensor columns. Missing/non-numeric readings,
    unknown labels and invalid timestamps are errors; no imputation is performed.
    """
    path = Path(path)
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        if len(workbook.worksheets) != 1:
            raise ValueError(f"Expected one SWaT worksheet in {path}")
        sheet = workbook.worksheets[0]
        rows = sheet.iter_rows(values_only=True)
        for header_row, row in enumerate(rows, 1):
            columns = [str(value).strip() if value is not None else "" for value in row]
            if "Timestamp" in columns and "Normal/Attack" in columns:
                break
            if header_row >= 10:
                raise ValueError(f"Cannot find SWaT header in first 10 rows: {path}")
        else:
            raise ValueError(f"Missing SWaT header: {path}")
        if any(not name for name in columns) or len(set(columns)) != len(columns):
            raise ValueError(f"Empty or duplicate SWaT column names: {path}")
        sensor_indices = [i for i, name in enumerate(columns)
                          if name not in {"Timestamp", "Normal/Attack"}]
        sensors = tuple(columns[i] for i in sensor_indices)
        if len(sensors) != 51:
            raise ValueError(f"Expected 51 SWaT sensors, got {len(sensors)}: {path}")
        time_index, label_index = columns.index("Timestamp"), columns.index("Normal/Attack")
        # Bounded Python row storage while reading large XML worksheets.
        chunks, pending, times, labels = [], [], [], []
        for row_number, row in enumerate(rows, header_row + 1):
            if len(row) != len(columns) or all(value is None for value in row):
                raise ValueError(f"Empty or malformed SWaT row {row_number}: {path}")
            pending.append([row[i] for i in sensor_indices])
            times.append(row[time_index].strip() if isinstance(row[time_index], str)
                         else row[time_index])
            labels.append(row[label_index])
            if len(pending) == 10000:
                chunks.append(np.asarray(pending, dtype=np.float64))
                pending.clear()
            if len(labels) % 100000 == 0:
                print(f"{path.name}: read {len(labels):,} rows", flush=True)
        if pending:
            chunks.append(np.asarray(pending, dtype=np.float64))
        if not chunks:
            raise ValueError(f"No SWaT measurements: {path}")
        values = np.concatenate(chunks)
        if not np.isfinite(values).all():
            raise ValueError(f"SWaT contains NaN/Inf; no implicit filling is allowed: {path}")
        if any(value is None or value == "" for value in times):
            raise ValueError(f"Missing SWaT timestamp: {path}")
        timestamps = pd.to_datetime(times, format="mixed", dayfirst=True, errors="raise")
        if timestamps.isna().any():
            raise ValueError(f"Missing SWaT timestamp: {path}")
        return SWaTTable(values, normalize_labels(np.asarray(labels)),
                         timestamps.to_numpy(dtype="datetime64[ns]"), sensors,
                         sheet.title, header_row)
    finally:
        workbook.close()


def timestamp_audit(timestamps: np.ndarray) -> dict:
    """Record timing irregularities without resampling or reordering source rows."""
    steps = np.diff(timestamps) / np.timedelta64(1, "s")
    return {
        "first": str(timestamps[0]), "last": str(timestamps[-1]),
        "one_second_steps": int(np.sum(steps == 1)),
        "duplicate_steps": int(np.sum(steps == 0)),
        "backward_steps": int(np.sum(steps < 0)),
        "other_steps": int(np.sum((steps > 0) & (steps != 1))),
        "consecutive_one_second": bool(np.all(steps == 1)),
    }


def prepare_swat(raw_folder: str | Path, output_folder: str | Path,
                 normal_version: str = "v0") -> dict:
    """Create/reuse a verified raw-resolution cache; downsample only in prepare_data.

    Normal v0 retains the initial 30 minutes. Official v1 already removes them.
    Existing unknown/partial/stale caches are refused rather than overwritten.
    """
    if normal_version not in {"v0", "v1"}:
        raise ValueError("normal_version must be v0 or v1")
    raw_folder, output_folder = Path(raw_folder), Path(output_folder)
    sources = {"train": raw_folder / f"SWaT_Dataset_Normal_{normal_version}.xlsx",
               "test": raw_folder / "SWaT_Dataset_Attack_v0.xlsx"}
    source_info = {name: {"path": str(path.resolve()), "sha256": sha256(path)}
                   for name, path in sources.items()}
    manifest_path = output_folder / "preprocessing.json"
    outputs = {name: output_folder / name for name in ("train.npy", "test.npz")}
    if manifest_path.exists() or any(path.exists() for path in outputs.values()):
        if not manifest_path.exists() or not all(path.exists() for path in outputs.values()):
            raise FileExistsError("Incomplete SWaT cache; choose a new --output-dir")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (manifest.get("schema_version") != 1 or manifest.get("sources") != source_info
                or manifest.get("normal_version") != normal_version):
            raise FileExistsError("SWaT cache source/version mismatch; choose a new --output-dir")
        if manifest.get("output_sha256") != {name: sha256(path) for name, path in outputs.items()}:
            raise ValueError("SWaT cache checksum mismatch; choose a new --output-dir")
        print(f"Verified official SWaT cache: {output_folder}", flush=True)
        return manifest

    print(f"Reading official SWaT Normal {normal_version} and Attack v0...", flush=True)
    train, test = load_swat_excel(sources["train"]), load_swat_excel(sources["test"])
    if train.labels.any():
        raise ValueError("SWaT normal reference contains attack labels")
    if set(train.sensors) != set(test.sensors):
        raise ValueError("SWaT train/test sensor names differ")
    order = [test.sensors.index(name) for name in train.sensors]
    test_values = test.values[:, order]
    manifest = {
        "schema_version": 1, "source": "iTrust official SWaT 2015 Excel",
        "normal_version": normal_version, "sources": source_info,
        "layout": "time,sensors", "sensor_names": list(train.sensors),
        "train_shape": list(train.values.shape), "test_shape": list(test_values.shape),
        "true_anomalies": int(test.labels.sum()),
        "train_sheet": train.sheet, "test_sheet": test.sheet,
        "train_header_row": train.header_row, "test_header_row": test.header_row,
        "train_timestamps": timestamp_audit(train.timestamps),
        "test_timestamps": timestamp_audit(test.timestamps),
        "stored_downsample": 1, "standardized": False,
        "missing_value_policy": "reject nonfinite values; no filling or row removal",
        "label_policy": "official workbook Normal/Attack column; whitespace normalized",
        "normal_version_note": "v0 retains initial drainage; v1 supplied by iTrust removes first 30 minutes",
        "detection_preprocessing": "test only: nonoverlapping 10-row sensor median / label mode; "
                                   "ties normal, incomplete tail discarded; scale from all normal train rows",
    }
    output_folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="prepare-", dir=output_folder) as temporary:
        staging = Path(temporary)
        np.save(staging / "train.npy", train.values)
        np.savez_compressed(staging / "test.npz", x=test_values, y=test.labels,
                            timestamps=test.timestamps)
        manifest["output_sha256"] = {name: sha256(staging / name) for name in outputs}
        (staging / "preprocessing.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        for name in (*outputs, "preprocessing.json"):
            # Exclusive creation protects existing data even if another process races us.
            with (output_folder / name).open("xb") as dest, (staging / name).open("rb") as src:
                shutil.copyfileobj(src, dest)
    print(json.dumps({key: manifest[key] for key in
                      ("train_shape", "test_shape", "true_anomalies", "test_timestamps")}, indent=2))
    return manifest


def main() -> None:
    """Prepare official SWaT data as the first step of the detection workflow."""
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--raw-dir", type=Path, default=root / "data/SWaT/Physical")
    parser.add_argument("--output-dir", type=Path,
                        help="Default: data/SWaT/official_<normal-version>")
    parser.add_argument("--normal-version", choices=["v0", "v1"], default="v0")
    args = parser.parse_args()
    args.output_dir = args.output_dir or root / "data/SWaT" / f"official_{args.normal_version}"
    prepare_swat(args.raw_dir, args.output_dir, args.normal_version)


if __name__ == "__main__":
    main()
