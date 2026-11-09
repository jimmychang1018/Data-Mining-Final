"""Recompute experiment metrics and compare with the printed Table 1 values."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .detector import binary_metrics


def evaluate_result(result_path: str | Path) -> dict:
    """Return metrics, confusion counts, provenance, and optional run metadata.

    Requires nonempty, aligned binary labels/predictions from a detector NPZ.
    Recalculates from arrays; saved JSON metrics are never used as the result.
    """
    path = Path(result_path)
    with np.load(path, allow_pickle=False) as archive:
        if not {"labels", "predictions"}.issubset(archive.files):
            raise ValueError("Result NPZ must contain labels and predictions")
        labels, predictions = archive["labels"], archive["predictions"]
        for name, values in (("labels", labels), ("predictions", predictions)):
            if values.ndim != 1 or values.size == 0 or not np.isin(values, [0, 1]).all():
                raise ValueError(f"{name} must be a nonempty 1-D binary array (0/1)")
        if labels.shape != predictions.shape:
            raise ValueError("labels and predictions must have equal lengths")
        if {"scores", "thresholds"}.issubset(archive.files):
            scores, thresholds = archive["scores"], archive["thresholds"]
            for name, values in (("scores", scores), ("thresholds", thresholds)):
                if values.shape != labels.shape or not np.isfinite(values).all():
                    raise ValueError(f"{name} must be finite and aligned with labels")
            if not np.array_equal(predictions, scores > thresholds):
                raise ValueError("Stored predictions do not match scores > thresholds")
    sidecar = path.with_suffix(".json")
    metadata = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else {}
    if not isinstance(metadata, dict):
        raise ValueError("Result metadata must be a JSON object")
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {
        "result_path": str(path.resolve()),
        "result_sha256": digest.hexdigest(),
        "samples": int(labels.size),
        "true_anomalies": int(labels.sum()),
        "predicted_anomalies": int(predictions.sum()),
        **binary_metrics(labels, predictions),
        "metadata": metadata,
    }


def compare_with_paper(metrics: dict, paper_csv: str | Path, dataset: str) -> list[dict]:
    """Return one comparison row per paper method, with signed metric gaps.

    Paper P/R percentages are divided by 100; F1 is kept as printed (0–1).
    ``delta_*`` = implemented method - paper method, on the 0–1 scale.
    ``delta_*_pp`` multiplies that difference by 100 (percentage points).
    """
    dataset = dataset.upper()
    if dataset not in {"SWAT", "WADI"}:
        raise ValueError("dataset must be SWaT or WADI")
    metadata = metrics.get("metadata", {})
    implementation_method = metadata.get("method", "TOPOMA")
    if not isinstance(implementation_method, str) or not implementation_method:
        raise ValueError("Result method must be a nonempty string")
    if metadata.get("dataset") is not None and str(metadata["dataset"]).upper() != dataset:
        raise ValueError("Requested dataset does not match result metadata")
    comparisons = []
    seen = set()
    with Path(paper_csv).open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if row["dataset"].upper() != dataset:
                continue
            method = row["method"]
            if method in seen:
                raise ValueError(f"Duplicate paper row: {dataset}/{method}")
            seen.add(method)
            values = {"precision": float(row["precision_percent"]) / 100,
                      "recall": float(row["recall_percent"]) / 100,
                      "f1": float(row["f1"])}
            comparison = {"dataset": row["dataset"], "implementation_method": implementation_method,
                          "paper_method": method}
            for name, paper_value in values.items():
                if not 0 <= paper_value <= 1:
                    raise ValueError(f"Invalid paper {name}: {paper_value}")
                actual = float(metrics[name])
                comparison[f"paper_{name}"] = paper_value
                comparison[f"implementation_{name}"] = actual
                comparison[f"delta_{name}"] = actual - paper_value
                comparison[f"delta_{name}_pp"] = 100 * (actual - paper_value)
            comparisons.append(comparison)
    if implementation_method not in seen:
        raise ValueError(f"No paper {implementation_method} reference found for {dataset}")
    return comparisons


def write_comparison_report(
    metrics: dict, comparisons: list[dict], output_dir: str | Path, data_note: str
) -> dict[str, str]:
    """Write experiment.csv, comparison.csv, report.json and report.md; return paths."""
    folder = Path(output_dir)
    names = ("experiment.csv", "comparison.csv", "report.json", "report.md")
    paths = {name: folder / name for name in names}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError(f"Comparison outputs exist; select a new directory: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    dataset = comparisons[0]["dataset"]
    method = comparisons[0]["implementation_method"]
    caution = ("Reference comparison only: dataset version, preprocessing and evaluation "
               "protocol have not been verified to match the paper. Other methods are "
               "paper baselines, not rerun experiments. Paper F1 is rounded to 2 decimals.")
    flat = {"dataset": dataset, "method": method,
            **{key: value for key, value in metrics.items() if key != "metadata"},
            "comparison_status": "reference_only", "data_note": data_note}
    # UTF-8 BOM allows Chinese notes to display correctly in Excel.
    for filename, rows in (("experiment.csv", [flat]), ("comparison.csv", comparisons)):
        with paths[filename].open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    report = {"dataset": dataset, "implementation_method": method, "comparison_status": "reference_only",
              "data_note": data_note, "caution": caution,
              "experiment": metrics, "comparison": comparisons}
    paths["report.json"].write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    lines = [f"# {dataset} {method} 實驗與論文 Table 1 比較", "",
             f"結果檔：`{metrics['result_path']}`", "", f"資料說明：{data_note}", "",
             "比較狀態：僅供參考。尚未驗證資料版本、前處理與評估規則完全一致，不能據此宣稱重現論文。",
             "其他方法數值皆為論文引用值，沒有重跑其他模型。F1 保留論文兩位小數，未由 P/R 重算。", "",
             f"樣本 {metrics['samples']}；TP={metrics['tp']}、FP={metrics['fp']}、"
             f"FN={metrics['fn']}、TN={metrics['tn']}。", "",
             f"以下均為 0–1 比例；Δ = 本次 {method} 實作 − 論文方法。", "",
             "| 論文方法 | 論文 P | 實作 P | ΔP | 論文 R | 實作 R | ΔR | 論文 F1 | 實作 F1 | ΔF1 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in comparisons:
        cells = [row["paper_method"]]
        for name in ("precision", "recall", "f1"):
            cells.extend([f"{row[f'paper_{name}']:.6f}",
                          f"{row[f'implementation_{name}']:.6f}",
                          f"{row[f'delta_{name}']:+.6f}"])
        lines.append("| " + " | ".join(cells) + " |")
    paths["report.md"].write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {name: str(path) for name, path in paths.items()}
