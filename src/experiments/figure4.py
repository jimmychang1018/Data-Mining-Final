import argparse
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from src.plot.figure4 import render_figure4
from src.analysis.operator_snapshots import run_with_snapshots
from src.step1.data import downsample_median_mode
from src.step1.wadi import load_wadi_cache
from src.step3.threshold import threshold_statistics
from src.step4 import TOPOMA

PROJECT = Path(__file__).resolve().parents[2]
DOWNSAMPLE = 10


@dataclass
class WadiSeries:
    measurements: np.ndarray
    labels: np.ndarray
    sensor_names: list[str]
    original_indices: list[int]
    mean: np.ndarray
    scale: np.ndarray
    raw_shape: tuple
    train_rows: int


def training_statistics(train):
    count = 0
    mean = np.zeros(train.shape[1])
    squared_deviations = np.zeros_like(mean)
    for start in range(0, len(train), 20_000):
        block = train[start:start + 20_000]
        if not np.isfinite(block).all():
            raise ValueError("Non-finite WADI training measurement")
        block_mean = block.mean(axis=0)
        shift = block_mean - mean
        total = count + len(block)
        squared_deviations += ((block - block_mean) ** 2).sum(axis=0) + shift**2 * count * len(block) / total
        mean += shift * len(block) / total
        count = total
    scale = np.sqrt(squared_deviations / count)
    return mean, np.where(scale > 0, scale, 1)


def load_wadi(data_dir, excluded):
    train, raw, labels, names = load_wadi_cache(data_dir)
    if set(excluded).difference(names):
        raise ValueError(f"Unknown WADI sensor in exclusion list: {excluded}")
    kept = [i for i, name in enumerate(names) if name not in excluded]
    if len(kept) < 6:
        raise ValueError("Need at least six sensors for the top and bottom rankings")
    if not np.isfinite(raw).all():
        raise ValueError("Non-finite WADI test measurement")
    mean, scale = training_statistics(train)
    windows, labels = downsample_median_mode(raw, labels, DOWNSAMPLE)
    standardized = (windows - mean) / scale
    return WadiSeries(standardized[:, kept], labels, [names[i] for i in kept], kept,
                      mean[kept], scale[kept], raw.shape, len(train))


def analyze_peak(series, model_config):
    detector = model_config if isinstance(model_config, TOPOMA) else TOPOMA(**model_config)
    detection = detector.detect(series.measurements)
    peak = int(np.argmax(detection.scores))
    if not 0 < peak < len(detection.scores) - 1:
        raise ValueError(f"Peak at index {peak} requires observations on both sides")
    _, ema, local, replay = run_with_snapshots(series.measurements, detector, [peak, peak + 1])
    np.testing.assert_allclose(replay, detection.scores[:peak + 2], rtol=1e-10, atol=1e-10)
    means, stds, thresholds = threshold_statistics(detection.scores, asdict(detector))
    np.testing.assert_allclose(thresholds, detection.thresholds)
    return peak, detection, means, stds, {"local": local, "ema": ema}


def sensor_rankings(series, differences, output_file):
    summaries, orders = {}, {}
    with output_file.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["operator", "rank", "sensor_index", "original_sensor_index", "sensor",
                         "absolute_diagonal_change"])
        for kind, change in differences.items():
            diagonal = np.diag(change)
            order = np.argsort(-diagonal, kind="stable")
            orders[kind] = order
            summaries[kind] = {
                "top3": [series.sensor_names[i] for i in order[:3]],
                "bottom3": [series.sensor_names[i] for i in order[-3:]],
                "max_matrix_change": float(change.max()),
            }
            for rank, i in enumerate(order, 1):
                writer.writerow((kind, rank, i, series.original_indices[i], series.sensor_names[i], diagonal[i]))
    return summaries, orders


def run_figure4(data_dir, output_dir, config, *, report_only=False):
    if config.get("preprocessing", {}).get("downsample", DOWNSAMPLE) != DOWNSAMPLE:
        raise ValueError(f"Figure 4 requires preprocessing.downsample={DOWNSAMPLE}")
    excluded = config["excluded_sensors"]
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"Output directory must be empty: {output_dir}")
    if excluded and output_dir.name == "figure4_abcd_output":
        raise ValueError("Specify a separate output directory for exclusion experiments")
    series = load_wadi(data_dir, excluded)
    detector = TOPOMA(**config["model"])
    peak, detection, means, stds, snapshots = analyze_peak(series, detector)
    output_dir.mkdir(parents=True, exist_ok=True)
    differences = {kind: np.abs(after - before) for kind, (before, after) in snapshots.items()}
    rankings, orders = sensor_rankings(series, differences, output_dir / "sensor_ranking.csv")
    test_file = data_dir / "test.npz"
    summary = {
        "input": "WADI/test.npz" if report_only else str(test_file), "input_sha256": hashlib.sha256(test_file.read_bytes()).hexdigest(),
        "raw_shape": series.raw_shape, "processed_shape": series.measurements.shape,
        "train_rows": series.train_rows, "excluded_sensors": excluded,
        "crop_train_rows": 0, "downsample": DOWNSAMPLE,
        "discarded_test_tail": series.raw_shape[0] % DOWNSAMPLE, "parameters": asdict(detector),
        "peak_index_zero_based": peak, "peak_step_one_based": peak + 1,
        "peak_raw_rows_zero_based": [peak * DOWNSAMPLE, (peak + 1) * DOWNSAMPLE - 1],
        "peak_score": float(detection.scores[peak]), "peak_threshold": float(detection.thresholds[peak]),
        "peak_ground_truth": int(series.labels[peak]),
        "comparison": "before excludes x[t]; after includes x[t], shifts history by one processed sample",
        "caveat": "Paper does not specify precise operator snapshot indices or epsilon. Adjacent local Eq2 "
                  f"and EMA Eq4 snapshots are supplied; {len(series.sensor_names)}-sensor ablation, not exact paper reproduction.",
        **rankings,
    }
    if not report_only:
        summary.update(sensor_names=series.sensor_names, original_sensor_indices=series.original_indices)
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if not report_only:
        np.savez_compressed(output_dir / "operators_and_scores.npz", local_before=snapshots["local"][0],
                            local_after=snapshots["local"][1], ema_before=snapshots["ema"][0],
                            ema_after=snapshots["ema"][1], scores=detection.scores, thresholds=detection.thresholds,
                            mean_statistic=means, stddev_statistic=stds, labels=series.labels, peak_index=peak,
                            mean=series.mean, scale=series.scale)
        (output_dir / "config_used.json").write_text(json.dumps({**config, "model": asdict(detector)}, indent=2), encoding="utf-8")
    render_figure4(output_dir, series, detection, peak, means, stds, differences, orders,
                   excluded, config["paper_color_max"], report_only=report_only)
    print(f"Saved to {output_dir}, peak index {peak}, score {detection.scores[peak]}")


def main():
    parser = argparse.ArgumentParser(description="Compare local and moving-average projection matrices at the peak WADI score.")
    parser.add_argument("--config", type=Path, default=PROJECT / "configs/figure4_ema.json")
    parser.add_argument("--data-dir", "--data", type=Path)
    parser.add_argument("--output-dir", "--output", type=Path)
    parser.add_argument("--report-only", action="store_true", help="Write the six report panels, ranking and summary")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    run_figure4(args.data_dir or PROJECT / config["data_dir"], args.output_dir or PROJECT / config["output_dir"],
                config, report_only=args.report_only)


if __name__ == "__main__":
    main()
