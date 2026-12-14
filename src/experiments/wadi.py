import argparse
import csv
from pathlib import Path

import numpy as np

from src.experiments.startup.warmup import warmup_table
from src.step1.compression import compress_above_bound, normal_upper_bounds
from src.step1.data import downsample_median_mode
from src.step1.wadi import load_wadi_cache
from src.step4 import binary_metrics
from src.utils.config import load_config

WEIGHTS = (0, .10, .20, .25, .30, .50, 1)
MARGINS = (0, 3, 5, 10, 15, 20)
CONFIG = Path(__file__).resolve().parents[2] / "configs/wadi/config.json"


def metrics(truth, prediction, midpoint):
    scores = binary_metrics(truth, prediction)
    negatives = scores["fp"] + scores["tn"]
    scores["false_positive_rate"] = scores["fp"] / negatives if negatives else 0.0
    scores["later_tp"] = binary_metrics(truth[midpoint:], prediction[midpoint:])["tp"]
    return scores


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Reproduce the WADI threshold-weight and logarithmic compression experiments.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    model, factor = load_config(CONFIG)
    train, raw, labels, _ = load_wadi_cache(args.data_dir)
    x, truth = downsample_median_mode(raw, labels, factor)
    midpoint = 24 * 3600 // factor
    if train.shape != (1209601, 127) or x.shape != (17280, 127):
        parser.error("Expected the prepared WADI 2017 training and test data.")
    if np.count_nonzero(truth) != 995 or np.count_nonzero(truth[midpoint:]) != 330:
        parser.error("Expected the report's WADI labels (995 total, 330 in the final 24 hours).")

    mean = train.mean(axis=0)
    std = train.std(axis=0)
    scale = np.where(std > 0, std, 1.0)
    baseline = model.detect((x - mean) / scale)

    weight_rows = []
    for weight in WEIGHTS:
        result = model.apply_threshold(baseline.scores, threshold_update="slow_anomaly",
                                       warmup_points=0, anomaly_update_weight=weight)
        predicted = result.predictions
        if weight == 1:
            np.testing.assert_array_equal(predicted, baseline.predictions)
        weight_rows.append(dict(anomaly_update_weight=weight, **metrics(truth, predicted, midpoint)))

    upper = normal_upper_bounds(train, factor, std)
    compression_rows = [
        dict(margin="none", sensors=0, windows=0, **metrics(truth, baseline.predictions, midpoint))
    ]
    for margin in MARGINS:
        changed, triggered = compress_above_bound(x, upper, std, margin)
        predicted = model.detect((changed - mean) / scale).predictions
        compression_rows.append(dict(margin=margin, sensors=int(triggered.any(axis=0).sum()),
                                     windows=int(triggered.any(axis=1).sum()),
                                     **metrics(truth, predicted, midpoint)))

    args.output_dir.mkdir(parents=True)
    periods = []
    for period, part in (("first_24h", slice(None, midpoint)), ("last_24h", slice(midpoint, None)),
                         ("all", slice(None))):
        periods.append(dict(period=period, **binary_metrics(truth[part], baseline.predictions[part])))
    write_csv(args.output_dir / "baseline_periods.csv", periods)
    write_csv(args.output_dir / "weight.csv", weight_rows)
    write_csv(args.output_dir / "compression.csv", compression_rows)
    write_csv(args.output_dir / "warmup.csv", warmup_table(baseline.predictions, truth, (0, 500, 1000, 2000, 5000)))


if __name__ == "__main__":
    main()
