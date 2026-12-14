import argparse
import csv
import json
from pathlib import Path
from dataclasses import asdict

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.step1.data import load_array
from src.step3.threshold import threshold_statistics
from src.step4.detector import TOPOMA, binary_metrics
from src.experiments.figure3.synthetic import draw_sensors


def event_table(events, scores, thresholds, predictions):
    rows = []
    for ev in events:
        a, b = ev["start"], ev["end"]
        after = slice(b, min(b + 5, len(scores)))
        rows.append(dict(
            id=ev["id"], name=ev["name"], length=b - a,
            max_score=float(scores[a:b].max()),
            threshold_at_start=float(thresholds[a]),
            hit=int(predictions[a:b].sum()),
            hit_after=int(predictions[after].sum()),
        ))
    return rows


def plot_fig3ab(x, events, scores, mean_stat, std_stat, thresholds, out):
    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(7, 8))
    draw_sensors(ax_a, x, events)

    ax_b.plot(scores, lw=1.5, label="anomaly score")
    ax_b.plot(mean_stat, lw=1.5, label="mean statistic")
    ax_b.plot(std_stat, lw=1.5, label="stddev statistic")
    ax_b.plot(thresholds, lw=1.5, label="threshold")
    ax_b.set_xlabel("Time step")
    ax_b.set_ylabel("Detection output")
    ax_b.legend(fontsize=9, loc="upper right")
    ax_b.set_title("(b) our detection result")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Reproduce Fig. 3(a)(b) on synthetic data")
    parser.add_argument("--data-dir", "--data", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--config", type=Path, default=Path("configs/synthetic/config.json"))
    parser.add_argument("--output-dir", "--out", type=Path, default=Path("result/fig3_synthetic"))
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config.get("preprocessing", {}).get("downsample", 1) != 1:
        parser.error("Figure 3 events use raw time steps and require preprocessing.downsample=1")
    model_cfg = config["model"]
    x, labels = load_array(args.data_dir / "test.npz", data_key="x", label_key="y")
    events = json.loads((args.data_dir / "events.json").read_text(encoding="utf-8"))["events"]

    detector = TOPOMA(**model_cfg)
    result = detector.detect(x)
    mean_stat, std_stat, thresholds = threshold_statistics(result.scores, asdict(detector))
    assert np.allclose(thresholds, result.thresholds), "重算的門檻和 detector 不一致"

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(args.output_dir / "detection.npz", scores=result.scores, thresholds=result.thresholds,
             predictions=result.predictions, labels=labels,
             mean_stat=mean_stat, std_stat=std_stat)
    plot_fig3ab(x, events, result.scores, mean_stat, std_stat, result.thresholds,
                args.output_dir / "fig3ab.png")

    print(f"{'#':>2} {'name':<12} {'長度':>4} {'最高分數':>8} {'起點門檻':>8} {'抓到':>6} {'結束後5步':>8}")
    rows = event_table(events, result.scores, result.thresholds, result.predictions)
    with (args.output_dir / "events.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, ("id", "name", "length", "max_score",
                                         "threshold_at_start", "hit", "hit_after"))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(f"{r['id']:>2} {r['name']:<12} {r['length']:>4} {r['max_score']:>8.3f} "
              f"{r['threshold_at_start']:>8.3f} {r['hit']:>3}/{r['length']:<3} {r['hit_after']:>8}")
    metrics = binary_metrics(labels, result.predictions)
    with (args.output_dir / "overall_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=metrics.keys())
        writer.writeheader()
        writer.writerow(metrics)
    print("整體：", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()})
    print("存到", args.output_dir)


if __name__ == "__main__":
    main()
