import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.step4.evaluation import load_labeled_arrays


def segment_table(scores, thresholds, predictions, labels, edges):
    rows = []
    for start, end in zip(edges[:-1], edges[1:]):
        y = labels[start:end]
        p = predictions[start:end]
        normal = int((y == 0).sum())
        fp = int(((p == 1) & (y == 0)).sum())
        fn = int(((p == 0) & (y == 1)).sum())
        rows.append({
            "range": f"[{start}, {end})",
            "normal": normal,
            "fp": fp,
            "fn": fn,
            "fp_rate": fp / normal if normal else float("nan"),
            "threshold_end": float(thresholds[end - 1]),
            "score_median": float(np.median(scores[start:end])),
        })
    return rows


def plot_startup(scores, thresholds, labels, n, out):
    t = np.arange(n)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, scores[:n], lw=0.6, label="score s_t")
    ax.plot(t, thresholds[:n], lw=1.5, label="threshold Δ_t")
    ax.fill_between(t, 0, 1, where=labels[:n] == 1, transform=ax.get_xaxis_transform(),
                    color="red", alpha=0.15, label="attack (label=1)")
    ax.set_yscale("symlog", linthresh=1e-3)
    ax.set_xlabel("test index t")
    ax.set_title(f"First {n} test points")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Diagnose start-up false alarms")
    parser.add_argument("result", type=Path, help="detection.npz 的路徑")
    parser.add_argument("--plot-n", type=int, default=5000, help="畫前幾個點")
    parser.add_argument("--output-dir", type=Path, help="Destination (defaults to the detection file's directory)")
    args = parser.parse_args()
    output_dir = args.output_dir or args.result.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    arrays = load_labeled_arrays(args.result)
    scores, thresholds = arrays["scores"], arrays["thresholds"]
    predictions, labels = arrays["predictions"], arrays["labels"]
    n = len(labels)
    attacks = np.flatnonzero(labels)
    first = f"第一個攻擊在 index {attacks[0]}" if attacks.size else "未觀察到攻擊"
    print(f"樣本數 {n}，{first}")

    edges = [e for e in [0, 500, 1000, 3000, 10000] if e < n] + [n]
    for row in segment_table(scores, thresholds, predictions, labels, edges):
        print(f"{row['range']:>16}  正常 {row['normal']:6d}  誤報 {row['fp']:5d}  漏報 {row['fn']:5d}  "
              f"誤報率 {row['fp_rate']:.3f}  區段末門檻 {row['threshold_end']:.3f}  "
              f"分數中位數 {row['score_median']:.3f}")

    out = output_dir / "startup_diagnosis.png"
    plot_startup(scores, thresholds, labels, min(args.plot_n, n), out)
    print("圖存到", out)


if __name__ == "__main__":
    main()
