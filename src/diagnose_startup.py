"""問題 2 診斷：開頭的誤報集中在哪裡？

用法：
    python -m src.diagnose_startup result/<資料夾>/detection.npz

輸出：
    1. 分段統計表（印在畫面上）
    2. 前 5000 點的「分數 vs 門檻」圖，存在 detection.npz 同一個資料夾
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")  # 不開視窗，直接存成圖檔
import matplotlib.pyplot as plt


# ① 讀檔：從 detection.npz 取出四個陣列
def load_result(path):
    with np.load(path) as d:
        return d["scores"], d["thresholds"], d["predictions"], d["labels"]


# ② 分段統計：每一段算誤報數、誤報率、門檻、分數中位數
def segment_table(scores, thresholds, predictions, labels, edges):
    rows = []
    for start, end in zip(edges[:-1], edges[1:]):
        y = labels[start:end]        # 這段的真正答案
        p = predictions[start:end]   # 這段的程式判斷
        normal = int((y == 0).sum())                # 正常點個數
        fp = int(((p == 1) & (y == 0)).sum())       # 誤報：判異常 但其實正常
        fn = int(((p == 0) & (y == 1)).sum())       # 漏報：判正常 但其實攻擊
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


# ③ 畫圖：分數和門檻畫在同一張，攻擊區間塗紅
def plot_startup(scores, thresholds, labels, n, out):
    t = np.arange(n)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, scores[:n], lw=0.6, label="score s_t")
    ax.plot(t, thresholds[:n], lw=1.5, label="threshold Δ_t")
    ax.fill_between(t, 0, 1, where=labels[:n] == 1, transform=ax.get_xaxis_transform(),
                    color="red", alpha=0.15, label="attack (label=1)")
    ax.set_yscale("symlog", linthresh=1e-3)  # 開頭有 0，不能用普通 log
    ax.set_xlabel("test index t")
    ax.set_title(f"First {n} test points")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ④ 主程式：讀參數 → 讀檔 → 印表 → 畫圖
def main():
    parser = argparse.ArgumentParser(description="Diagnose start-up false alarms")
    parser.add_argument("result", type=Path, help="detection.npz 的路徑")
    parser.add_argument("--plot-n", type=int, default=5000, help="畫前幾個點")
    args = parser.parse_args()

    scores, thresholds, predictions, labels = load_result(args.result)
    n = len(labels)
    print(f"樣本數 {n}，第一個攻擊在 index {int(np.argmax(labels == 1))}")

    edges = [e for e in [0, 500, 1000, 3000, 10000] if e < n] + [n]
    for row in segment_table(scores, thresholds, predictions, labels, edges):
        print(f"{row['range']:>16}  正常 {row['normal']:6d}  誤報 {row['fp']:5d}  漏報 {row['fn']:5d}  "
              f"誤報率 {row['fp_rate']:.3f}  區段末門檻 {row['threshold_end']:.3f}  "
              f"分數中位數 {row['score_median']:.3f}")

    out = args.result.parent / "startup_diagnosis.png"
    plot_startup(scores, thresholds, labels, min(args.plot_n, n), out)
    print("圖存到", out)


if __name__ == "__main__":
    main()
