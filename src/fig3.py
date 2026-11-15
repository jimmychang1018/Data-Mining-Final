"""畫論文圖 3(a)(b)：在合成資料上跑 TOPOMA，畫出分數、mean、stddev、門檻。

和論文一樣：不訓練、不標準化，直接把原始數值丟進 TOPOMA（O 從單位矩陣開始）。

用法：
    python -m src.synthetic          # 先產生資料
    python -m src.fig3               # 再跑偵測和畫圖

輸出（預設 result/fig3_synthetic/）：
    detection.npz   scores、thresholds、predictions、labels、mean_stat、std_stat
    fig3ab.png      上面是 (a) 感測器，下面是 (b) 偵測結果
    畫面上印出每個異常的表格
"""

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.step3 import AdaptiveThreshold
from src.step4.detector import TOPOMA, binary_metrics
from src.synthetic import draw_sensors


# ① 跑 TOPOMA
def run_detection(x, model_cfg):
    detector = TOPOMA(**model_cfg)   # config.json 的 model 欄位名稱和 TOPOMA 的參數一樣
    return detector.detect(x)


# ② 算出每一步「判斷時用的」mean 和 stddev（論文圖 (b) 的橘線和綠線）
#    detector 沒有把它們存下來，所以照同樣的順序再算一次：先記下舊值，再用分數更新。
def threshold_statistics(scores, model_cfg):
    moments = AdaptiveThreshold(model_cfg["probability"], model_cfg["alpha_mean"],
                                model_cfg["alpha_variance"])
    mean_stat = np.empty_like(scores)
    std_stat = np.empty_like(scores)
    thresholds = np.empty_like(scores)
    for i, s in enumerate(scores):
        mean_stat[i] = moments.mean
        std_stat[i] = np.sqrt(max(moments.variance, 0.0))
        thresholds[i] = moments.threshold()
        moments.update(s)
    return mean_stat, std_stat, thresholds


# ③ 每個異常一列：最高分數、抓到幾點、結束後 5 步內有沒有抓到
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


# ④ 畫圖：照論文的樣子，一般刻度、4 條線
def plot_fig3ab(x, events, scores, mean_stat, std_stat, thresholds, out):
    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(7, 8))
    draw_sensors(ax_a, x, events)   # (a) 和 synthetic.py 用同一段程式畫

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


# ⑤ 主程式
def main():
    parser = argparse.ArgumentParser(description="Reproduce Fig. 3(a)(b) on synthetic data")
    parser.add_argument("--data", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--config", type=Path, default=Path("configs/synthetic/config.json"))
    parser.add_argument("--out", type=Path, default=Path("result/fig3_synthetic"))
    args = parser.parse_args()

    model_cfg = json.loads(args.config.read_text(encoding="utf-8"))["model"]
    with np.load(args.data / "test.npz") as d:
        x, labels = d["x"], d["y"]
    events = json.loads((args.data / "events.json").read_text(encoding="utf-8"))["events"]

    result = run_detection(x, model_cfg)
    mean_stat, std_stat, thresholds = threshold_statistics(result.scores, model_cfg)
    # 檢查：自己重算的門檻要和 detector 的一模一樣，才能確定 mean/stddev 線是對的
    assert np.allclose(thresholds, result.thresholds), "重算的門檻和 detector 不一致"

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "detection.npz", scores=result.scores, thresholds=result.thresholds,
             predictions=result.predictions, labels=labels,
             mean_stat=mean_stat, std_stat=std_stat)
    plot_fig3ab(x, events, result.scores, mean_stat, std_stat, result.thresholds,
                args.out / "fig3ab.png")

    print(f"{'#':>2} {'name':<12} {'長度':>4} {'最高分數':>8} {'起點門檻':>8} {'抓到':>6} {'結束後5步':>8}")
    for r in event_table(events, result.scores, result.thresholds, result.predictions):
        print(f"{r['id']:>2} {r['name']:<12} {r['length']:>4} {r['max_score']:>8.3f} "
              f"{r['threshold_at_start']:>8.3f} {r['hit']:>3}/{r['length']:<3} {r['hit_after']:>8}")
    m = binary_metrics(labels, result.predictions)
    print("整體：", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()})
    print("存到", args.out)


if __name__ == "__main__":
    main()
