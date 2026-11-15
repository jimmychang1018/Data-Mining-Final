"""產生「仿論文圖 3(a)」的合成資料。

論文 4.1 節沒有寫資料怎麼產生，所以這裡的數值是從論文圖 3(a) 目測讀出來的，
屬於「依圖重建」，不是論文原始資料。報告裡要寫清楚這一點。

設計（照論文圖 3(a)）：
- 6 個感測器，500 個時間步，正常時每個感測器都是一條水平直線（固定值、沒有雜訊）。
- 插入 8 個異常。除了 #1 只動一個感測器，其他大多是「所有感測器一起變」。
- 沒有訓練集：TOPOMA 不需要訓練，論文的圖也是直接從第 0 步開始跑。

注意：程式裡感測器編號從 0 開始（index 0~5），論文和圖上寫的是 sensor 1~6。
      index 2 = 論文的 sensor 3。

用法：
    python -m src.synthetic                 # 預設 seed=0，存到 data/synthetic/
    python -m src.synthetic --seed 1 --out data/synthetic_seed1
"""

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


N_STEPS = 500
# 正常時 6 個感測器的固定值（從論文圖 3(a) 讀出）
LEVELS = np.array([0.94, -1.38, -0.67, 0.37, -1.00, -0.07])

# 8 個異常。start/end 是「時間步 index」，標籤範圍是 [start, end)。
# name 決定怎麼改資料，見 inject()（程式裡用變數 kind 接）。
# paper_index：論文文字說「這個異常讓哪個感測器的對角線變最多」，換成 0 開始的 index；
#              論文沒說的寫 None。之後畫熱力圖時拿來對答案。
EVENTS = [
    dict(id=1, name="spike_one", start=10, end=11, paper_index=2,   # 論文：sensor 3
         sensors=[2], values=[2.25]),
    dict(id=2, name="spike_multi", start=30, end=31, paper_index=1,  # 論文：sensor 2
         sensors=[0, 3, 4, 5], values=[0.45, 0.0, -2.44, -1.69]),
    dict(id=3, name="scale", start=60, end=65, paper_index=1,        # 論文：sensor 2
         sensors=[0, 1, 2, 3, 4, 5], values=[2.35, -4.11, -1.26, 0.84, -2.03, -0.05]),
    dict(id=4, name="zero", start=100, end=120, paper_index=None),
    dict(id=5, name="small_noise", start=160, end=180, paper_index=None, std=0.05),
    dict(id=6, name="large_noise", start=190, end=210, paper_index=5,  # 論文：sensor 6
         std=0.25),
    # #7 往下掉之後「不會回來」。論文沒說標籤標多長，我們自己定前 20 步。
    dict(id=7, name="drop", start=300, end=320, paper_index=None, shift=-0.8),
    # #8 方波：+0.2、-0.2 每 5 步交替，共 20 步
    dict(id=8, name="square", start=370, end=390, paper_index=None, amplitude=0.2, half_period=5),
]


def inject(x, labels, events, rng):
    """把異常放進 x（直接修改），並把對應 labels 設成 1。"""
    for ev in events:
        seg = slice(ev["start"], ev["end"])
        kind = ev["name"]
        if kind in ("spike_one", "spike_multi", "scale"):   # 指定的感測器直接設成某個值
            x[seg, ev["sensors"]] = ev["values"]
        elif kind == "zero":                                 # 全部感測器歸零
            x[seg] = 0.0
        elif kind in ("small_noise", "large_noise"):         # 全部感測器加雜訊
            x[seg] += rng.normal(0.0, ev["std"], size=x[seg].shape)
        elif kind == "drop":                                 # 從 start 開始「一直」往下移
            x[ev["start"]:] += ev["shift"]
        elif kind == "square":                               # 全部感測器一起上下跳
            t = np.arange(ev["end"] - ev["start"])
            sign = np.where((t // ev["half_period"]) % 2 == 0, 1.0, -1.0)
            x[seg] += ev["amplitude"] * sign[:, None]
        else:
            raise ValueError(f"unknown anomaly: {kind}")
        labels[seg] = 1


def make_synthetic(seed=0, n_steps=N_STEPS, events=EVENTS):
    """回傳 x (n_steps, 6) 和 labels (n_steps,)。"""
    rng = np.random.default_rng(seed)          # 只有 #5、#6 的雜訊會用到亂數
    x = np.tile(LEVELS, (n_steps, 1))          # 每一列都是正常值
    labels = np.zeros(n_steps, dtype=np.int64)
    inject(x, labels, events, rng)
    return x, labels


def draw_sensors(ax, x, events):
    """在 ax 上畫論文圖 3(a) 的樣子：6 條線畫在同一張，標出 #1~#8。fig3.py 也會用。"""
    for i in range(x.shape[1]):
        ax.plot(x[:, i], lw=1.5, label=f"sensor {i + 1}")
    for ev in events:
        a, b = ev["start"], ev["end"]
        # 標籤放在「異常期間」和「異常前一步」所有線的最下面，避免壓到線
        low = min(x[a:b].min(), x[max(a - 1, 0)].min())
        ax.annotate(f"#{ev['id']}", (a, low - 0.3), ha="center", va="top", fontsize=11)
    ax.set_xlabel("Time step")
    ax.set_ylabel("Sensor measurement")
    ax.legend(ncol=2, fontsize=8, loc="upper right")
    ax.set_title("(a) synthetic time-series with 8 added anomalies")


def plot_sensors(x, events, out):
    fig, ax = plt.subplots(figsize=(7, 4))
    draw_sensors(ax, x, events)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Generate paper-like synthetic TOPOMA data")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("data/synthetic"))
    args = parser.parse_args()

    x, labels = make_synthetic(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "test.npz", x=x, y=labels)   # 和示範 SWaT 一樣用 x、y
    (args.out / "events.json").write_text(
        json.dumps({"seed": args.seed, "events": EVENTS}, indent=2), encoding="utf-8")
    plot_sensors(x, EVENTS, args.out / "test_sensors.png")
    print(f"x {x.shape}，異常點 {labels.sum()} 個")
    print("存到", args.out)


if __name__ == "__main__":
    main()
