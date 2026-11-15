"""畫圖 3(c)(d)：異常前／後的投影矩陣 O 熱力圖，並找出「對角線增加最多」的感測器。

先用 src.save_operators 存好 O，再跑這支。

用法：
    python -m src.plot_operators --operators result/operators_synthetic \
        --events data/synthetic/events.json --out result/fig3cd_synthetic

    --ids 1 2 3 4 5 6 7 8   指定要畫哪幾個異常（預設：events.json 裡論文有寫答案的 #1 #2 #3 #6）
    WADI 沒有論文答案，可以不給 --events，預設就畫 snapshots.json 裡全部的異常。

輸出（--out 資料夾）：
    heatmap_window.png    式 (2) 的 O（只用最近 M 筆）← 和論文圖 3(c)(d) 比的是這張
    heatmap_average.png   式 (4) 移動平均後的 O（偵測真正拿來算分數的）
    diagonal_window.png、diagonal_average.png   每個異常的對角線變化量長條圖
    diagonal.json         每個異常的對角線變化量、增加最多的感測器、和論文比對
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# 兩種 O：名稱 → operators.npz 裡的 key、圖上的說明
KINDS = {
    "window": ("windows", "Eq. (2) operator from the last M steps"),
    "average": ("operators", "Eq. (4) moving-average operator"),
}


# ① 讀 save_operators 存的檔
def load_snapshots(folder):
    """回傳 (npz 資料, pairs, 時間點 → 第幾個 O 的對照表)。"""
    data = np.load(folder / "operators.npz")
    meta = json.loads((folder / "snapshots.json").read_text(encoding="utf-8"))
    if not meta["pairs"]:
        raise ValueError("snapshots.json 沒有前後時間點（存 O 時要給 --events）")
    position = {int(t): i for i, t in enumerate(data["times"])}
    return data, meta["pairs"], position


def pair_operators(data, position, pair, kind):
    """取出某個異常的 (O_前, O_後)。"""
    stack = data[KINDS[kind][0]]
    return stack[position[pair["before"]]], stack[position[pair["after"]]]


# ② 對角線變化量。規則在看結果之前就定好（依論文原文 "more masses moved to the diagonal"）：
#    變化量 = diag(O_後) − diag(O_前)，取「增加」最多的感測器，不取絕對值
def diagonal_change(before, after):
    change = np.diag(after) - np.diag(before)
    return change, int(np.argmax(change))


# ③ 熱力圖：每一列一個異常，左邊「前」、右邊「後」
def plot_heatmaps(rows, kind, path):
    """rows：[(pair, O_前, O_後), ...]"""
    sensor_count = rows[0][1].shape[0]
    fig, axes = plt.subplots(len(rows), 2, figsize=(6.6, 2.9 * len(rows)),
                             squeeze=False, constrained_layout=True)
    for r, (pair, before, after) in enumerate(rows):
        # 同一列的前後共用色階，而且以 0 為中心：紅 = 正、藍 = 負、白 = 0
        limit = max(np.abs(before).max(), np.abs(after).max())
        for c, (matrix, when, t) in enumerate([(before, "before", pair["before"]),
                                               (after, "after", pair["after"])]):
            ax = axes[r, c]
            image = ax.imshow(matrix, cmap="coolwarm", vmin=-limit, vmax=limit)
            ax.set_title(f"#{pair['id']} {when} (t={t})", fontsize=10)
            if sensor_count <= 12:                     # WADI 127 個感測器就不標數字
                ticks = np.arange(sensor_count)
                ax.set_xticks(ticks, [str(i + 1) for i in ticks], fontsize=8)
                ax.set_yticks(ticks, [str(i + 1) for i in ticks], fontsize=8)
            else:
                ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(image, ax=axes[r, :], shrink=0.9)
    fig.suptitle(f"Operator before / after onset ({KINDS[kind][1]})\n"
                 "row & column = sensor number", fontsize=10)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ④ 長條圖：每個異常一小張，看 6 個感測器的對角線各變了多少
def plot_diagonal_bars(results, kind, path):
    """results：diagonal_table() 回傳的 list。"""
    columns = min(4, len(results))
    rows = int(np.ceil(len(results) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(3.2 * columns, 2.6 * rows),
                             squeeze=False, sharey=True, constrained_layout=True)
    for ax in axes.flat[len(results):]:
        ax.set_visible(False)
    for ax, res in zip(axes.flat, results):
        change = np.array(res["change"])
        sensors = np.arange(1, len(change) + 1)
        colors = ["#8a8a8a"] * len(change)
        colors[res["top_sensor"] - 1] = "#c0392b"      # 增加最多的那根塗紅
        ax.bar(sensors, change, color=colors, width=0.7)
        ax.axhline(0, color="#444444", linewidth=0.8)
        if res["paper_sensor"] is not None:           # 論文說的感測器：底下標 ▲paper
            ax.annotate("▲paper", (res["paper_sensor"], 0), xytext=(0, -14),
                        textcoords="offset points", ha="center", va="top", fontsize=8)
        ax.set_title(f"#{res['id']} {res['name']}", fontsize=10)
        if len(change) <= 12:
            ax.set_xticks(sensors)
        ax.set_xlabel("sensor", fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("diag(after) - diag(before)", fontsize=9)
    fig.suptitle(f"Diagonal change, red = largest increase ({KINDS[kind][1]})", fontsize=10)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ⑤ 整理成表：每個異常的變化量、增加最多的感測器、和論文比對
def diagonal_table(data, position, pairs, kind, paper_index):
    """paper_index：{異常 id: 論文說的感測器（0 開始）}，沒有就是 None。"""
    results = []
    for pair in pairs:
        before, after = pair_operators(data, position, pair, kind)
        change, top = diagonal_change(before, after)
        paper = paper_index.get(pair["id"])
        results.append(dict(
            id=pair["id"], name=pair["name"], before=pair["before"], after=pair["after"],
            change=[round(float(v), 4) for v in change],
            top_sensor=top + 1,                                   # 印出來用 1 開始，和論文一樣
            paper_sensor=None if paper is None else paper + 1,
            match=None if paper is None else bool(top == paper),
        ))
    return results


def print_table(results, kind):
    print(f"\n[{kind}] {KINDS[kind][1]}")
    print("  異常              增加最多      增加量    論文說的    一致")
    for res in results:
        top = res["top_sensor"]
        paper = "-" if res["paper_sensor"] is None else f"sensor {res['paper_sensor']}"
        match = {None: "", True: "✓", False: "✗"}[res["match"]]
        note = "  （對角線全部沒增加）" if res["change"][top - 1] <= 0 else ""
        print(f"  #{res['id']} {res['name']:<14} sensor {top:<5} {res['change'][top - 1]:+.3f}"
              f"    {paper:<10}  {match}{note}")
    checked = [r for r in results if r["match"] is not None]
    if checked:
        print(f"  和論文一致：{sum(r['match'] for r in checked)} / {len(checked)}")


# ⑥ 主程式
def main():
    parser = argparse.ArgumentParser(description="Plot TOPOMA operators before/after anomalies")
    parser.add_argument("--operators", type=Path, default=Path("result/operators_synthetic"),
                        help="save_operators 的輸出資料夾")
    parser.add_argument("--events", type=Path, default=None,
                        help="events.json，用來讀論文的答案（paper_index）")
    parser.add_argument("--ids", type=int, nargs="*", default=None, help="熱力圖要畫哪幾個異常")
    parser.add_argument("--out", type=Path, default=Path("result/fig3cd_synthetic"))
    args = parser.parse_args()

    data, pairs, position = load_snapshots(args.operators)
    paper_index = {}
    if args.events is not None:
        events = json.loads(args.events.read_text(encoding="utf-8"))["events"]
        paper_index = {ev["id"]: ev["paper_index"] for ev in events
                       if ev.get("paper_index") is not None}

    if args.ids is not None:
        ids = args.ids
    elif paper_index:
        ids = sorted(paper_index)                     # 論文圖 3(c)(d) 畫的 #1 #2 #3 #6
    else:
        ids = [p["id"] for p in pairs]
    by_id = {p["id"]: p for p in pairs}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise ValueError(f"snapshots.json 裡沒有這些異常：{missing}")

    args.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for kind in KINDS:
        rows = [(by_id[i], *pair_operators(data, position, by_id[i], kind)) for i in ids]
        plot_heatmaps(rows, kind, args.out / f"heatmap_{kind}.png")
        results = diagonal_table(data, position, pairs, kind, paper_index)
        plot_diagonal_bars(results, kind, args.out / f"diagonal_{kind}.png")
        print_table(results, kind)
        summary[kind] = results
    (args.out / "diagonal.json").write_text(
        json.dumps(dict(rule="diag(after) - diag(before), argmax", operators=str(args.operators),
                        results=summary), indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n存到", args.out)


if __name__ == "__main__":
    main()
