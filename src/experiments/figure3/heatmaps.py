import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

KINDS = {
    "window": ("windows", "Eq. (2) operator from the last M steps"),
    "average": ("operators", "Eq. (4) moving-average operator"),
}


def load_snapshots(folder):
    data = np.load(folder / "operators.npz")
    meta = json.loads((folder / "snapshots.json").read_text(encoding="utf-8"))
    if not meta["pairs"]:
        raise ValueError("snapshots.json 沒有前後時間點（存 O 時要給 --events）")
    position = {int(t): i for i, t in enumerate(data["times"])}
    return data, meta["pairs"], position


def pair_operators(data, position, pair, kind):
    stack = data[KINDS[kind][0]]
    return stack[position[pair["before"]]], stack[position[pair["after"]]]


def diagonal_change(before, after):
    change = np.diag(after) - np.diag(before)
    return change, int(np.argmax(change))


def plot_heatmaps(rows, kind, path):
    sensor_count = rows[0][1].shape[0]
    fig, axes = plt.subplots(len(rows), 2, figsize=(6.6, 2.9 * len(rows)),
                             squeeze=False, constrained_layout=True)
    for r, (pair, before, after) in enumerate(rows):
        limit = max(np.abs(before).max(), np.abs(after).max())
        for c, (matrix, when, t) in enumerate([(before, "before", pair["before"]),
                                               (after, "after", pair["after"])]):
            ax = axes[r, c]
            image = ax.imshow(matrix, cmap="coolwarm", vmin=-limit, vmax=limit)
            ax.set_title(f"#{pair['id']} {when} (t={t})", fontsize=10)
            if sensor_count <= 12:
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


def plot_diagonal_bars(results, kind, path):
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
        colors[res["top_sensor"] - 1] = "#c0392b"
        ax.bar(sensors, change, color=colors, width=0.7)
        ax.axhline(0, color="#444444", linewidth=0.8)
        if res["paper_sensor"] is not None:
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


def diagonal_table(data, position, pairs, kind, paper_index):
    results = []
    for pair in pairs:
        before, after = pair_operators(data, position, pair, kind)
        change, top = diagonal_change(before, after)
        paper = paper_index.get(pair["id"])
        results.append(dict(
            id=pair["id"], name=pair["name"], before=pair["before"], after=pair["after"],
            change=[round(float(v), 4) for v in change],
            top_sensor=top + 1,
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


def main():
    parser = argparse.ArgumentParser(description="Plot TOPOMA operators before/after anomalies")
    parser.add_argument("--operators", type=Path, default=Path("result/operators_synthetic"),
                        help="save_operators 的輸出資料夾")
    parser.add_argument("--events", type=Path, default=None,
                        help="events.json，用來讀論文的答案（paper_index）")
    parser.add_argument("--ids", type=int, nargs="*", default=None, help="熱力圖要畫哪幾個異常")
    parser.add_argument("--output-dir", "--out", type=Path, default=Path("result/fig3cd_synthetic"))
    parser.add_argument("--report-only", action="store_true", help="Draw the local heatmap for Figure 3")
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
        ids = sorted(paper_index)
    else:
        ids = [p["id"] for p in pairs]
    by_id = {p["id"]: p for p in pairs}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise ValueError(f"snapshots.json 裡沒有這些異常：{missing}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    comparison_pairs = [by_id[i] for i in ids if i in paper_index] if args.report_only else pairs
    summary = {}
    for kind in (("window",) if args.report_only else KINDS):
        rows = [(by_id[i], *pair_operators(data, position, by_id[i], kind)) for i in ids]
        plot_heatmaps(rows, kind, args.output_dir / f"heatmap_{kind}.png")
        results = diagonal_table(data, position, comparison_pairs, kind, paper_index)
        if not args.report_only:
            plot_diagonal_bars(results, kind, args.output_dir / f"diagonal_{kind}.png")
        print_table(results, kind)
        summary[kind] = results
    (args.output_dir / "diagonal.json").write_text(
        json.dumps(dict(rule="diag(after) - diag(before), argmax", operators=str(args.operators),
                        results=summary), indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n存到", args.output_dir)


if __name__ == "__main__":
    main()
