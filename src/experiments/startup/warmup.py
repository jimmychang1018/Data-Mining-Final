import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.step4 import binary_metrics
from src.step4.evaluation import load_labeled_arrays


def load_result(path):
    arrays = load_labeled_arrays(path)
    info = path.with_suffix(".json")
    downsample = None
    if info.exists():
        downsample = json.loads(info.read_text(encoding="utf-8")).get("downsample")
    return arrays["predictions"], arrays["labels"], downsample


def apply_warmup(predictions, n):
    masked = np.array(predictions, copy=True)
    masked[:n] = 0
    return masked


def warmup_table(predictions, labels, ns):
    length = len(labels)
    ns = sorted({int(n) for n in ns})
    if not ns or ns[0] < 0 or ns[-1] > length:
        raise ValueError(f"N 要在 0 ~ {length} 之間，收到 {ns}")
    base = binary_metrics(labels, predictions)
    rows = []
    for n in ns:
        m = binary_metrics(labels, apply_warmup(predictions, n))
        rows.append(dict(
            n=n,
            attack_in_warmup=int(np.sum(labels[:n] == 1)),
            **m,
            fp_removed=base["fp"] - m["fp"],
            tp_lost=base["tp"] - m["tp"],
        ))
    return rows


def print_table(rows, downsample):
    print("     N  前N步攻擊點   誤報   少掉誤報   漏報   少抓攻擊      P      R     F1")
    for r in rows:
        print(f"{r['n']:6d}  {r['attack_in_warmup']:10d}  {r['fp']:5d}  {r['fp_removed']:8d}  "
              f"{r['fn']:5d}  {r['tp_lost']:8d}  {r['precision']:.3f}  {r['recall']:.3f}  {r['f1']:.3f}")
    if downsample:
        minutes = ", ".join(f"N={r['n']} ≈ {r['n'] * downsample / 60:.0f} 分鐘" for r in rows if r["n"])
        print(f"（降採樣 {downsample}，1 點 = {downsample} 秒：{minutes}）")


def plot_warmup(rows, out, title):
    ns = [r["n"] for r in rows]
    fig, (ax_fp, ax_m) = plt.subplots(2, 1, figsize=(6.5, 6), sharex=True, constrained_layout=True)
    ax_fp.plot(ns, [r["fp"] for r in rows], marker="o", color="#c0392b", lw=2)
    ax_fp.set_ylabel("false positives")
    ax_fp.set_ylim(bottom=0)
    ax_fp.set_title(title)
    for name, color in [("precision", "#2e86c1"), ("recall", "#e67e22"), ("f1", "#27ae60")]:
        values = [r[name] for r in rows]
        ax_m.plot(ns, values, marker="o", color=color, lw=2)
        ax_m.annotate(name, (ns[-1], values[-1]), xytext=(6, 0), textcoords="offset points",
                      va="center", fontsize=9, color=color)
    ax_m.set_ylabel("score")
    ax_m.set_ylim(0, 1)
    ax_m.set_xlabel("N (first N steps forced to normal)")
    ax_m.set_xticks(ns)
    for ax in (ax_fp, ax_m):
        ax.grid(alpha=0.3)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Warm-up experiment: no prediction in the first N steps")
    parser.add_argument("result", type=Path, help="detection.npz 的路徑")
    parser.add_argument("--n", type=int, nargs="+", required=True, help="要試的 N（事先定好）")
    parser.add_argument("--tag", default="", help="檔名後綴，例如 --tag swat → warmup_swat.json")
    parser.add_argument("--output-dir", type=Path, help="Destination (defaults to the detection file's directory)")
    args = parser.parse_args()
    output_dir = args.output_dir or args.result.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    predictions, labels, downsample = load_result(args.result)
    first_attack = int(np.argmax(labels == 1)) if labels.any() else None
    print(f"樣本數 {len(labels)}，攻擊點 {int(labels.sum())}，第一個攻擊在 index {first_attack}")

    rows = warmup_table(predictions, labels, args.n)
    print_table(rows, downsample)

    suffix = f"_{args.tag}" if args.tag else ""
    out_json = output_dir / f"warmup{suffix}.json"
    out_png = output_dir / f"warmup{suffix}.png"
    out_json.write_text(json.dumps(dict(result=str(args.result), downsample=downsample,
                                        first_attack=first_attack, rows=rows), indent=2),
                        encoding="utf-8")
    plot_warmup(rows, out_png, f"Warm-up: first N steps forced to normal ({args.result.parent.name})")
    print("存到", out_json, "和", out_png)


if __name__ == "__main__":
    main()
