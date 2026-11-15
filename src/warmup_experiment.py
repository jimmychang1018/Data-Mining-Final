"""問題 2 (2)：前 N 步不預測（warm-up）實驗。

做法：讀 detection.npz，把前 N 步的判斷改成 0（正常），重新算 P、R、F1。
分數和門檻都不動、不重跑 TOPOMA，所以只比較「前 N 步不預測」這一件事的影響。
N 的值事先定好（SWaT：0 500 1000 2000 5000；合成：0 10 20 40 80），全部都報告，不挑最好的。

用法：
    python -m src.warmup_experiment result/20261113_212007_detect/detection.npz --n 0 500 1000 2000 5000
    python -m src.warmup_experiment result/fig3_synthetic/detection.npz --n 0 10 20 40 80

輸出（存在 detection.npz 同一個資料夾，--tag 會加在檔名上）：
    warmup.json   每個 N 的指標
    warmup.png    誤報數、P/R/F1 隨 N 的變化
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")  # 不開視窗，直接存成圖檔
import matplotlib.pyplot as plt

from src.step4 import binary_metrics


# ① 讀檔：只需要判斷和答案；有 detection.json 的話順便讀降採樣倍數
def load_result(path):
    with np.load(path) as d:
        predictions, labels = d["predictions"], d["labels"]
    info = path.parent / "detection.json"
    downsample = None
    if info.exists():
        downsample = json.loads(info.read_text(encoding="utf-8")).get("downsample")
    return predictions, labels, downsample


# ② 核心：前 N 步的判斷改成 0
def apply_warmup(predictions, n):
    masked = np.array(predictions, copy=True)   # 複製一份，不改到原本的判斷
    masked[:n] = 0
    return masked


# ③ 對每個 N 算一列指標
def warmup_table(predictions, labels, ns):
    length = len(labels)
    ns = sorted({int(n) for n in ns})
    if not ns or ns[0] < 0 or ns[-1] > length:
        raise ValueError(f"N 要在 0 ~ {length} 之間，收到 {ns}")
    base = binary_metrics(labels, predictions)            # N = 0：原本的結果
    rows = []
    for n in ns:
        m = binary_metrics(labels, apply_warmup(predictions, n))
        rows.append(dict(
            n=n,
            attack_in_warmup=int(np.sum(labels[:n] == 1)),  # 前 N 步裡的攻擊點：一定會被漏掉
            **m,
            fp_removed=base["fp"] - m["fp"],                 # 比 N=0 少掉的誤報
            tp_lost=base["tp"] - m["tp"],                    # 比 N=0 少抓到的攻擊點
        ))
    return rows


# ④ 印表
def print_table(rows, downsample):
    print("     N  前N步攻擊點   誤報   少掉誤報   漏報   少抓攻擊      P      R     F1")
    for r in rows:
        print(f"{r['n']:6d}  {r['attack_in_warmup']:10d}  {r['fp']:5d}  {r['fp_removed']:8d}  "
              f"{r['fn']:5d}  {r['tp_lost']:8d}  {r['precision']:.3f}  {r['recall']:.3f}  {r['f1']:.3f}")
    if downsample:
        minutes = ", ".join(f"N={r['n']} ≈ {r['n'] * downsample / 60:.0f} 分鐘" for r in rows if r["n"])
        print(f"（降採樣 {downsample}，1 點 = {downsample} 秒：{minutes}）")


# ⑤ 畫圖：上面誤報數、下面 P/R/F1，兩張分開（單位不同，不放同一個 y 軸）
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


# ⑥ 主程式
def main():
    parser = argparse.ArgumentParser(description="Warm-up experiment: no prediction in the first N steps")
    parser.add_argument("result", type=Path, help="detection.npz 的路徑")
    parser.add_argument("--n", type=int, nargs="+", required=True, help="要試的 N（事先定好）")
    parser.add_argument("--tag", default="", help="檔名後綴，例如 --tag swat → warmup_swat.json")
    args = parser.parse_args()

    predictions, labels, downsample = load_result(args.result)
    first_attack = int(np.argmax(labels == 1)) if labels.any() else None
    print(f"樣本數 {len(labels)}，攻擊點 {int(labels.sum())}，第一個攻擊在 index {first_attack}")

    rows = warmup_table(predictions, labels, args.n)
    print_table(rows, downsample)

    suffix = f"_{args.tag}" if args.tag else ""
    out_json = args.result.parent / f"warmup{suffix}.json"
    out_png = args.result.parent / f"warmup{suffix}.png"
    out_json.write_text(json.dumps(dict(result=str(args.result), downsample=downsample,
                                        first_attack=first_attack, rows=rows), indent=2),
                        encoding="utf-8")
    plot_warmup(rows, out_png, f"Warm-up: first N steps forced to normal ({args.result.parent.name})")
    print("存到", out_json, "和", out_png)


if __name__ == "__main__":
    main()
