import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


N_STEPS = 500
LEVELS = np.array([0.94, -1.38, -0.67, 0.37, -1.00, -0.07])

EVENTS = [
    dict(id=1, name="spike_one", start=10, end=11, paper_index=2,
         sensors=[2], values=[2.25]),
    dict(id=2, name="spike_multi", start=30, end=31, paper_index=1,
         sensors=[0, 3, 4, 5], values=[0.45, 0.0, -2.44, -1.69]),
    dict(id=3, name="scale", start=60, end=65, paper_index=1,
         sensors=[0, 1, 2, 3, 4, 5], values=[2.35, -4.11, -1.26, 0.84, -2.03, -0.05]),
    dict(id=4, name="zero", start=100, end=120, paper_index=None),
    dict(id=5, name="small_noise", start=160, end=180, paper_index=None, std=0.05),
    dict(id=6, name="large_noise", start=190, end=210, paper_index=5,
         std=0.25),
    dict(id=7, name="drop", start=300, end=320, paper_index=None, shift=-0.8),
    dict(id=8, name="square", start=370, end=390, paper_index=None, amplitude=0.2, half_period=5),
]


def inject(x, labels, events, rng):
    for ev in events:
        seg = slice(ev["start"], ev["end"])
        kind = ev["name"]
        if kind in ("spike_one", "spike_multi", "scale"):
            x[seg, ev["sensors"]] = ev["values"]
        elif kind == "zero":
            x[seg] = 0.0
        elif kind in ("small_noise", "large_noise"):
            x[seg] += rng.normal(0.0, ev["std"], size=x[seg].shape)
        elif kind == "drop":
            x[ev["start"]:] += ev["shift"]
        elif kind == "square":
            t = np.arange(ev["end"] - ev["start"])
            sign = np.where((t // ev["half_period"]) % 2 == 0, 1.0, -1.0)
            x[seg] += ev["amplitude"] * sign[:, None]
        else:
            raise ValueError(f"unknown anomaly: {kind}")
        labels[seg] = 1


def make_synthetic(seed=0, n_steps=N_STEPS, events=EVENTS):
    rng = np.random.default_rng(seed)
    x = np.tile(LEVELS, (n_steps, 1))
    labels = np.zeros(n_steps, dtype=np.int64)
    inject(x, labels, events, rng)
    return x, labels


def draw_sensors(ax, x, events):
    for i in range(x.shape[1]):
        ax.plot(x[:, i], lw=1.5, label=f"sensor {i + 1}")
    for ev in events:
        a, b = ev["start"], ev["end"]
        low = min(x[a:b].min(), x[max(a - 1, 0)].min())
        ax.annotate(f"#{ev['id']}", (a, low - 0.3), ha="center", va="top", fontsize=11)
    ax.set_xlabel("Time step")
    ax.set_ylabel("Sensor measurement")
    ax.legend(ncol=2, fontsize=8, loc="upper right")
    count = len(events)
    ax.set_title(f"(a) synthetic time-series with {count} added {'anomaly' if count == 1 else 'anomalies'}")


def plot_sensors(x, events, out):
    fig, ax = plt.subplots(figsize=(7, 4))
    draw_sensors(ax, x, events)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Generate paper-like synthetic TOPOMA data")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", "--out", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--data-only", action="store_true", help="Skip the standalone sensor preview")
    args = parser.parse_args()

    x, labels = make_synthetic(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(args.output_dir / "test.npz", x=x, y=labels)
    (args.output_dir / "events.json").write_text(
        json.dumps({"seed": args.seed, "events": EVENTS}, indent=2), encoding="utf-8")
    if not args.data_only:
        plot_sensors(x, EVENTS, args.output_dir / "test_sensors.png")
    print(f"x {x.shape}，異常點 {labels.sum()} 個")
    print("存到", args.output_dir)


if __name__ == "__main__":
    main()
