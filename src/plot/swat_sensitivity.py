from .common import plt, save_figure
from src.experiments.swat_report import sensitivity_points

VERSIONS = {"v0": "#0072B2", "v1": "#D55E00"}
GROUP_LABELS = {
    "history_size": "History length (points)",
    "probability": "Threshold probability",
    "alpha": "Projection retention (alpha)",
    "threshold_alpha": "Mean and variance retention (alpha)",
    "downsample": "Downsampling block (raw rows)",
    "warmup_points": "Warmup (points), anomaly weight = 0.5",
}


def select(rows, version, group):
    return [row for row in rows if row["version"] == version and row["group"] == group]


def plot_weights(rows, out, *, paper):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for ax, metric, title in zip(
        axes.flat, ("precision", "recall", "f1", "false_positive_rate"),
        ("Precision", "Recall", "F1", "False positive rate"),
    ):
        for version, color in VERSIONS.items():
            points = select(rows, version, "anomaly_update_weight")
            ax.plot([r["value"] for r in points], [r[metric] for r in points],
                    "o-", label=version, color=color)
        ax.set(xlabel="Anomaly update weight", ylabel=title, ylim=(-.03, 1.03))
        ax.grid(alpha=.25)
        if metric in paper:
            value = paper[metric]
            display = f"{value:.2f}" if metric == "f1" else f"{value:.2%}"
            ax.axhline(value, color="#333333", linestyle="--", linewidth=1.4,
                       label=f"TOPOMA (paper): {display}")
        ax.legend(fontsize=9)
    fig.suptitle("Threshold update weight sensitivity")
    save_figure(fig, out / "anomaly_weight.png")

    fig, ax = plt.subplots(figsize=(8, 5.5), layout="constrained")
    for index, (version, color) in enumerate(VERSIONS.items()):
        points = select(rows, version, "anomaly_update_weight")
        ax.plot([r["recall"] for r in points], [r["precision"] for r in points],
                "o-", label=version, color=color, alpha=.85)
        for r in points:
            if r["value"] in (0, .3, .5, 1):
                ax.annotate(f"w={r['value']:g}", (r["recall"], r["precision"]),
                            xytext=(4, 7 if index == 0 else -12),
                            textcoords="offset points", color=color, fontsize=8)
    ax.scatter(paper["recall"], paper["precision"], marker="*", s=180,
               color="#333333", edgecolor="white", linewidth=.6, zorder=5,
               label=f"TOPOMA (paper): R {paper['recall']:.2%}, P {paper['precision']:.2%}")
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1.08), ylim=(0, 1),
           title="Precision and recall at the tested update weights")
    ax.grid(alpha=.25)
    ax.legend()
    save_figure(fig, out / "precision_recall_tradeoff.png")



def plot_sensitivity(rows, anchors, out, *, paper):
    plot_weights(rows, out, paper=paper)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained", sharey=True)
    for ax, (group, title) in zip(axes.flat, GROUP_LABELS.items()):
        for version, color in VERSIONS.items():
            labels, measured = zip(*sensitivity_points(rows, group, version, anchors[group]))
            ax.plot(range(len(labels)), [row["f1"] for row in measured], "o-", color=color, label=version)
            ax.set_xticks(range(len(labels)), labels)
        ax.set(title=title, ylabel="F1", ylim=(0, 1))
        ax.grid(alpha=.25)
        ax.axhline(paper["f1"], color="#333333", linestyle="--", linewidth=1.4,
                   label=f"TOPOMA (paper): {paper['f1']:.2f}")
    axes[0, 0].legend()
    fig.suptitle("Sensitivity when varying one parameter or parameter pair")
    save_figure(fig, out / "parameter_sensitivity.png")
