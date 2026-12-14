from functools import partial

import numpy as np

from .common import plt

TIME_LABEL = "Time step (10-second bins, 0-based)"
SENSOR_LABEL = "Standardized sensor measurement"
COLORS = ("#d62728", "#ff7f0e", "#9467bd", "#2ca02c", "#17becf", "#1f77b4")


def plot_signals(axis, series):
    values = series.measurements
    axis.plot(values, lw=.35, alpha=.6)
    span = float(np.ptp(values))
    label_base = float(values.min()) - .1 * span
    axis.plot(np.arange(len(values)), label_base + series.labels * .07 * span, color="black", lw=.9,
              label="True label (offset): low=normal, high=attack")
    axis.set(title="(a) WADI test set with anomaly labels", xlabel=TIME_LABEL, ylabel=SENSOR_LABEL)
    axis.legend(fontsize=8, loc="lower left")
    axis.grid(alpha=.15)


def plot_scores(axis, detection, peak, means, stds):
    for values, label in ((detection.scores, "Anomaly score"), (means, "Mean statistic"),
                          (stds, "Stddev statistic"), (detection.thresholds, "Threshold")):
        axis.plot(values, lw=.8, label=label)
    axis.axvline(peak, color="black", ls="--", lw=.8)
    axis.annotate(f"Highest score: {peak}", xy=(peak, detection.scores[peak]), xytext=(15, -15),
                  textcoords="offset points", fontsize=9)
    axis.set(title="(b) TOPOMA detection result", xlabel=TIME_LABEL, ylabel="Detection output")
    axis.legend(fontsize=8)
    axis.grid(alpha=.15)


def plot_matrix(axis, change, title):
    image = axis.imshow(change, cmap="viridis", origin="upper", vmin=0)
    axis.set(title=title, xlabel="Sensor index (0-based)", ylabel="Sensor index (0-based)")
    axis.figure.colorbar(image, ax=axis, shrink=.85, label="Absolute change")


def plot_paper_scale(axis, ema_change, max_value):
    image = axis.imshow(ema_change, cmap="viridis", vmin=0, vmax=max_value)
    axis.figure.colorbar(image, ax=axis, label="Absolute EMA difference")
    axis.set(title="(c) EMA difference: fixed paper-comparison scale",
             xlabel="Sensor index (0-based)", ylabel="Sensor index (0-based)")


def plot_ranked_sensors(axis, series, order, peak, title, *, combined=False):
    for j, i in enumerate([*order[:3], *order[-3:]]):
        rank = f"top {j+1}" if j < 3 else f"bottom {6-j}"
        axis.plot(series.measurements[:, i], lw=.85 if combined else .8, color=COLORS[j],
                  label=f"{series.sensor_names[i]}: {rank}")
    label = f"Peak score: index {peak}" if combined else f"Peak index {peak}"
    axis.axvline(peak, color="#444444" if combined else "black", ls="--", lw=.8, label=label)
    axis.set(title=title, xlabel=TIME_LABEL, ylabel=SENSOR_LABEL)
    axis.legend(loc="best", fontsize=8 if combined else 7)
    axis.grid(alpha=.18 if combined else .15)


def save(figure, path, dpi, *, with_svg):
    try:
        figure.savefig(path.with_suffix(".png"), dpi=dpi)
        if with_svg:
            figure.savefig(path.with_suffix(".svg"))
    finally:
        plt.close(figure)


def single_panel(draw, size, path, *, with_svg):
    figure, axis = plt.subplots(figsize=size, layout="constrained")
    draw(axis)
    save(figure, path, 200, with_svg=with_svg)


def render_figure4(output, series, detection, peak, means, stds, differences, orders,
                   excluded, paper_color_max, *, report_only):
    with plt.rc_context({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False}):
        signals = partial(plot_signals, series=series)
        scores = partial(plot_scores, detection=detection, peak=peak, means=means, stds=stds)
        single_panel(signals, (11, 4.5), output / "figure4_a", with_svg=not report_only)
        single_panel(scores, (11, 4.5), output / "figure4_b", with_svg=not report_only)
        for kind, change in differences.items():
            matrix = partial(plot_matrix, change=change, title=f"(c) Absolute difference ({kind})")
            traces = partial(plot_ranked_sensors, series=series, order=orders[kind], peak=peak,
                             title=f"(d) Sensor readings ({kind} ranking)")
            if kind == "local" or not report_only:
                single_panel(matrix, (9, 5), output / f"figure4_c_{kind}", with_svg=not report_only)
            single_panel(traces, (9, 5), output / f"figure4_d_{kind}", with_svg=not report_only)
            if report_only:
                continue

            figure, axes = plt.subplots(1, 2, figsize=(15, 5.4), gridspec_kw={"width_ratios": [1, 1.55]},
                                        layout="constrained")
            plot_matrix(axes[0], change, "(c) Absolute operator difference")
            plot_ranked_sensors(axes[1], series, orders[kind], peak,
                                "(d) Top 3 / bottom 3 diagonal-change sensors", combined=True)
            method = "Local projection (Eq. 2)" if kind == "local" else "Moving-average operator (Eq. 4)"
            figure.suptitle(f"WADI | {method} | peak index {peak}", fontsize=14)
            save(figure, output / f"figure4_cd_{kind}", 220, with_svg=True)

            figure, axes = plt.subplots(2, 2, figsize=(16, 10), layout="constrained")
            signals(axes[0, 0])
            scores(axes[1, 0])
            matrix(axes[0, 1])
            traces(axes[1, 1])
            exclusions = f" | excluded: {', '.join(excluded)}" if excluded else ""
            figure.suptitle(f"WADI | {len(series.sensor_names)} sensors | {kind} | peak {peak}{exclusions}",
                            fontsize=13)
            save(figure, output / f"figure4_abcd_{kind}", 180, with_svg=True)

        paper_scale = partial(plot_paper_scale, ema_change=differences["ema"], max_value=paper_color_max)
        single_panel(paper_scale, (8, 6), output / "figure4_c_ema_paper_scale", with_svg=not report_only)
