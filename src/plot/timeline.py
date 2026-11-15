"""Score, threshold, ground truth and prediction timeline."""
import numpy as np
from .common import plt, event_ranges, save_figure


def plot_timeline(scores, thresholds, labels, predictions, output, *,
                  title='Anomaly detection', mean=None, margin=None):
    """Plot saved values; optional independently verified threshold components."""
    if (mean is None) != (margin is None):
        raise ValueError('Provide both mean and margin or neither')
    components = mean is not None
    fig, axes = plt.subplots(3 if components else 2, 1, figsize=(15, 9 if components else 7),
                             sharex=True, layout='constrained')
    x = np.arange(len(scores))
    axes[0].plot(x, scores, lw=.55, label='Score')
    axes[0].plot(x, thresholds, lw=1, label='Threshold')
    for a, b in event_ranges(labels):
        axes[0].axvspan(a, b, color='red', alpha=.12)
    axes[0].set_title(title + '\nRed shading = ground-truth anomaly; all points shown')
    axes[0].set_ylabel('Score / threshold')
    axes[0].legend()
    if components:
        axes[1].plot(x, mean, label='Previous-score mean')
        axes[1].plot(x, margin, label='Variance margin')
        axes[1].set_ylabel('Threshold components')
        axes[1].legend()
    axes[-1].plot(x, labels, lw=.7, label='Ground truth')
    for mask, level, name, color in [
        ((labels == 1) & (predictions == 1), .75, 'TP', 'green'),
        ((labels == 1) & (predictions == 0), .5, 'FN', 'red'),
        ((labels == 0) & (predictions == 1), .25, 'FP', 'orange')]:
        axes[-1].scatter(x[mask], np.full(mask.sum(), level), s=1, label=name, color=color)
    axes[-1].legend(ncol=4)
    axes[-1].set_xlabel('Evaluated row index (not elapsed seconds)')
    return save_figure(fig, output)
