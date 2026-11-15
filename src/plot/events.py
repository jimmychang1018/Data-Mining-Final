"""Zoom into ground-truth intervals with the most missed points."""
import numpy as np
from .common import plt, event_ranges, save_figure


def plot_missed_events(scores, thresholds, labels, predictions, output, *, top_k=4, padding=100):
    """Return the saved path; handle no misses and single-event results."""
    if top_k < 1 or padding < 0:
        raise ValueError('top_k must be positive and padding nonnegative')
    events = []
    for number, (a, b) in enumerate(event_ranges(labels), 1):
        tp = int(predictions[a:b].sum())
        if tp < b-a:
            events.append((number, a, b, tp, int(b-a-tp)))
    selected = sorted(events, key=lambda e: e[4], reverse=True)[:top_k]
    fig, axes = plt.subplots(max(1, len(selected)), 1,
                             figsize=(14, max(3, 2.8*len(selected))),
                             squeeze=False, layout='constrained')
    if not selected:
        axes[0, 0].text(.5, .5, 'No missed anomaly points', ha='center', va='center')
        axes[0, 0].set_axis_off()
    for ax, (number, a, b, tp, fn) in zip(axes[:, 0], selected):
        lo, hi = max(0, a-padding), min(len(scores), b+padding)
        x = np.arange(lo, hi)
        ax.plot(x, scores[lo:hi], label='Score')
        ax.plot(x, thresholds[lo:hi], label='Threshold')
        ax.axvspan(a, b, color='red', alpha=.12)
        ax.set_title(f'Label interval {number}: {tp} TP / {fn} FN; recall {tp/(b-a):.1%}')
        ax.set_xlabel('Evaluated row index')
        ax.legend()
    return save_figure(fig, output)
