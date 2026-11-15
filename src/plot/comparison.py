"""Compare pointwise metrics recalculated from result arrays."""
import numpy as np
from .common import plt, save_figure


def plot_metrics(reports, output):
    """reports: sequence of (display name, evaluate_result report)."""
    fig, ax = plt.subplots(figsize=(max(9, len(reports)*2), 5), layout='constrained')
    names = ['Precision', 'Recall', 'F1', 'False-positive rate']
    x = np.arange(len(names))
    width = .8/len(reports)
    for i, (name, metrics) in enumerate(reports):
        normal = metrics['fp'] + metrics['tn']
        fpr = metrics['fp']/normal if normal else np.nan
        values = [metrics['precision'], metrics['recall'], metrics['f1'], fpr]
        bars = ax.bar(x-.4+(i+.5)*width, values, width, label=name)
        ax.bar_label(bars, labels=[f'{v:.1%}' if np.isfinite(v) else 'N/A' for v in values], fontsize=8)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel('Fraction (0–1)')
    ax.set_title('Pointwise metrics; lower false-positive rate is better')
    ax.legend(fontsize=8)
    return save_figure(fig, output)
