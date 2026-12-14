from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.step4.evaluation import evaluate_result


def load_result(path):
    path = Path(path)
    report = evaluate_result(path)
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in ('labels', 'predictions', 'scores', 'thresholds')}
        if "timestamps" in archive:
            arrays["timestamps"] = archive["timestamps"]
    return arrays, report


def event_ranges(labels):
    changes = np.diff(np.r_[0, labels, 0].astype(int))
    return list(zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)))


def save_figure(fig, path):
    path = Path(path)
    try:
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=160)
    finally:
        plt.close(fig)
    return path
