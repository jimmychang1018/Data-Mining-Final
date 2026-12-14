import numpy as np


def normal_upper_bounds(train, factor, standard_deviation):
    upper = np.full(train.shape[1], np.inf)
    usable = len(train) // factor * factor
    if not usable:
        raise ValueError("Need at least one complete normal reference window for compression")
    for col in np.flatnonzero(standard_deviation > 0):
        windows = train[:usable, col].reshape(-1, factor)
        upper[col] = np.median(windows, axis=1).max()
    return upper


def compress_above_bound(windows, upper, standard_deviation, margin):
    bound = upper + margin * standard_deviation
    triggered = windows > bound
    row, col = np.nonzero(triggered)
    scale = standard_deviation[col]
    changed = windows.copy()
    changed[row, col] = bound[col] + scale * np.log1p((windows[row, col] - bound[col]) / scale)
    return changed, triggered
