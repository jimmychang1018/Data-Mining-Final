import numpy as np


def run_with_snapshots(x, detector, times):
    x = np.asarray(x, dtype=np.float64)
    length = len(x)
    times = sorted({int(t) for t in times})
    if not times:
        raise ValueError("至少要給一個時間點")
    if times[0] < 0 or times[-1] >= length:
        raise ValueError(f"時間點要在 0 ~ {length - 1} 之間，收到 {times[0]} ~ {times[-1]}")
    wanted = set(times)
    last = times[-1]

    scores = np.empty(last + 1, dtype=np.float64)
    averages, windows = [], []
    for index, (score, average, local) in enumerate(detector.projection_steps(x[:last + 1])):
        scores[index] = score
        if index in wanted:
            averages.append(average)
            windows.append(local)
    return np.array(times), np.stack(averages), np.stack(windows), scores
