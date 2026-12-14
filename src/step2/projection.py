from __future__ import annotations

import numpy as np


def projection_operator(history: np.ndarray, epsilon: float = 1e-8) -> np.ndarray:

    history = np.asarray(history, dtype=np.float64)
    if history.ndim != 2 or history.shape[1] == 0:
        raise ValueError("history must be a non-empty 2-D matrix")
    if not np.isfinite(history).all():
        raise ValueError("history must contain only finite values")
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be positive")
    u, singular_values, _ = np.linalg.svd(history, full_matrices=False)
    weights = (singular_values / np.hypot(singular_values, np.sqrt(epsilon))) ** 2
    operator = (u * weights) @ u.T
    return 0.5 * (operator + operator.T)


def moving_average_operator(
    previous: np.ndarray,
    current: np.ndarray,
    alpha: float,
) -> np.ndarray:

    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1")
    if previous.shape != current.shape:
        raise ValueError("previous and current operators must have equal shapes")
    return alpha * previous + (1.0 - alpha) * current


def projection_step(
    previous: np.ndarray,
    history: np.ndarray,
    history_size: int,
    alpha: float,
    epsilon: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    history = np.asarray(history, dtype=np.float64)
    previous = np.asarray(previous, dtype=np.float64)
    if history.ndim != 2 or history.shape[0] == 0:
        raise ValueError("history must have shape (sensors, history_steps)")
    if previous.shape != (history.shape[0], history.shape[0]):
        raise ValueError("previous must have shape (sensors, sensors)")
    if not isinstance(history_size, int) or history_size < 1:
        raise ValueError("history_size must be a positive integer")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1")
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    if not np.isfinite(history).all() or not np.isfinite(previous).all():
        raise ValueError("history and previous must contain only finite values")

    if history.shape[1] == 0:
        identity = np.eye(history.shape[0], dtype=np.float64)
        return identity, identity
    current = projection_operator(history[:, -history_size:], epsilon)
    return moving_average_operator(previous, current, alpha), current


def update_operator(previous: np.ndarray, history: np.ndarray, history_size: int,
                    alpha: float, epsilon: float = 1e-8) -> np.ndarray:
    average, _ = projection_step(previous, history, history_size, alpha, epsilon)
    return average


def anomaly_score(operator: np.ndarray, observation: np.ndarray, norm: str = "l2") -> float:

    residual = operator @ observation - observation
    normalized = norm.lower().replace("∞", "inf")
    if normalized == "l2":
        return float(np.linalg.norm(residual, ord=2))
    if normalized in {"linf", "l-inf", "inf"}:
        return float(np.linalg.norm(residual, ord=np.inf))
    raise ValueError("norm must be 'l2' or 'linf'")
