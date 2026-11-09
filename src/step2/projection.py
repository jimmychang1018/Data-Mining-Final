"""Equations (2), (4), and (5) from TOPOMA Section 3.2."""

from __future__ import annotations

import numpy as np


def projection_operator(history: np.ndarray, epsilon: float = 1e-8) -> np.ndarray:
    """Return Eq. (2)'s regularized orthogonal projection operator.

    Args:
        history: Sensor history shaped ``(sensors, history_steps)``.
        epsilon: Ridge constant in ``X (X.T X + epsilon I)^-1 X.T``.

    Returns:
        A square ``(sensors, sensors)`` projection matrix.
    """

    history = np.asarray(history, dtype=np.float64)
    if history.ndim != 2 or history.shape[1] == 0:
        raise ValueError("history must be a non-empty 2-D matrix")
    if not np.isfinite(history).all():
        raise ValueError("history must contain only finite values")
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be positive")
    # Equivalent ridge expression via thin SVD. Forming X.T @ X can lose
    # epsilon to rounding for large, nearly dependent WADI histories.
    u, singular_values, _ = np.linalg.svd(history, full_matrices=False)
    weights = (singular_values / np.hypot(singular_values, np.sqrt(epsilon))) ** 2
    operator = (u * weights) @ u.T
    return 0.5 * (operator + operator.T)


def moving_average_operator(
    previous: np.ndarray,
    current: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Return Eq. (4): ``alpha * previous + (1-alpha) * current``."""

    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1")
    if previous.shape != current.shape:
        raise ValueError("previous and current operators must have equal shapes")
    return alpha * previous + (1.0 - alpha) * current


def update_operator(
    previous: np.ndarray,
    history: np.ndarray,
    history_size: int,
    alpha: float,
    epsilon: float = 1e-8,
) -> np.ndarray:
    """Return ``O_{t-1}`` using all three branches of Section 3.2, Eq. (4).

    Args:
        previous: Previous moving-average operator ``O_{t-2}``, shape (N, N).
            Ignored at t=1 (an empty history), where identity is returned.
        history: Prior observations only, shape (N, K), excluding x_t.
            May contain all t-1 prior observations or just the last M.
        history_size: M, the maximum projection history length.
        alpha: Weight on the previous operator, strictly between 0 and 1.
        epsilon: Positive ridge constant for Eq. (2).

    Returns:
        Updated operator, shape (N, N). For t=1 return identity; for
        1<t<M+1 use O' from all available history; for t>=M+1 use O
        from the last M observations. Both noninitial branches apply
        ``alpha * previous + (1-alpha) * current``.
    """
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

    if history.shape[1] == 0:  # t=1: I_{N x N}
        return np.eye(history.shape[0], dtype=np.float64)
    if history.shape[1] >= history_size:  # t >= M+1: O, Eq. (2)
        current = projection_operator(history[:, -history_size:], epsilon)
    else:  # 1 < t < M+1: O', Eq. (2) with fewer than M observations
        current = projection_operator(history, epsilon)
    return moving_average_operator(previous, current, alpha)


def anomaly_score(operator: np.ndarray, observation: np.ndarray, norm: str = "l2") -> float:
    """Return Eq. (5), the norm of projection residual ``O x - x``."""

    residual = operator @ observation - observation
    normalized = norm.lower().replace("∞", "inf")
    if normalized == "l2":
        return float(np.linalg.norm(residual, ord=2))
    if normalized in {"linf", "l-inf", "inf"}:
        return float(np.linalg.norm(residual, ord=np.inf))
    raise ValueError("norm must be 'l2' or 'linf'")

