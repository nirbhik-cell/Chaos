"""Escape from [0, 1] for r > 4 and the Cantor set of survivors, plus Lorenz ensemble spreading."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from chaos.maps import logistic


def survival_fraction(r: float, n_max: int, n_points: int = 2_000_000) -> NDArray[np.float64]:
    r"""Fraction of a uniform grid of $x_0 \in [0, 1]$ still in $[0, 1]$ after $n$ iterates."""
    x = np.linspace(0.0, 1.0, n_points)
    out = np.empty(n_max + 1)
    out[0] = 1.0
    alive = np.ones(n_points, dtype=bool)
    for n in range(1, n_max + 1):
        x = logistic(x, r)
        alive &= (x >= 0.0) & (x <= 1.0)
        out[n] = alive.mean()
        x = np.where(alive, x, 0.0)
    return out


def survivor_intervals(r: float, level: int) -> NDArray[np.float64]:
    r"""Intervals of $x_0$ that stay in $[0, 1]$ for ``level`` iterates (rows ``[a, b]``).

    Built from the inverse branches $x_{L,R}(y) = \tfrac12\left(1 \mp \sqrt{1 - 4y/r}\right)$.
    """
    iv = np.array([[0.0, 1.0]])
    for _ in range(level):
        a, b = iv[:, 0], iv[:, 1]
        root_a = np.sqrt(1.0 - 4.0 * a / r)
        root_b = np.sqrt(1.0 - 4.0 * b / r)
        left = np.stack([0.5 * (1 - root_a), 0.5 * (1 - root_b)], axis=1)
        right = np.stack([0.5 * (1 + root_b), 0.5 * (1 + root_a)], axis=1)
        iv = np.concatenate([left, right])
    return iv[np.argsort(iv[:, 0])]


def box_count(intervals: NDArray, eps: float) -> int:
    """Number of boxes of width ``eps`` in a grid on [0, 1] that meet the union of intervals."""
    lo = np.floor(intervals[:, 0] / eps).astype(np.int64)
    hi = np.floor(intervals[:, 1] / eps).astype(np.int64)
    boxes = set()
    for a, b in zip(lo.tolist(), hi.tolist(), strict=True):
        boxes.update(range(a, b + 1))
    return len(boxes)


def lorenz_batch_rk4(state: NDArray, t_end: float, dt: float, n_save: int,
                     sigma: float = 10.0, beta: float = 8.0 / 3.0, rho: float = 28.0):
    """RK4 for many Lorenz trajectories at once; ``state`` has shape ``(3, M)``.

    Returns the times and the states saved ``n_save`` times, shape ``(n_save, 3, M)``.
    """
    def f(s):
        x, y, z = s
        return np.stack([sigma * (y - x), x * (rho - z) - y, x * y - beta * z])

    n_steps = round(t_end / dt)
    every = max(1, n_steps // n_save)
    s = state.copy()
    ts, saved = [], []
    for k in range(n_steps + 1):
        if k % every == 0:
            ts.append(k * dt)
            saved.append(s.copy())
        k1 = f(s)
        k2 = f(s + 0.5 * dt * k1)
        k3 = f(s + 0.5 * dt * k2)
        k4 = f(s + dt * k3)
        s = s + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return np.array(ts), np.array(saved)
