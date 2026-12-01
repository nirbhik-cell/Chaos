"""Bifurcation diagrams of one-dimensional maps, vectorised over the parameter."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from chaos.maps import logistic


def _iterate_attractor(f, r_values, n_transient: int, n_keep: int, x0: float = 0.5):
    """Generic version of :func:`logistic_diagram` for any map ``f(x, r)``."""
    r = np.asarray(r_values, dtype=float)
    x = np.full_like(r, x0)
    for _ in range(n_transient):
        x = f(x, r)
    out = np.empty((n_keep, r.size))
    for k in range(n_keep):
        x = f(x, r)
        out[k] = x
    return out


def logistic_diagram(
    r_values: ArrayLike,
    n_transient: int = 2000,
    n_keep: int = 1000,
    x0: float = 0.5,
) -> NDArray[np.float64]:
    r"""Attractor samples of $x_{n+1} = r x_n (1 - x_n)$ for every $r$ at once.

    Returns an array of shape ``(n_keep, len(r_values))``: after discarding ``n_transient``
    iterates, the next ``n_keep`` iterates for each $r$.
    """
    r = np.asarray(r_values, dtype=float)
    # x0 = 0.5 is the peak of the map, its orbit always ends up on the attractor, no random x0 needed
    x = np.full_like(r, x0)
    # one array op per step for all r, instead of the 10^4 x 10^5 python loop in the old trial.py
    for _ in range(n_transient):
        x = logistic(x, r)
    out = np.empty((n_keep, r.size))
    for k in range(n_keep):
        x = logistic(x, r)
        out[k] = x
    return out


def logistic_period(
    r_values: ArrayLike,
    n_transient: int = 20_000,
    p_max: int = 64,
    tol: float = 1e-9,
    x0: float = 0.5,
) -> NDArray[np.int64]:
    """Period of the attractor of the logistic map at each $r$ (0 if larger than ``p_max``).

    After ``n_transient`` iterates a window of ``2 * p_max`` iterates is taken, and the period is
    the smallest $p \\le p_{max}$ with $|x_{n+p} - x_n| < tol$ over the whole window.
    """
    window = logistic_diagram(r_values, n_transient, 2 * p_max, x0)
    n_r = window.shape[1]
    period = np.zeros(n_r, dtype=np.int64)
    for p in range(1, p_max + 1):  # smallest p that repeats wins, 0 left over means "chaotic"
        same = np.all(np.abs(window[p:] - window[:-p]) < tol, axis=0)
        period = np.where((period == 0) & same, p, period)
    return period


def logistic_with_transients(
    r_values: ArrayLike, n: int = 60, x0: float = 0.5
) -> NDArray[np.float64]:
    """First ``n`` iterates (transient included) for every $r$, shape ``(n, len(r_values))``."""
    r = np.asarray(r_values, dtype=float)
    x = np.full_like(r, x0)
    out = np.empty((n, r.size))
    for k in range(n):
        x = logistic(x, r)
        out[k] = x
    return out
