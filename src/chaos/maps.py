"""One-dimensional maps and helpers to iterate them.

All functions are pure: they take parameters and arrays and return arrays.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

Map = Callable[..., NDArray[np.float64]]


def logistic(x: ArrayLike, r: float) -> NDArray[np.float64]:
    r"""Logistic map $F_r(x) = r x (1 - x)$."""
    x = np.asarray(x, dtype=float)
    return r * x * (1.0 - x)


def sine_map(x: ArrayLike, r: float) -> NDArray[np.float64]:
    r"""Sine map $F_r(x) = r \sin(\pi x)$, $0 \le r \le 1$."""
    return r * np.sin(np.pi * np.asarray(x, dtype=float))


def logistic_derivative(x: ArrayLike, r: float) -> NDArray[np.float64]:
    r"""Derivative $F_r'(x) = r - 2 r x$."""
    x = np.asarray(x, dtype=float)
    return r - 2.0 * r * x


def tent(x: ArrayLike, mu: float = 2.0) -> NDArray[np.float64]:
    r"""Tent map $x_{n+1} = 1 - \mu \left| x_n - \tfrac12 \right|$."""
    x = np.asarray(x, dtype=float)
    return 1.0 - mu * np.abs(x - 0.5)


def doubling(x: ArrayLike, a: float = 2.0) -> NDArray[np.float64]:
    r"""Shift (doubling) map $x_{n+1} = a x_n \bmod 1$."""
    x = np.asarray(x, dtype=float)
    return np.mod(a * x, 1.0)  # mod 1 keeps it in [0, 1), a = 2 is exact in float, 1.99 is not


def iterate(f: Map, x0: ArrayLike, n: int, **params: float) -> NDArray[np.float64]:
    r"""Return $x_0, x_1, \dots, x_n$ for $x_{k+1} = f(x_k)$.

    ``x0`` may be an array; the result then has shape ``(n + 1,) + x0.shape``.
    """
    x = np.asarray(x0, dtype=float)
    out = np.empty((n + 1,) + x.shape)
    out[0] = x
    for k in range(n):
        x = f(x, **params)
        out[k + 1] = x
    return out


def orbit(f: Map, x0: float, n: int, **params: float) -> NDArray[np.float64]:
    """Orbit of a single initial condition (alias of :func:`iterate` for scalars)."""
    return iterate(f, float(x0), n, **params)


def nth_iterate(f: Map, x: ArrayLike, n: int, **params: float) -> NDArray[np.float64]:
    r"""The $n$-th iterate $F^n(x)$, evaluated pointwise on ``x``."""
    x = np.asarray(x, dtype=float)
    for _ in range(n):
        x = f(x, **params)
    return x


def cobweb(f: Map, x0: float, n: int, **params: float) -> tuple[NDArray, NDArray]:
    r"""Vertices of the cobweb path: $(x_0, 0) \to (x_0, x_1) \to (x_1, x_1) \to \dots$."""
    xs = [x0]
    ys = [0.0]
    x = float(x0)
    for _ in range(n):
        y = float(f(x, **params))
        xs += [x, y]
        ys += [y, y]
        x = y
    return np.array(xs), np.array(ys)


def first_hit(orbit_values: ArrayLike, value: float = 0.0) -> int | None:
    """Index of the first element equal to ``value`` exactly, or ``None``."""
    # why exact ==? we want the float to be 0.0 itself, not just small
    idx = np.flatnonzero(np.asarray(orbit_values) == value)
    return int(idx[0]) if idx.size else None
