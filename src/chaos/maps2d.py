"""Two-dimensional maps: Henon and Arnold's cat map."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def henon(state, a: float = 1.4, b: float = 0.3):
    r"""Henon map $x_{n+1} = 1 - a x_n^2 + y_n,\ y_{n+1} = b x_n$."""
    x, y = state
    return np.array([1.0 - a * x * x + y, b * x])


def henon_jacobian(state, a: float = 1.4, b: float = 0.3) -> NDArray[np.float64]:
    r"""Jacobian $\begin{pmatrix}-2ax & 1\\ b & 0\end{pmatrix}$ with $\det = -b$."""
    x, _ = state
    return np.array([[-2.0 * a * x, 1.0], [b, 0.0]])


def henon_orbit(n: int, a: float = 1.4, b: float = 0.3, s0=(0.1, 0.1),
                n_transient: int = 1000) -> NDArray[np.float64]:
    """``n`` points of the attractor after discarding ``n_transient`` iterates, shape (n, 2)."""
    s = np.array(s0, dtype=float)
    for _ in range(n_transient):
        s = henon(s, a, b)
    out = np.empty((n, 2))
    for k in range(n):
        s = henon(s, a, b)
        out[k] = s
    return out


def map_spectrum(step, jac, s0, n: int = 100_000, n_transient: int = 1000) -> NDArray[np.float64]:
    r"""Lyapunov spectrum of a map by QR: $\lambda_i = \frac1n \sum \ln|R_{ii}|$."""
    s = np.array(s0, dtype=float)
    for _ in range(n_transient):
        s = step(s)
    q = np.eye(s.size)
    sums = np.zeros(s.size)
    for _ in range(n):
        q, r = np.linalg.qr(jac(s) @ q)
        sums += np.log(np.abs(np.diag(r)))
        s = step(s)
    return sums / n


CAT_MATRIX = np.array([[2, 1], [1, 1]])


def cat_step(img: NDArray) -> NDArray:
    r"""One cat-map step on an $N \times N$ array: pixel $(x, y) \to (2x + y,\ x + y) \bmod N$."""
    n = img.shape[0]
    x, y = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    out = np.empty_like(img)
    out[(2 * x + y) % n, (x + y) % n] = img[x, y]
    return out


def cat_period(n: int) -> int:
    """Smallest $\\Pi$ with $A^\\Pi = I \\pmod N$, found by repeated matrix powers."""
    if n == 1:
        return 1
    m = np.eye(2, dtype=np.int64)
    for k in range(1, 6 * n + 1):
        m = (CAT_MATRIX @ m) % n
        if np.array_equal(m, np.eye(2, dtype=np.int64)):
            return k
    raise RuntimeError(f"no period found for N={n}")


def test_pattern(n: int) -> NDArray[np.int64]:
    """Synthetic $N \\times N$ pattern (a ring and a cross) generated in code, labels 0-2."""
    x, y = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    c = (n - 1) / 2
    rad = np.hypot(x - c, y - c)
    img = np.zeros((n, n), dtype=np.int64)
    img[(rad > 0.3 * n) & (rad < 0.4 * n)] = 1
    img[(abs(x - y) < max(1, n // 40)) | (abs(x + y - (n - 1)) < max(1, n // 40))] = 2
    return img
