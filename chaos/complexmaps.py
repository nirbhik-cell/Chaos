"""The quadratic map $z \\to z^2 + c$ and its relation to the logistic map."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def c_of_r(r):
    r"""$c(r) = \dfrac r2 - \dfrac{r^2}{4}$: the parameter of $z \to z^2 + c$ conjugate to $F_r$."""
    r = np.asarray(r, dtype=float)
    return r / 2.0 - r**2 / 4.0


def z_of_x(x, r):
    r"""The conjugating change of variable $z = r(\tfrac12 - x)$."""
    return np.asarray(r, dtype=float) * (0.5 - np.asarray(x, dtype=float))


def escape_time(
    re_lim: tuple[float, float],
    im_lim: tuple[float, float],
    width: int,
    height: int,
    max_iter: int = 500,
    radius: float = 2.0,
) -> NDArray[np.int32]:
    r"""Escape time of $z_0 = 0$ under $z \to z^2 + c$ on a grid of ``c`` (vectorised).

    Returns an ``(height, width)`` array with the first $n$ at which $|z_n| > $ ``radius``
    (``max_iter`` for points that never escape).
    """
    re = np.linspace(re_lim[0], re_lim[1], width)
    im = np.linspace(im_lim[1], im_lim[0], height)  # top row = largest imaginary part
    c = re[None, :] + 1j * im[:, None]
    z = np.zeros_like(c)
    out = np.full(c.shape, max_iter, dtype=np.int32)
    alive = np.ones(c.shape, dtype=bool)
    for n in range(max_iter):
        z[alive] = z[alive] ** 2 + c[alive]
        gone = alive & (np.abs(z) > radius)
        out[gone] = n
        alive &= ~gone
        if not alive.any():
            break
    return out
