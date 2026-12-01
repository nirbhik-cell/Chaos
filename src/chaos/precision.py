"""Float64 versus exact-rational orbits of the doubling map."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from numpy.typing import NDArray


def doubling_exact(x0: Fraction, n: int) -> list[Fraction]:
    r"""Exact orbit of $x_{k+1} = 2 x_k \bmod 1$ starting from the rational ``x0``."""
    x = Fraction(x0)
    out = [x]
    for _ in range(n):
        x = (2 * x) % 1
        out.append(x)
    return out


def doubling_float(x0: float, n: int) -> NDArray[np.float64]:
    r"""Float64 orbit of $x_{k+1} = 2 x_k \bmod 1$."""
    x = float(x0)
    out = np.empty(n + 1)
    out[0] = x
    for k in range(n):
        x = (2.0 * x) % 1.0
        out[k + 1] = x
    return out


def float_vs_exact_error(x0: Fraction, n: int) -> NDArray[np.float64]:
    r"""$|x_k^{\rm float} - x_k^{\rm exact}|$ where the float orbit starts at ``float(x0)``.

    The float start differs from ``x0`` by at most $2^{-53}$ (relative rounding), and the
    doubling map multiplies that difference by $2$ each step.
    """
    ex = doubling_exact(x0, n)
    fl = doubling_float(float(x0), n)
    err = np.array([abs(float(Fraction(f) - e)) for f, e in zip(fl, ex, strict=True)])
    return np.minimum(err, 1.0 - err)  # distance on the circle


def logistic_r4_exact(theta0, n: int, dps: int = 200):
    r"""Exact orbit $x_k = \sin^2(2^k \theta_0)$ of the logistic map at $r=4$, in ``mpmath``.

    $F_4(\sin^2\theta) = 4\sin^2\theta\cos^2\theta = \sin^2 2\theta$.
    """
    import mpmath as mp

    with mp.workdps(dps):
        th = mp.mpf(theta0)
        return [mp.sin(2**k * th) ** 2 for k in range(n + 1)]


def logistic_r4_iterated(x0, n: int, dps: int = 200):
    r"""Orbit of $x \to 4x(1-x)$ iterated in ``mpmath`` at ``dps`` digits."""
    import mpmath as mp

    with mp.workdps(dps):
        x = mp.mpf(x0)
        out = [x]
        for _ in range(n):
            x = 4 * x * (1 - x)
            out.append(x)
        return out


def conjugacy_h(y):
    r"""$h(y) = \sin^2(\pi y / 2)$, conjugating the tent map to the logistic map at $r=4$."""
    return np.sin(np.pi * np.asarray(y, dtype=float) / 2.0) ** 2
