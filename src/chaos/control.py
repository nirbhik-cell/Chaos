"""Control of chaos in the logistic map: OGY-type parametric control and threshold control."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from chaos.maps import logistic


def ogy_gain(r0: float) -> float:
    r"""$-\dfrac{\partial_x F}{\partial_r F}$ at $x^* = 1 - 1/r_0$: $-\dfrac{2-r_0}{x^*(1-x^*)}$."""
    xs = 1.0 - 1.0 / r0
    return -(2.0 - r0) / (xs * (1.0 - xs))


def ogy_run(x0, r0: float = 3.9, eta: float = 0.02, dr_max: float = 0.1, n_steps: int = 5000):
    r"""Vectorised OGY control of the fixed point $x^*=1-1/r_0$ for many starts ``x0``.

    $\delta r_n = $ gain $\cdot (x_n - x^*)$ if $|x_n - x^*| < \eta$ (else $0$), clipped to
    $|\delta r_n| \le \delta r_{\max}$, and $x_{n+1} = (r_0 + \delta r_n) x_n (1 - x_n)$.

    Returns ``(x, dr, capture)`` with ``x`` and ``dr`` of shape ``(n_steps + 1, n)`` and
    ``dr`` shape ``(n_steps, n)``; ``capture`` is the first step at which the control switched
    on and stayed within $10^{-8}$ of $x^*$ from then on (``-1`` if never).
    """
    xs = 1.0 - 1.0 / r0
    gain = ogy_gain(r0)
    x = np.atleast_1d(np.asarray(x0, dtype=float)).copy()
    xhist = np.empty((n_steps + 1, x.size))
    drhist = np.zeros((n_steps, x.size))
    xhist[0] = x
    for k in range(n_steps):
        e = x - xs
        dr = np.where(np.abs(e) < eta, np.clip(gain * e, -dr_max, dr_max), 0.0)
        x = logistic(x, r0 + dr)
        drhist[k] = dr
        xhist[k + 1] = x
    near = np.abs(xhist - xs) < 1e-8
    capture = np.full(x.size, -1)
    for j in range(x.size):
        bad = np.flatnonzero(~near[:, j])
        last_bad = bad[-1] if bad.size else -1
        if last_bad < n_steps:
            capture[j] = last_bad + 1
    return xhist, drhist, capture


def threshold_run(r: float, c, n_transient: int, n_keep: int, x0: float = 0.3) -> NDArray:
    r"""Threshold (limiter) control $x_{n+1} = \min\{f(x_n), C\}$, vectorised over ``c``."""
    c = np.asarray(c, dtype=float)
    x = np.full_like(c, x0)
    for _ in range(n_transient):
        x = np.minimum(logistic(x, r), c)
    out = np.empty((n_keep, c.size))
    for k in range(n_keep):
        x = np.minimum(logistic(x, r), c)
        out[k] = x
    return out
