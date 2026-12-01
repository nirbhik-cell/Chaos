"""Bifurcation scan of the Lorenz system in rho (RK4, vectorised over rho)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def hopf_rho(sigma: float = 10.0, beta: float = 8.0 / 3.0) -> float:
    r"""$\rho_H = \sigma(\sigma+\beta+3)/(\sigma-\beta-1)$."""
    return sigma * (sigma + beta + 3.0) / (sigma - beta - 1.0)


def scan_z_maxima(rhos, t_end: float = 200.0, t_discard: float = 80.0, dt: float = 0.005,
                  sigma: float = 10.0, beta: float = 8.0 / 3.0,
                  start=(1.0, 1.0, 1.0)):
    """Local maxima of ``z(t)`` after ``t_discard`` for each value of rho.

    Returns ``(rho_index, z_max)`` arrays, and the final states ``(3, len(rhos))``.
    """
    rho = np.asarray(rhos, dtype=float)
    s = np.tile(np.array(start, dtype=float)[:, None], (1, rho.size))

    def f(u):
        x, y, z = u
        return np.stack([sigma * (y - x), x * (rho - z) - y, x * y - beta * z])

    n_steps = round(t_end / dt)
    n_disc = round(t_discard / dt)
    z_prev2 = z_prev1 = s[2].copy()
    idx_out: list[NDArray] = []
    z_out: list[NDArray] = []
    for k in range(n_steps):
        k1 = f(s)
        k2 = f(s + 0.5 * dt * k1)
        k3 = f(s + 0.5 * dt * k2)
        k4 = f(s + dt * k3)
        s = s + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        z_now = s[2]
        if k > n_disc:
            peak = (z_prev1 > z_prev2) & (z_prev1 > z_now)
            if peak.any():
                idx = np.flatnonzero(peak)
                idx_out.append(idx)
                z_out.append(z_prev1[idx])
        z_prev2, z_prev1 = z_prev1, z_now.copy()
    if idx_out:
        return np.concatenate(idx_out), np.concatenate(z_out), s
    return np.array([], dtype=int), np.array([]), s
