"""Coupled logistic maps: two maps, rings and globally coupled lattices."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from chaos.maps import logistic, logistic_derivative


def two_coupled_step(state, eps: float, r: float = 4.0):
    r"""$x' = (1-\epsilon) f(x) + \epsilon f(y)$, $y' = (1-\epsilon) f(y) + \epsilon f(x)$."""
    x, y = state
    fx, fy = logistic(x, r), logistic(y, r)
    return np.array([(1 - eps) * fx + eps * fy, (1 - eps) * fy + eps * fx])


def two_coupled_jacobian(state, eps: float, r: float = 4.0) -> NDArray[np.float64]:
    """Jacobian of :func:`two_coupled_step`."""
    x, y = state
    dx, dy = logistic_derivative(x, r), logistic_derivative(y, r)
    return np.array([[(1 - eps) * dx, eps * dy], [eps * dx, (1 - eps) * dy]])


def transverse_exponent(lam: float, eps: float) -> float:
    r"""$\lambda_\perp = \lambda + \ln|1 - 2\epsilon|$ for two symmetrically coupled maps."""
    with np.errstate(divide="ignore"):  # eps = 1/2 gives ln 0 = -inf, which is correct
        return lam + float(np.log(abs(1 - 2 * eps)))


def two_coupled_orbit(x0: float, y0: float, eps: float, n: int, r: float = 4.0):
    """Vectorised over ``eps``: returns arrays ``x, y`` of shape ``(n + 1,) + eps.shape``."""
    eps = np.asarray(eps, dtype=float)
    x = np.full_like(eps, x0)
    y = np.full_like(eps, y0)
    xs, ys = [x], [y]
    for _ in range(n):
        fx, fy = logistic(x, r), logistic(y, r)
        x, y = (1 - eps) * fx + eps * fy, (1 - eps) * fy + eps * fx
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)


def ring_step(x: NDArray, eps: float, r: float) -> NDArray:
    r"""Ring with nearest-neighbour coupling (periodic boundary)."""
    f = logistic(x, r)
    return (1 - eps) * f + 0.5 * eps * (np.roll(f, 1) + np.roll(f, -1))


def global_step(x: NDArray, eps: float, r: float) -> NDArray:
    r"""Global (mean-field) coupling $(1-\epsilon) f(x_i) + \epsilon \langle f \rangle$."""
    f = logistic(x, r)
    return (1 - eps) * f + eps * f.mean()


def run_lattice(step, n_sites: int, eps: float, r: float, n_steps: int, seed: int = 1,
                n_transient: int = 0) -> NDArray[np.float64]:
    """Evolve a random initial lattice; returns the ``(n_steps, n_sites)`` history."""
    x = np.random.default_rng(seed).random(n_sites)
    for _ in range(n_transient):
        x = step(x, eps, r)
    out = np.empty((n_steps, n_sites))
    for k in range(n_steps):
        x = step(x, eps, r)
        out[k] = x
    return out


def sync_measure(history: NDArray) -> float:
    r"""$\sigma^2 = \langle (x_i - \bar x)^2 \rangle_{i,n}$ with $\bar x$ the lattice mean."""
    dev = history - history.mean(axis=1, keepdims=True)
    return float(np.mean(dev**2))


def ring_multiplier(eps: float, k: float) -> float:
    r"""Fourier-mode multiplier factor $1 - \epsilon(1 - \cos k)$ of the ring (times $f'$)."""
    return 1.0 - eps * (1.0 - np.cos(k))


def ring_is_sync_stable(n_sites: int, eps: float, lam: float) -> bool:
    r"""True if $\lambda + \ln|1-\epsilon(1-\cos k)| < 0$ for every mode $k = 2\pi m/N$, $m\ne0$."""
    ks = 2 * np.pi * np.arange(1, n_sites) / n_sites
    mult = np.abs(ring_multiplier(eps, ks))
    return bool(np.all(lam + np.log(np.maximum(mult, 1e-300)) < 0))
