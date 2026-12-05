"""Lyapunov exponents of one-dimensional maps."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp

_TINY = 1e-300


def lorenz_jacobian(state, sigma: float = 10.0, beta: float = 8.0 / 3.0, rho: float = 28.0):
    """Jacobian of the Lorenz vector field."""
    x, y, z = state
    return np.array([[-sigma, sigma, 0.0], [rho - z, -1.0, -x], [y, x, -beta]])


def rossler_jacobian(state, a: float = 0.2, b: float = 0.2, c: float = 5.7):
    """Jacobian of the Rossler vector field."""
    x, _, z = state
    return np.array([[0.0, -1.0, -1.0], [1.0, a, 0.0], [z, 0.0, x - c]])


def lyapunov_spectrum(
    rhs,
    jac,
    y0,
    t_transient: float = 50.0,
    t_total: float = 1000.0,
    tau: float = 0.5,
    rtol: float = 1e-9,
    atol: float = 1e-11,
) -> NDArray[np.float64]:
    r"""Benettin/QR Lyapunov spectrum of a flow.

    The state and the tangent matrix $Q$ obey $\dot Q = J(y) Q$. Every ``tau`` the tangent
    matrix is re-orthonormalised, $Q R = \mathrm{qr}(\Phi)$, and $\ln R_{ii}$ is accumulated;
    $\lambda_i = \frac{1}{T} \sum \ln R_{ii}$ over the post-transient time $T$.
    """
    y = np.asarray(y0, dtype=float)
    n = y.size
    if t_transient > 0:
        y = solve_ivp(rhs, (0, t_transient), y, method="DOP853", rtol=rtol, atol=atol).y[:, -1]

    def aug(t, s):
        state, q = s[:n], s[n:].reshape(n, n)
        return np.concatenate([np.asarray(rhs(t, state)), (jac(state) @ q).ravel()])

    q = np.eye(n)
    sums = np.zeros(n)
    steps = round(t_total / tau)
    for _ in range(steps):
        s0 = np.concatenate([y, q.ravel()])
        s1 = solve_ivp(aug, (0, tau), s0, method="DOP853", rtol=rtol, atol=atol).y[:, -1]
        y = s1[:n]
        q, rr = np.linalg.qr(s1[n:].reshape(n, n))
        sums += np.log(np.abs(np.diag(rr)))
    return sums / (steps * tau)


def map_exponent(
    f: Callable,
    df: Callable,
    r_values: ArrayLike,
    n_transient: int = 1000,
    n_iter: int = 10_000,
    x0: float = 0.4,
) -> NDArray[np.float64]:
    r"""$\lambda(r) = \lim \frac1N \sum_n \ln|F_r'(x_n)|$, vectorised over $r$.

    ``f(x, r)`` and ``df(x, r)`` are the map and its derivative.
    """
    r = np.asarray(r_values, dtype=float)
    x = np.full_like(r, x0)
    for _ in range(n_transient):
        x = f(x, r)
    total = np.zeros_like(r)
    for _ in range(n_iter):
        total += np.log(np.maximum(np.abs(df(x, r)), _TINY))
        x = f(x, r)
    return total / n_iter
