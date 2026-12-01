"""The Chirikov standard map: an area-preserving (Hamiltonian) map."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def standard_map(state, k: float):
    r"""$p' = p + K \sin\theta,\ \theta' = \theta + p' \pmod{2\pi}$ (``state = (theta, p)``)."""
    theta, p = state
    p_new = p + k * np.sin(theta)
    return np.array([np.mod(theta + p_new, 2 * np.pi), p_new])


def standard_map_jacobian(state, k: float) -> NDArray[np.float64]:
    r"""Jacobian $\begin{pmatrix}1 + K\cos\theta & 1\ K\cos\theta & 1\end{pmatrix}$, $\det = 1$."""
    theta, _ = state
    c = k * np.cos(theta)
    return np.array([[1.0 + c, 1.0], [c, 1.0]])


def standard_map_many(theta, p, k, n: int):
    """Iterate arrays ``theta``, ``p`` (any shape, broadcast with ``k``) ``n`` times."""
    theta = np.asarray(theta, dtype=float).copy()
    p = np.asarray(p, dtype=float).copy()
    for _ in range(n):
        p = p + k * np.sin(theta)
        theta = np.mod(theta + p, 2 * np.pi)
    return theta, p


def largest_exponent(ks, theta0, p0, n: int) -> NDArray[np.float64]:
    r"""Largest Lyapunov exponent of the standard map, vectorised over ``ks`` and start points.

    A tangent vector is propagated with the Jacobian and renormalised every step;
    $\lambda_1 = \frac1n \sum \ln\|J u\|$. Since $\det J = 1$, $\lambda_2 = -\lambda_1$.
    """
    k = np.asarray(ks, dtype=float)
    theta = np.broadcast_to(np.asarray(theta0, dtype=float), np.broadcast(k, theta0).shape).copy()
    p = np.broadcast_to(np.asarray(p0, dtype=float), theta.shape).copy()
    u1 = np.ones_like(theta)
    u2 = np.zeros_like(theta)
    total = np.zeros_like(theta)
    for _ in range(n):
        c = k * np.cos(theta)
        v1 = (1.0 + c) * u1 + u2
        v2 = c * u1 + u2
        norm = np.hypot(v1, v2)
        total += np.log(norm)
        u1, u2 = v1 / norm, v2 / norm
        p = p + k * np.sin(theta)
        theta = np.mod(theta + p, 2 * np.pi)
    return total / n


def max_excursion(ks, theta0: float, p0: float, n: int) -> NDArray[np.float64]:
    r"""Largest $|p - p_0|$ reached in ``n`` steps for each $K$ (vectorised over ``ks``)."""
    k = np.asarray(ks, dtype=float)
    theta = np.full_like(k, theta0)
    p = np.full_like(k, p0)
    worst = np.zeros_like(k)
    for _ in range(n):
        p = p + k * np.sin(theta)
        theta = np.mod(theta + p, 2 * np.pi)
        np.maximum(worst, np.abs(p - p0), out=worst)
    return worst
