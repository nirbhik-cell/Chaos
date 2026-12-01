"""Hand-written Euler, midpoint and RK4 steppers, and a convergence-order estimate."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

Rhs = Callable[[float, float], float]


def euler_step(f: Rhs, t: float, y: float, h: float) -> float:
    r"""$y_{n+1} = y_n + h f(t_n, y_n)$, order 1."""
    return y + h * f(t, y)


def midpoint_step(f: Rhs, t: float, y: float, h: float) -> float:
    r"""$y_{n+1} = y_n + h f\left(t_n + \tfrac h2,\ y_n + \tfrac h2 f(t_n, y_n)\right)$, order 2."""
    return y + h * f(t + 0.5 * h, y + 0.5 * h * f(t, y))


def rk4_step(f: Rhs, t: float, y: float, h: float) -> float:
    r"""Classical fourth-order Runge-Kutta step."""
    k1 = f(t, y)
    k2 = f(t + 0.5 * h, y + 0.5 * h * k1)
    k3 = f(t + 0.5 * h, y + 0.5 * h * k2)
    k4 = f(t + h, y + h * k3)
    return y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0


def solve_fixed(step, f: Rhs, y0: float, t_end: float, n_steps: int) -> float:
    """Advance ``y0`` from 0 to ``t_end`` in ``n_steps`` equal steps; return the final value."""
    h = t_end / n_steps
    y, t = y0, 0.0
    for _ in range(n_steps):
        y = step(f, t, y, h)
        t += h
    return y


def convergence_orders(f: Rhs, exact_end: float, y0: float, t_end: float, ks) -> dict:
    """Global error at ``t_end`` for $h = t_{end}/2^k$ and fitted log-log slopes per method."""
    steps = {"euler": euler_step, "midpoint": midpoint_step, "rk4": rk4_step}
    hs = np.array([t_end / 2.0**k for k in ks])
    out = {}
    for name, st in steps.items():
        err = np.array([abs(solve_fixed(st, f, y0, t_end, 2**k) - exact_end) for k in ks])
        out[name] = {"h": hs, "err": err, "order": float(np.polyfit(np.log(hs), np.log(err), 1)[0])}
    return out
