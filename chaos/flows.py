"""Right-hand sides of ODEs (SciPy signature ``f(t, state, ...)``) and an integrator wrapper."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp


def logistic_rhs(t: float, N: ArrayLike, r: float = 1.0, K: float = 5.0) -> NDArray[np.float64]:
    r"""Logistic growth $\dot N = r N (1 - N/K)$."""
    N = np.asarray(N, dtype=float)
    return r * N * (1.0 - N / K)


def logistic_exact(t: ArrayLike, N0: float, r: float = 1.0, K: float = 5.0) -> NDArray[np.float64]:
    r"""$N(t) = K / \left[1 + (K/N_0 - 1) e^{-rt}\right]$."""
    t = np.asarray(t, dtype=float)
    return K / (1.0 + (K / N0 - 1.0) * np.exp(-r * t))


def blow_up_time(N0: float, r: float, K: float) -> float:
    r"""Finite-time blow-up for $r<0$, $N_0>K$: $t_* = \dfrac{1}{|r|}\ln\dfrac{N_0}{N_0-K}$."""
    return float(np.log(N0 / (N0 - K)) / abs(r))


def double_well_rhs(t: float, x: ArrayLike) -> NDArray[np.float64]:
    r"""$\dot x = x - x^3 = -dV/dx$ with $V = -x^2/2 + x^4/4$."""
    x = np.asarray(x, dtype=float)
    return x - x**3


def double_well_potential(x: ArrayLike) -> NDArray[np.float64]:
    r"""$V(x) = -\tfrac12 x^2 + \tfrac14 x^4$."""
    x = np.asarray(x, dtype=float)
    return -0.5 * x**2 + 0.25 * x**4


def saddle_node(t: float, x: ArrayLike, r: float) -> NDArray[np.float64]:
    r"""$\dot x = r + x^2$."""
    return r + np.asarray(x, dtype=float) ** 2


def transcritical(t: float, x: ArrayLike, r: float) -> NDArray[np.float64]:
    r"""$\dot x = r x - x^2$."""
    x = np.asarray(x, dtype=float)
    return r * x - x**2


def pitchfork_super(t: float, x: ArrayLike, r: float) -> NDArray[np.float64]:
    r"""$\dot x = r x - x^3$."""
    x = np.asarray(x, dtype=float)
    return r * x - x**3


def pitchfork_sub(t: float, x: ArrayLike, r: float) -> NDArray[np.float64]:
    r"""$\dot x = r x + x^3 - x^5$."""
    x = np.asarray(x, dtype=float)
    return r * x + x**3 - x**5


def lorenz(t: float, state, sigma: float = 10.0, beta: float = 8.0 / 3.0, rho: float = 28.0):
    r"""Lorenz system $\dot x=\sigma(y-x),\ \dot y=x(\rho-z)-y,\ \dot z=xy-\beta z$."""
    x, y, z = state
    return [sigma * (y - x), x * (rho - z) - y, x * y - beta * z]


def rossler(t: float, state, a: float = 0.2, b: float = 0.2, c: float = 5.7):
    r"""Rossler system $\dot x=-y-z,\ \dot y=x+ay,\ \dot z=b+z(x-c)$."""
    x, y, z = state
    return [-y - z, x + a * y, b + z * (x - c)]


def integrate(rhs, y0, t_span, t_eval=None, method="DOP853", rtol=1e-10, atol=1e-12,
              args=(), **kwargs):
    """``solve_ivp`` with tolerances suitable for chaotic systems."""
    return solve_ivp(rhs, t_span, y0, t_eval=t_eval, method=method, rtol=rtol, atol=atol,
                     args=args, **kwargs)


def hopf_normal_form(t: float, state, mu: float, omega: float = 1.0):
    r"""Hopf normal form in Cartesian form: $\dot r = \mu r - r^3,\ \dot\theta = \omega$."""
    x, y = state
    rr = x * x + y * y
    return [mu * x - omega * y - x * rr, omega * x + mu * y - y * rr]


def van_der_pol(t: float, state, mu: float):
    r"""Van der Pol oscillator $\ddot x - \mu (1 - x^2) \dot x + x = 0$."""
    x, v = state
    return [v, mu * (1.0 - x * x) * v - x]


def duffing_rhs(t: float, state, gamma: float, delta: float = 0.3, omega: float = 1.2):
    r"""Driven double well $\ddot x + \delta \dot x - x + x^3 = \gamma \cos\omega t$."""
    x, v = state
    return [v, -delta * v + x - x**3 + gamma * np.cos(omega * t)]


def duffing_energy(x, v):
    r"""$E = \tfrac12 v^2 - \tfrac12 x^2 + \tfrac14 x^4$."""
    x, v = np.asarray(x, dtype=float), np.asarray(v, dtype=float)
    return 0.5 * v**2 - 0.5 * x**2 + 0.25 * x**4


def duffing_stroboscopic(gammas, n_discard: int = 100, n_keep: int = 200, delta: float = 0.3,
                         omega: float = 1.2, steps_per_period: int = 400, x0: float = 1.0,
                         v0: float = 0.0):
    """Stroboscopic samples ``x(2 pi k / omega)`` for many ``gamma`` at once (vectorised RK4)."""
    g = np.asarray(gammas, dtype=float)
    period = 2.0 * np.pi / omega
    h = period / steps_per_period
    x = np.full_like(g, x0)
    v = np.full_like(g, v0)
    t = 0.0

    def f(tt, xx, vv):
        return vv, -delta * vv + xx - xx**3 + g * np.cos(omega * tt)

    out = np.empty((n_keep, g.size))
    out_v = np.empty((n_keep, g.size))
    for k in range(n_discard + n_keep):
        for _ in range(steps_per_period):
            k1x, k1v = f(t, x, v)
            k2x, k2v = f(t + h / 2, x + h / 2 * k1x, v + h / 2 * k1v)
            k3x, k3v = f(t + h / 2, x + h / 2 * k2x, v + h / 2 * k2v)
            k4x, k4v = f(t + h, x + h * k3x, v + h * k3v)
            x = x + h / 6 * (k1x + 2 * k2x + 2 * k3x + k4x)
            v = v + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
            t += h
        if k >= n_discard:
            out[k - n_discard] = x
            out_v[k - n_discard] = v
    return out, out_v


def rc_rhs(t: float, q, v0: float = 1.0, r_ohm: float = 1.0, c_farad: float = 1.0):
    r"""Charging RC circuit, $R\dot Q + Q/C = V_0$, i.e. $\dot Q = (V_0 - Q/C)/R$."""
    return (v0 - np.asarray(q, dtype=float) / c_farad) / r_ohm


def rc_exact(t, q0: float, v0: float = 1.0, r_ohm: float = 1.0, c_farad: float = 1.0):
    r"""$Q(t) = C V_0 + (Q_0 - C V_0)\, e^{-t/RC}$."""
    t = np.asarray(t, dtype=float)
    return c_farad * v0 + (q0 - c_farad * v0) * np.exp(-t / (r_ohm * c_farad))


def laser_rhs(t: float, n_photons, pump: float, gain: float = 1.0, loss: float = 1.0,
              alpha: float = 1.0):
    r"""Textbook laser model $\dot N = (G N_0 - k) N - \alpha G N^2$ with pump $N_0$.

    It comes from $\dot N = G n N - k N$ with $n = N_0 - \alpha N$ (each emitted photon removes
    one excited atom).
    """
    n = np.asarray(n_photons, dtype=float)
    return (gain * pump - loss) * n - alpha * gain * n**2
