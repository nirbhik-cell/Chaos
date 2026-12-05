"""Fixed points, multipliers, period-p stability and super-stable parameters."""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from chaos.maps import logistic, logistic_derivative, nth_iterate


def logistic_fixed_points(r: float) -> tuple[float, float]:
    r"""Fixed points $x^*=0$ and $x^*=1-1/r$."""
    return 0.0, 1.0 - 1.0 / r


def period_multiplier(orbit_points, r: float) -> float:
    r"""$\lambda_p = \prod_i F_r'(x_i)$ over one period of the cycle."""
    return float(np.prod(logistic_derivative(np.asarray(orbit_points), r)))


def period_two_points(r: float) -> tuple[float, float]:
    r"""$x_\pm = \dfrac{(r+1) \pm \sqrt{(r+1)(r-3)}}{2r}$, real for $r \ge 3$."""
    root = np.sqrt((r + 1) * (r - 3))
    return ((r + 1) + root) / (2 * r), ((r + 1) - root) / (2 * r)


def _g(r: float, n: int) -> float:
    return float(nth_iterate(logistic, 0.5, 2**n, r=r)) - 0.5


def superstable_r(n: int, guess: float, width: float, n_scan: int = 400) -> float:
    r"""Root of $F_r^{2^n}(1/2) = 1/2$ nearest to ``guess`` within ``guess`` $\pm$ ``width``.

    Scans for sign changes of $g(r)=F_r^{2^n}(1/2)-1/2$, then refines the one closest to
    ``guess`` with Brent's method.
    """
    grid = np.linspace(guess - width, guess + width, n_scan)
    vals = np.array([_g(r, n) for r in grid])
    idx = np.flatnonzero(np.sign(vals[:-1]) * np.sign(vals[1:]) < 0)
    if idx.size == 0:
        raise ValueError(f"no sign change for n={n} near {guess}")
    mids = 0.5 * (grid[idx] + grid[idx + 1])
    i = idx[np.argmin(np.abs(mids - guess))]
    return brentq(lambda r: _g(r, n), grid[i], grid[i + 1], xtol=1e-15, rtol=1e-15)


def superstable_sequence(n_max: int) -> list[float]:
    r"""Super-stable parameters $R_0, \dots, R_{n_{\max}}$ of the $2^n$-cycles through $x=1/2$.

    $R_0 = 2$ is exact ($F_2(1/2)=1/2$). Later guesses extrapolate with the ratio
    $\delta \approx 4.67$, which is only used to place the search window.
    """
    rs = [2.0]
    if n_max >= 1:
        # F(1/2) = r/4 and F(r/4) = 1/2 give r^3 - 4 r^2 + 8 = (r - 2)(r^2 - 2r - 4) = 0.
        rs.append(float(1.0 + np.sqrt(5.0)))
    for n in range(2, n_max + 1):
        step = (rs[-1] - rs[-2]) / 4.669
        rs.append(superstable_r(n, rs[-1] + step, 0.4 * abs(step)))
    return rs


def superstable_sequence_map(f, n_max: int, r_lo: float, r_hi: float, n_scan: int = 20_000,
                             delta_guess: float = 4.669) -> list[float]:
    r"""Super-stable parameters $R_0, \dots, R_{n_{\max}}$ of a unimodal map ``f(x, r)``.

    The critical point is taken at $x = 1/2$. $R_0$ and $R_1$ are the first roots of
    $g_n(r) = f_r^{2^n}(1/2) - 1/2$ found by scanning $[r_{lo}, r_{hi}]$ upwards (each above
    the previous one). Later $R_n$ are bracketed around an extrapolated guess, with
    ``delta_guess`` used only to place the bracket.
    """
    def g(r: float, n: int) -> float:
        return float(nth_iterate(f, 0.5, 2**n, r=r)) - 0.5

    grid = np.linspace(r_lo, r_hi, n_scan)
    rs: list[float] = []
    for n in range(min(2, n_max + 1)):
        start = rs[-1] + 1e-6 if rs else r_lo
        sub = grid[grid > start]
        vals = np.array([g(r, n) for r in sub])
        idx = np.flatnonzero(np.sign(vals[:-1]) * np.sign(vals[1:]) < 0)
        if idx.size == 0:
            raise ValueError(f"no root of g_{n} above {start}")
        rs.append(brentq(lambda r, n=n: g(r, n), sub[idx[0]], sub[idx[0] + 1],
                         xtol=1e-15, rtol=1e-15))
    for n in range(2, n_max + 1):
        step = (rs[-1] - rs[-2]) / delta_guess
        guess, width = rs[-1] + step, 0.4 * abs(step)
        grid_n = np.linspace(guess - width, guess + width, 400)
        vals = np.array([g(r, n) for r in grid_n])
        idx = np.flatnonzero(np.sign(vals[:-1]) * np.sign(vals[1:]) < 0)
        if idx.size == 0:
            raise ValueError(f"no sign change for n={n} near {guess}")
        mids = 0.5 * (grid_n[idx] + grid_n[idx + 1])
        i = idx[np.argmin(np.abs(mids - guess))]
        rs.append(brentq(lambda r, n=n: g(r, n), grid_n[i], grid_n[i + 1],
                         xtol=1e-15, rtol=1e-15))
    return rs


def accumulation_point(rs: list[float]) -> float:
    r"""Aitken $\Delta^2$ extrapolation of the last three entries of ``rs``."""
    d1, d2 = rs[-2] - rs[-3], rs[-1] - rs[-2]
    return rs[-1] - d2**2 / (d2 - d1)


def prong_widths(f, rs: list[float]) -> list[float]:
    r"""Signed distance $d_n = f_{R_n}^{2^{n-1}}(1/2) - 1/2$ for $n = 1, \dots$ (``rs[n] = R_n``).

    At the super-stable parameter $R_n$ the point of the $2^n$-cycle nearest to the critical
    point $x = 1/2$ is $f^{2^{n-1}}(1/2)$.
    """
    return [float(nth_iterate(f, 0.5, 2 ** (n - 1), r=rs[n])) - 0.5 for n in range(1, len(rs))]


def alpha_ratios(d: list[float]) -> list[float]:
    r"""$d_n / d_{n+1}$, which tends to the Feigenbaum constant $\alpha$ (negative)."""
    return [d[i] / d[i + 1] for i in range(len(d) - 1)]


def feigenbaum_ratios(rs: list[float]) -> list[float]:
    r"""$\delta_n = (r_n - r_{n-1})/(r_{n+1} - r_n)$ for $n = 1, \dots, len(rs)-2$."""
    return [(rs[n] - rs[n - 1]) / (rs[n + 1] - rs[n]) for n in range(1, len(rs) - 1)]


def _mobius(n: int) -> int:
    """Moebius function mu(n) by trial division."""
    result, m, p = 1, n, 2
    while p * p <= m:
        if m % p == 0:
            m //= p
            if m % p == 0:
                return 0
            result = -result
        p += 1
    return -result if m > 1 else result


def count_periodic_points(r: float, p_max: int, n_grid: int = 2_000_001) -> dict[int, int]:
    r"""Number of points of exact period $p$ of the logistic map, $p = 1..p_{\max}$.

    Roots of $F_r^p(x) = x$ on $[0, 1]$ are counted as sign changes on a fine grid, then
    $N_{\rm exact}(p) = \sum_{d \mid p} \mu(p/d)\, N(d)$. Tangent (double) roots would be missed,
    so $r$ must not lie at a bifurcation.
    """
    x = np.linspace(0.0, 1.0, n_grid)
    cur = x.copy()
    n_roots: dict[int, int] = {}
    for p in range(1, p_max + 1):
        cur = logistic(cur, r)
        g = cur - x
        n_roots[p] = int(np.count_nonzero(g[:-1] * g[1:] < 0)) + int(np.count_nonzero(g == 0))
    return {p: sum(_mobius(p // d) * n_roots[d] for d in range(1, p + 1) if p % d == 0)
            for p in range(1, p_max + 1)}
