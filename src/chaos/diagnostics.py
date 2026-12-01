"""Time-series diagnostics: autocorrelation, spectrum, Rosenstein exponent and the 0-1 test."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree


def autocorrelation(x, max_lag: int) -> NDArray[np.float64]:
    r"""Normalised autocorrelation $\rho(k)$ for $k = 0..$ ``max_lag`` (via FFT)."""
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    n = x.size
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[: max_lag + 1]
    return ac / ac[0]


def power_spectrum(x, dt: float) -> tuple[NDArray, NDArray]:
    """One-sided periodogram (frequencies, power) of ``x`` sampled every ``dt``."""
    x = np.asarray(x, dtype=float)
    x = (x - x.mean()) * np.hanning(x.size)
    p = np.abs(np.fft.rfft(x)) ** 2 / x.size
    return np.fft.rfftfreq(x.size, dt), p


def rosenstein_divergence(y: NDArray, max_steps: int, theiler: int, n_ref: int = 3000,
                          seed: int = 1) -> NDArray[np.float64]:
    r"""Mean $\ln\|y_{i+k} - y_{j(i)+k}\|$ over reference points, $k = 0..$ ``max_steps``.

    $j(i)$ is the nearest neighbour of $y_i$ at least ``theiler`` samples away in time
    (Rosenstein et al., 1993).
    """
    n = y.shape[0] - max_steps
    tree = cKDTree(y[:n])
    rng = np.random.default_rng(seed)
    refs = rng.choice(n, size=min(n_ref, n), replace=False)
    k_nn = 2 * theiler + 2
    _, nn = tree.query(y[refs], k=k_nn)
    logs = np.zeros(max_steps + 1)
    used = 0
    for row, i in enumerate(refs):
        far = np.abs(nn[row] - i) > theiler
        if not far.any():
            continue
        j = int(nn[row][np.argmax(far)])
        d = np.linalg.norm(y[i:i + max_steps + 1] - y[j:j + max_steps + 1], axis=1)
        if np.any(d == 0):
            continue
        logs += np.log(d)
        used += 1
    return logs / used


def zero_one_test(phi, n_c: int = 100, seed: int = 1, c_range=(np.pi / 5, 4 * np.pi / 5)) -> float:
    r"""Gottwald-Melbourne 0-1 test for chaos (correlation method, as in their 2009 paper).

    For each $c$: $p_c(n) = \sum_{j\le n}\phi_j\cos jc$, $q_c(n)=\sum_{j\le n}\phi_j\sin jc$;
    $M_c(n) = \langle[p_c(j+n)-p_c(j)]^2 + [q_c(j+n)-q_c(j)]^2\rangle_j$ for $n \le n_{cut}=N/10$;
    $D_c(n) = M_c(n) - (\bar\phi)^2 (1-\cos nc)/(1-\cos c)$; $K_c = \mathrm{corr}(n, D_c(n))$.
    Returns the median of $K_c$ over ``n_c`` values of $c$ drawn uniformly from ``c_range``.
    """
    phi = np.asarray(phi, dtype=float)
    n_total = phi.size
    n_cut = n_total // 10
    c = np.random.default_rng(seed).uniform(*c_range, size=n_c)
    j = np.arange(1, n_total + 1)
    p = np.cumsum(phi[None, :] * np.cos(np.outer(c, j)), axis=1)
    q = np.cumsum(phi[None, :] * np.sin(np.outer(c, j)), axis=1)
    m_len = n_total - n_cut
    big_m = np.empty((n_c, n_cut))
    for n in range(1, n_cut + 1):
        dp = p[:, n:n + m_len] - p[:, :m_len]
        dq = q[:, n:n + m_len] - q[:, :m_len]
        big_m[:, n - 1] = np.mean(dp**2 + dq**2, axis=1)
    n_arr = np.arange(1, n_cut + 1)
    osc = phi.mean() ** 2 * (1 - np.cos(np.outer(c, n_arr))) / (1 - np.cos(c))[:, None]
    d = big_m - osc
    nn = n_arr - n_arr.mean()
    dd = d - d.mean(axis=1, keepdims=True)
    k_c = (dd @ nn) / np.sqrt((dd**2).sum(axis=1) * (nn**2).sum())
    return float(np.median(k_c))
