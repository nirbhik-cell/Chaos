"""Bit streams from chaotic maps and simple statistical tests (educational, not cryptographic)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.special import erfc
from scipy.stats import chi2

from chaos.maps import logistic, tent


def map_bits(f, x0: float, n_bits: int, n_transient: int = 1000, **params) -> NDArray[np.uint8]:
    r"""Bits $b_n = \mathbb 1[x_n > \tfrac12]$ from the orbit of ``f`` in float64."""
    x = float(x0)
    for _ in range(n_transient):
        x = float(f(x, **params))
    out = np.empty(n_bits, dtype=np.uint8)
    for k in range(n_bits):
        x = float(f(x, **params))
        out[k] = x > 0.5
    return out


def logistic_bits(x0: float, n_bits: int, r: float = 4.0) -> NDArray[np.uint8]:
    return map_bits(logistic, x0, n_bits, r=r)


def tent_bits(x0: float, n_bits: int, mu: float = 2.0) -> NDArray[np.uint8]:
    return map_bits(tent, x0, n_bits, mu=mu)


def monobit_p(bits) -> float:
    r"""Frequency test: $z = |\sum(2b-1)| / \sqrt n$, two-sided $p = \mathrm{erfc}(z/\sqrt2)$."""
    b = np.asarray(bits, dtype=np.int64)
    z = abs(int((2 * b - 1).sum())) / np.sqrt(b.size)
    return float(erfc(z / np.sqrt(2.0)))


def runs_p(bits) -> float:
    r"""Wald-Wolfowitz runs test: number of runs against its mean and variance under independence."""
    b = np.asarray(bits, dtype=np.int64)
    n1 = int(b.sum())
    n0 = b.size - n1
    if n1 == 0 or n0 == 0:
        return 0.0
    runs = 1 + int(np.count_nonzero(b[1:] != b[:-1]))
    mean = 1 + 2.0 * n1 * n0 / b.size
    var = 2.0 * n1 * n0 * (2.0 * n1 * n0 - b.size) / (b.size**2 * (b.size - 1.0))
    z = abs(runs - mean) / np.sqrt(var)
    return float(erfc(z / np.sqrt(2.0)))


def serial_correlation(bits, lag: int) -> float:
    r"""Correlation coefficient between $b_i$ and $b_{i+lag}$ (0 if a stream is constant)."""
    b = np.asarray(bits, dtype=float)
    a, c = b[:-lag], b[lag:]
    if a.std() == 0 or c.std() == 0:
        return 0.0
    return float(np.corrcoef(a, c)[0, 1])


def serial_p(bits, lag: int) -> float:
    r"""Two-sided $p$ for the serial correlation, $z = r\sqrt{n - lag}$."""
    n = len(bits) - lag
    z = abs(serial_correlation(bits, lag)) * np.sqrt(n)
    return float(erfc(z / np.sqrt(2.0)))


def blocks_chi2_p(bits) -> float:
    r"""$\chi^2$ test of the frequencies of the 256 values of non-overlapping 8-bit blocks."""
    b = np.asarray(bits, dtype=np.uint8)
    n_blocks = b.size // 8
    vals = np.packbits(b[: n_blocks * 8]).astype(np.int64)
    counts = np.bincount(vals, minlength=256)
    expected = n_blocks / 256.0
    stat = float(((counts - expected) ** 2 / expected).sum())
    return float(chi2.sf(stat, 255))


def run_tests(bits, max_lag: int = 10) -> dict:
    """All tests on one stream: dict of p-values (serial test reported as the smallest p)."""
    ps = [serial_p(bits, k) for k in range(1, max_lag + 1)]
    return {
        "monobit": monobit_p(bits),
        "runs": runs_p(bits),
        "serial_min": float(min(ps)),
        "serial_worst_lag": int(np.argmin(ps)) + 1,
        "blocks_chi2": blocks_chi2_p(bits),
    }
