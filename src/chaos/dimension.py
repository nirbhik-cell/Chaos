"""Correlation dimension (Grassberger-Procaccia) and a box-counting helper."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree


def correlation_sum(points: NDArray, scales: ArrayLike) -> NDArray[np.float64]:
    r"""$C(\ell) = \dfrac{2}{M(M-1)} \#\{(i<j): \|y_i - y_j\| < \ell\}$ for each scale."""
    scales = np.sort(np.asarray(scales, dtype=float))
    tree = cKDTree(points)
    counts = tree.count_neighbors(tree, scales, cumulative=True)  # includes i = j pairs
    m = points.shape[0]
    return (counts - m) / (m * (m - 1.0))


def local_slopes(scales, c, window: int = 4) -> NDArray[np.float64]:
    r"""Slope of $\ln C$ against $\ln\ell$ in a sliding window of ``window`` points."""
    ls, lc = np.log(np.asarray(scales)), np.log(np.asarray(c))
    out = np.full(ls.size, np.nan)
    for i in range(ls.size - window + 1):
        out[i + window // 2] = np.polyfit(ls[i:i + window], lc[i:i + window], 1)[0]
    return out


def fit_dimension(scales, c, lo: float, hi: float) -> float:
    r"""Slope of $\ln C(\ell)$ against $\ln\ell$ over $\ell \in [lo, hi]$."""
    scales, c = np.asarray(scales), np.asarray(c)
    m = (scales >= lo) & (scales <= hi) & (c > 0)
    return float(np.polyfit(np.log(scales[m]), np.log(c[m]), 1)[0])
