"""Delay embedding, average mutual information and false nearest neighbours."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree


def embed(x, dim: int, tau: int) -> NDArray[np.float64]:
    r"""Delay vectors $(x_i, x_{i+\tau}, \dots, x_{i+(d-1)\tau})$, shape ``(N - (d-1) tau, d)``."""
    x = np.asarray(x, dtype=float)
    n = x.size - (dim - 1) * tau
    return np.stack([x[k * tau:k * tau + n] for k in range(dim)], axis=1)


def average_mutual_information(x, max_lag: int, bins: int = 32) -> NDArray[np.float64]:
    r"""$I(\tau)$ between $x_i$ and $x_{i+\tau}$ from a joint histogram, $\tau = 1..$ ``max_lag``.

    $I = \sum p_{ab} \ln\dfrac{p_{ab}}{p_a p_b}$ (in nats).
    """
    x = np.asarray(x, dtype=float)
    edges = np.linspace(x.min(), x.max() + 1e-12, bins + 1)
    idx = np.clip(np.digitize(x, edges) - 1, 0, bins - 1)
    out = np.empty(max_lag)
    for lag in range(1, max_lag + 1):
        joint = np.zeros((bins, bins))
        np.add.at(joint, (idx[:-lag], idx[lag:]), 1.0)
        joint /= joint.sum()
        pa, pb = joint.sum(axis=1), joint.sum(axis=0)
        nz = joint > 0
        out[lag - 1] = np.sum(joint[nz] * np.log(joint[nz] / np.outer(pa, pb)[nz]))
    return out


def first_minimum(values, smooth: int = 5) -> int:
    """Lag (counting from 1) of the first local minimum of ``values``.

    The curve is first smoothed with a moving average of ``smooth`` samples, so that histogram
    noise on a steep decline is not mistaken for a minimum.
    """
    v = np.asarray(values, dtype=float)
    if smooth > 1:
        pad = np.pad(v, (smooth // 2, smooth // 2), mode="edge")
        v = np.convolve(pad, np.ones(smooth) / smooth, mode="valid")
    for i in range(1, v.size - 1):
        if v[i] < v[i - 1] and v[i] <= v[i + 1]:
            return i + 1
    return int(np.argmin(v)) + 1


def false_nearest_neighbours(x, tau: int, dims, r_tol: float = 15.0, a_tol: float = 2.0,
                             n_points: int = 5000, theiler: int | None = None,
                             seed: int = 1) -> NDArray[np.float64]:
    r"""Fraction of false nearest neighbours versus embedding dimension (Kennel et al., 1992).

    A nearest neighbour in dimension $d$ is false if adding the next coordinate separates the two
    points by more than ``r_tol`` times their distance in dimension $d$, or if the distance in
    dimension $d+1$ exceeds ``a_tol`` times the attractor size $R_A$ (the standard deviation of
    the data). Neighbours closer in time than ``theiler`` samples (default ``tau``) are skipped.
    """
    x = np.asarray(x, dtype=float)
    theiler = tau if theiler is None else theiler
    r_a = x.std()
    rng = np.random.default_rng(seed)
    out = []
    for d in dims:
        y = embed(x, d + 1, tau)
        base = y[:, :d]
        tree = cKDTree(base)
        n = base.shape[0]
        pick = rng.choice(n, size=min(n_points, n), replace=False)
        dist, nn = tree.query(base[pick], k=2 + 2 * theiler)
        false = 0
        used = 0
        for row, i in enumerate(pick):
            j = None
            for kk in range(1, dist.shape[1]):
                if abs(int(nn[row, kk]) - int(i)) > theiler:
                    j, dd = int(nn[row, kk]), dist[row, kk]
                    break
            if j is None or dd == 0:
                continue
            used += 1
            extra = abs(y[i, d] - y[j, d])
            d_next = np.hypot(dd, extra)
            if extra / dd > r_tol or d_next / r_a > a_tol:
                false += 1
        out.append(false / max(used, 1))
    return np.array(out)
