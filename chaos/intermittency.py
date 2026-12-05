"""Type-I intermittency of the logistic map just below the period-3 window."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from chaos.maps import logistic

R_C = 1.0 + np.sqrt(8.0)


def laminar_lengths(r: float, n_steps: int, x0: float = 0.3, threshold: float = 0.02,
                    n_transient: int = 1000) -> NDArray[np.int64]:
    r"""Lengths (in units of 3 iterations) of laminar phases of the logistic map at ``r``.

    With $y_k = x_{3k}$ the map $F^3$ has a near-tangency to the diagonal at $r_c = 1+\sqrt8$.
    A step is laminar when $|y_{k+1} - y_k| < $ ``threshold``. A laminar phase is a maximal run
    of laminar steps.
    """
    x = x0
    for _ in range(n_transient):
        x = float(logistic(x, r))
    ys = np.empty(n_steps + 1)
    for k in range(n_steps + 1):
        ys[k] = x
        for _ in range(3):
            x = float(logistic(x, r))
    lam = np.abs(np.diff(ys)) < threshold
    edges = np.flatnonzero(np.diff(np.concatenate([[0], lam.astype(int), [0]])))
    runs = edges[1::2] - edges[0::2]
    return runs.astype(np.int64)


def mean_laminar_length(eps: float, n_steps: int = 400_000, **kw) -> float:
    """Mean laminar length at $r = r_c - \\varepsilon$."""
    runs = laminar_lengths(R_C - eps, n_steps, **kw)
    return float(runs.mean()) if runs.size else float("nan")
