"""Threshold (limiter) control of the logistic map at r = 4."""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from chaos import plotting
from chaos.control import threshold_run
from chaos.maps import logistic


def run(quick: bool = False) -> list:
    plotting.apply_style()
    paths = []
    c = np.linspace(0.01, 0.99, 400 if quick else 1500)
    d = threshold_run(4.0, c, 1000, 200)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(np.tile(c, d.shape[0]), d.ravel(), ",k", alpha=0.3, rasterized=True)
    ax.plot(c[c <= 0.75], c[c <= 0.75], color=plotting.COLORS[1], lw=0.8,
            label=r"fixed point $x=C$ ($C<3/4$)")
    ax.axvline(0.75, color="k", ls=":", lw=0.8)
    ax.set(xlabel=r"threshold $C$", ylabel=r"$x$", xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="upper left")
    ax.grid(False)
    paths.append(plotting.savefig(fig, "control/threshold_bifurcation.png"))

    below = c < 0.75
    spread = np.ptp(d, axis=0)
    fixed_ok = np.all(spread[below & (c < 0.745)] < 1e-12)
    print(f"all C < 0.745 end on the fixed point x = C: {bool(fixed_ok)}; "
          f"largest spread for C > 0.76: {spread[c > 0.76].max():.3f}")
    assert fixed_ok
    # f(C) > C exactly when C < 3/4 (so the cap is hit again at every step).
    assert np.array_equal(logistic(c, 4.0) > c, c < 0.75)

    fig, ax = plt.subplots()
    for cc, col in zip((0.7, 0.85, 1.0), plotting.COLORS, strict=False):
        x = 0.3
        xs = []
        for _ in range(60):
            x = min(float(logistic(x, 4.0)), cc)
            xs.append(x)
        ax.plot(xs, "o-", ms=3, lw=0.7, color=col, label=rf"$C={cc}$")
    ax.set(xlabel=r"$n$", ylabel=r"$x_n$", title=r"$r=4$, $x_0=0.3$")
    ax.legend()
    paths.append(plotting.savefig(fig, "control/threshold_timeseries.png"))
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    plotting.use_headless()
    print(*run(a.quick), sep="\n")
