"""Logistic map: graph, time series at r = 3.5, n-th iterates at r = 3."""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from chaos import plotting
from chaos.maps import logistic, nth_iterate, orbit


def run(quick: bool = False) -> list:
    plotting.apply_style()
    paths = []
    x = np.linspace(0, 1, 400)
    fig, ax = plt.subplots()
    for r in (0, 1, 2, 3, 4):
        ax.plot(x, logistic(x, r), label=rf"$r={r}$")
    ax.plot(x, x, "k:", lw=0.8)  # y = x, fixed points are where a curve crosses it
    ax.set(xlabel=r"$x_n$", ylabel=r"$x_{n+1}=F_r(x_n)$")
    ax.legend()
    paths.append(plotting.savefig(fig, "maps/logistic_graph.png"))

    xs = orbit(logistic, 0.456, 100, r=3.5)
    # the old notes said period 3 here, the plot clearly repeats every 4
    assert np.allclose(xs[-8:-4], xs[-4:], atol=1e-9), "expected period 4"
    fig, ax = plt.subplots()
    ax.plot(xs, "o-", ms=3, lw=0.8)
    ax.set(xlabel=r"$n$", ylabel=r"$x_n$", title=r"Logistic map, $r=3.5$, $x_0=0.456$")
    paths.append(plotting.savefig(fig, "maps/logistic_timeseries_r3p5.png"))
    print("period-4 values:", np.round(np.sort(xs[-4:]), 4))

    fig, axes = plt.subplots(2, 2, figsize=(9, 8), sharex=True, sharey=True)
    # r = 3 is the edge of stability: F' = -1 at x = 2/3 so every F^n just touches y = x there
    for ax, n in zip(axes.flat, (1, 2, 4, 8), strict=True):
        ax.plot(x, nth_iterate(logistic, x, n, r=3.0))
        ax.plot(x, x, "k:", lw=0.8)
        ax.set(title=rf"$F^{{{n}}}(x)$, $r=3$")
    for ax in axes[1]:
        ax.set_xlabel(r"$x$")
    paths.append(plotting.savefig(fig, "maps/logistic_iterates_r3.png"))
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    plotting.use_headless()
    print(*run(a.quick), sep="\n")
