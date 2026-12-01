"""Tent map: graph and time series at mu = 2 and mu = 1.99 (seed 1)."""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from chaos import plotting
from chaos.maps import orbit, tent

SEED = 1


def run(quick: bool = False, seed: int = SEED) -> list:
    plotting.apply_style()
    paths = []
    x = np.linspace(0, 1, 500)
    fig, ax = plt.subplots()
    ax.plot(x, tent(x, 2.0))
    ax.set(xlabel=r"$x_n$", ylabel=r"$x_{n+1}$", title=r"Tent map, $\mu=2$")
    paths.append(plotting.savefig(fig, "maps/tent_graph.png"))

    x0 = np.random.default_rng(seed).random()
    for mu, name in ((2.0, "mu2"), (1.99, "mu1p99")):
        xs = orbit(tent, x0, 100, mu=mu)
        assert xs.min() >= 0 and xs.max() <= 1
        fig, ax = plt.subplots()
        ax.plot(xs, "o-", ms=3, lw=0.8)
        ax.set(xlabel=r"$n$", ylabel=r"$x_n$", title=rf"Tent map, $\mu={mu}$, seed {seed}")
        paths.append(plotting.savefig(fig, f"maps/tent_timeseries_{name}.png"))
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    plotting.use_headless()
    print(*run(a.quick), sep="\n")
