"""Cobweb diagrams: logistic map at r = 2.8, 3.2, 3.5, 3.9 and tent map at mu = 1.5, 2."""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from chaos import plotting
from chaos.maps import cobweb, logistic, tent

X0 = 0.2


def _panel(ax, f, title, n, **params):
    x = np.linspace(0, 1, 400)
    ax.plot(x, f(x, **params), color=plotting.COLORS[0])
    ax.plot(x, x, "k:", lw=0.8)
    cx, cy = cobweb(f, X0, n, **params)
    ax.plot(cx, cy, color=plotting.COLORS[1], lw=0.7)
    ax.set(title=title, xlim=(0, 1), ylim=(0, 1))


def run(quick: bool = False) -> list:
    plotting.apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(9, 9), sharex=True, sharey=True)
    for ax, r in zip(axes.flat, (2.8, 3.2, 3.5, 3.9), strict=True):
        _panel(ax, logistic, rf"$r={r}$, $x_0={X0}$", 60, r=r)
    for ax in axes[1]:
        ax.set_xlabel(r"$x_n$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$x_{n+1}$")
    p1 = plotting.savefig(fig, "maps/cobweb_logistic_grid.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
    for ax, mu in zip(axes, (1.5, 2.0), strict=True):
        _panel(ax, tent, rf"Tent map, $\mu={mu}$, $x_0={X0}$", 40, mu=mu)
        ax.set_xlabel(r"$x_n$")
    axes[0].set_ylabel(r"$x_{n+1}$")
    p2 = plotting.savefig(fig, "maps/cobweb_tent.png")
    return [p1, p2]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    plotting.use_headless()
    print(*run(a.quick), sep="\n")
