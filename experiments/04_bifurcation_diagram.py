"""Logistic-map bifurcation diagrams: full range, zooms, and transients left in."""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from chaos import plotting
from chaos.bifurcation import logistic_diagram, logistic_with_transients


def _diagram(r_lo, r_hi, name, n_r, n_trans, n_keep, size=(10, 6)):
    r = np.linspace(r_lo, r_hi, n_r)
    d = logistic_diagram(r, n_trans, n_keep)
    fig, ax = plt.subplots(figsize=size)
    ax.plot(np.tile(r, n_keep), d.ravel(), ",k", alpha=0.25, rasterized=True)
    ax.set(xlabel=r"$r$", ylabel=r"$x$", xlim=(r_lo, r_hi), ylim=(0, 1))
    ax.grid(False)
    return plotting.savefig(fig, f"bifurcation/{name}.png")


def run(quick: bool = False) -> list:
    plotting.apply_style()
    n_r = 1000 if quick else 10_000
    n_keep = 200 if quick else 1000
    n_trans = 500 if quick else 2000
    paths = [
        _diagram(0.0, 4.0, "logistic_full", n_r, n_trans, n_keep),
        _diagram(2.7, 4.0, "logistic_2p7_4", n_r, n_trans, n_keep),
        _diagram(3.4, 3.7, "logistic_zoom_chaos_onset", n_r, n_trans, n_keep),
        _diagram(3.8, 3.9, "logistic_zoom_period3", n_r, n_trans, n_keep),
    ]

    # Same diagram with the transient drawn as connected curves.
    r = np.linspace(2.7, 4.0, 400 if quick else 1500)
    d = logistic_with_transients(r, 60)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(r, d.T, "-", lw=0.3, color="k", alpha=0.35, rasterized=True)
    ax.set(xlabel=r"$r$", ylabel=r"$x_n$", xlim=(2.7, 4.0), ylim=(0, 1))
    ax.set_title(r"First 60 iterates from $x_0=1/2$, each $n$ joined across $r$")
    ax.grid(False)
    paths.append(plotting.savefig(fig, "bifurcation/logistic_with_transients.png"))
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    plotting.use_headless()
    print(*run(a.quick), sep="\n")
