"""Henon map: attractor, zooms, bifurcation diagram in a, Lyapunov spectrum."""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from chaos import plotting
from chaos.maps2d import henon, henon_jacobian, henon_orbit, map_spectrum

A, B = 1.4, 0.3


def _henon_bifurcation(a_values, n_transient, n_keep):
    a = np.asarray(a_values, dtype=float)
    x = np.full_like(a, 0.1)
    y = np.full_like(a, 0.1)
    for _ in range(n_transient):
        x, y = 1.0 - a * x * x + y, B * x
    out = np.empty((n_keep, a.size))
    for k in range(n_keep):
        x, y = 1.0 - a * x * x + y, B * x
        out[k] = x
    return out


def run(quick: bool = False) -> list:
    plotting.apply_style()
    paths = []
    n = 50_000 if quick else 400_000
    pts = henon_orbit(n, A, B)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(pts[:, 0], pts[:, 1], ",k", alpha=0.5)
    ax.set(xlabel=r"$x_n$", ylabel=r"$y_n$", title=rf"Henon map, $a={A}$, $b={B}$")
    ax.grid(False)
    paths.append(plotting.savefig(fig, "maps2d/henon_attractor.png"))

    boxes = [((-1.5, 1.5), (-0.5, 0.5)), ((0.5, 1.0), (0.1, 0.25)), ((0.62, 0.72), (0.175, 0.2))]
    pts = henon_orbit(n * 4 if not quick else n, A, B)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    for ax, (xl, yl) in zip(axes, boxes, strict=True):
        ax.plot(pts[:, 0], pts[:, 1], ",k", alpha=0.6)
        ax.set(xlim=xl, ylim=yl, xlabel=r"$x$")
        ax.grid(False)
    axes[0].set_ylabel(r"$y$")
    paths.append(plotting.savefig(fig, "maps2d/henon_zooms.png"))

    a = np.linspace(1.0, 1.5, 800 if quick else 4000)
    with np.errstate(over="ignore", invalid="ignore"):  # orbits that escape to infinity
        d = _henon_bifurcation(a, 1000, 150 if quick else 300)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(np.tile(a, d.shape[0]), d.ravel(), ",k", alpha=0.3, rasterized=True)
    ax.set(xlabel=r"$a$", ylabel=r"$x$", xlim=(1.0, 1.5), ylim=(-1.5, 1.5))
    ax.grid(False)
    paths.append(plotting.savefig(fig, "maps2d/henon_bifurcation.png"))

    lam = map_spectrum(henon, henon_jacobian, [0.1, 0.1], n=100_000 if quick else 1_000_000)
    print(f"Henon spectrum: {lam}, sum {lam.sum():.6f}, ln b = {np.log(B):.6f}")
    assert abs(lam.sum() - np.log(B)) < 1e-3
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    plotting.use_headless()
    print(*run(a.quick), sep="\n")
