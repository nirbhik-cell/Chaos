"""Rossler system: attractor and the bifurcation diagram in c (maxima of x)."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import argrelmax
from tqdm import tqdm

from chaos import plotting
from chaos.flows import integrate, rossler

CACHE = Path(__file__).resolve().parents[1] / "cache"


def _maxima(c, t_discard=200.0, t_end=500.0, dt=0.02):
    t = np.arange(t_discard, t_end, dt)
    sol = integrate(rossler, [1, 1, 1], (0, t_end), t_eval=t, args=(0.2, 0.2, c),
                    rtol=1e-8, atol=1e-10)
    x = sol.y[0]
    return x[argrelmax(x)[0]]


def run(quick: bool = False) -> list:
    plotting.apply_style()
    paths = []

    sol = integrate(rossler, [1, 1, 1], (0, 500), t_eval=np.linspace(0, 500, 100_000),
                    args=(0.2, 0.2, 5.7))
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(projection="3d")
    keep = sol.t > 50  # drop the initial transient
    ax.plot(*sol.y[:, keep], lw=0.3)
    ax.view_init(elev=25, azim=-60)
    ax.set_box_aspect(None, zoom=0.9)
    ax.set(xlabel=r"$x$", ylabel=r"$y$", zlabel=r"$z$")
    paths.append(plotting.savefig(fig, "flows/rossler_3d.png"))

    n_c = 120 if quick else 1000
    cs = np.linspace(1.0, 8.0, n_c)
    CACHE.mkdir(exist_ok=True)
    cache_file = CACHE / f"rossler_bifurcation_{n_c}.npz"
    if cache_file.exists():
        data = np.load(cache_file, allow_pickle=True)["maxima"]
    else:
        data = np.array([_maxima(c) for c in tqdm(cs, desc="rossler scan")], dtype=object)
        np.savez(cache_file, maxima=data)
    fig, ax = plt.subplots(figsize=(10, 6))
    for c, m in zip(cs, data, strict=True):
        ax.plot(np.full(m.size, c), m, ",k", alpha=0.4)
    ax.axvline(5.7, color=plotting.COLORS[1], ls=":", lw=0.8)
    ax.set(xlabel=r"$c$", ylabel=r"local maxima of $x(t)$", xlim=(1, 8))
    ax.grid(False)
    paths.append(plotting.savefig(fig, "flows/rossler_bifurcation.png"))
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    plotting.use_headless()
    print(*run(a.quick), sep="\n")
