"""Lorenz system: attractor, projections, sensitive dependence, z-maximum map."""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import argrelmax

from chaos import plotting
from chaos.flows import integrate, lorenz

SIGMA, BETA, RHO = 10.0, 8.0 / 3.0, 28.0
LAMBDA_LIT = 0.9056  # literature value, comparison only
DELTA0 = 1e-10


def _traj(y0, t_end, n):
    return integrate(lorenz, y0, (0, t_end), t_eval=np.linspace(0, t_end, n))


def _divergence(quick):
    """Mean log separation of pairs started DELTA0 apart, averaged over points on the attractor."""
    base = _traj([1, 1, 1], 100, 200).y[:, -1]
    n_pairs = 6 if quick else 24
    rng = np.random.default_rng(1)
    starts = _traj(base, 20 * n_pairs, n_pairs + 1).y[:, 1:].T
    t = np.linspace(0, 40, 801)
    logs = []
    for s in starts:
        d = rng.normal(size=3)
        d *= DELTA0 / np.linalg.norm(d)
        a = integrate(lorenz, s, (0, 40), t_eval=t)
        b = integrate(lorenz, s + d, (0, 40), t_eval=t)
        logs.append(np.log(np.linalg.norm(a.y - b.y, axis=0)))
    return t, np.array(logs)


def run(quick: bool = False) -> list:
    plotting.apply_style()
    paths = []
    sol = _traj([1, 1, 1], 50, 20_000)
    x, y, z = sol.y

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(projection="3d")
    ax.plot(x, y, z, lw=0.4)
    ax.view_init(elev=25, azim=-60)
    ax.set_box_aspect(None, zoom=0.9)
    ax.set(xlabel=r"$x$", ylabel=r"$y$", zlabel=r"$z$")
    paths.append(plotting.savefig(fig, "flows/lorenz_3d.png"))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, (u, v, lu, lv) in zip(axes, ((x, y, "x", "y"), (x, z, "x", "z"), (y, z, "y", "z")),
                                  strict=True):
        ax.plot(u, v, lw=0.3)
        ax.set(xlabel=rf"${lu}$", ylabel=rf"${lv}$")
    paths.append(plotting.savefig(fig, "flows/lorenz_projections.png"))

    # Sensitive dependence: mean of ln|delta x| and fit of the linear growth region.
    t, logs = _divergence(quick)
    mean = logs.mean(axis=0)
    sel = (mean > np.log(1e-8)) & (mean < np.log(1e-1))
    first_sat = np.argmax(mean > np.log(1e-1))
    sel &= np.arange(t.size) < first_sat
    slope, icpt = np.polyfit(t[sel], mean[sel], 1)
    print(f"divergence slope {slope:.3f} vs literature {LAMBDA_LIT} "
          f"({abs(slope / LAMBDA_LIT - 1) * 100:.1f}% off), {logs.shape[0]} pairs")
    assert abs(slope / LAMBDA_LIT - 1) < 0.15
    fig, ax = plt.subplots()
    ax.plot(t, logs.T, lw=0.3, color="0.7")
    ax.plot(t, mean, color=plotting.COLORS[0], label="mean over pairs")
    ax.plot(t[sel], icpt + slope * t[sel], "--", color=plotting.COLORS[1],
            label=rf"fit: slope ${slope:.3f}$")
    ax.set(xlabel=r"$t$", ylabel=r"$\ln\|\delta\mathbf{x}(t)\|$",
           title=rf"$\|\delta\mathbf{{x}}(0)\|=10^{{-10}}$; literature $\lambda_1\approx{LAMBDA_LIT}$")
    ax.legend()
    paths.append(plotting.savefig(fig, "flows/lorenz_divergence.png"))

    # z-maximum map from a long trajectory.
    long = _traj([1, 1, 1], 500 if quick else 2000, 100_000 if quick else 400_000)
    zl = long.y[2][2000:]
    zmax = zl[argrelmax(zl)[0]]
    fig, ax = plt.subplots()
    ax.plot(zmax[:-1], zmax[1:], ".", ms=2)
    ax.set(xlabel=r"$z_n$", ylabel=r"$z_{n+1}$", title=r"Successive maxima of $z(t)$")
    paths.append(plotting.savefig(fig, "flows/lorenz_zmax_map.png"))
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    plotting.use_headless()
    print(*run(a.quick), sep="\n")
