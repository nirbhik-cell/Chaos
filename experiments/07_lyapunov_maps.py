"""Lyapunov exponent of the logistic map, with the bifurcation diagram, and invariant densities."""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from chaos import plotting
from chaos.bifurcation import logistic_diagram
from chaos.lyapunov import map_exponent
from chaos.maps import logistic, logistic_derivative, orbit, tent

SEED = 1


def run(quick: bool = False) -> list:
    plotting.apply_style()
    n_r = 800 if quick else 4000
    r = np.linspace(2.5, 4.0, n_r)
    lam = map_exponent(logistic, logistic_derivative, r, 1000, 2000 if quick else 20_000)
    lam4 = map_exponent(logistic, logistic_derivative, [4.0], 1000, 200_000)[0]
    print(f"lambda(r=4) = {lam4:.4f}, ln 2 = {np.log(2):.4f}")

    fig, ax = plt.subplots()
    ax.plot(r, lam, lw=0.5)
    ax.axhline(0, color="k", lw=0.8)
    ax.axhline(np.log(2), color="k", ls=":", lw=0.8)
    ax.text(2.52, np.log(2) + 0.04, r"$\ln 2$")
    ax.set(xlabel=r"$r$", ylabel=r"$\lambda$", ylim=(-3, 1))
    p1 = plotting.savefig(fig, "bifurcation/lyapunov_logistic.png")

    d = logistic_diagram(r, 500 if quick else 2000, 200 if quick else 500)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True,
                                 gridspec_kw={"height_ratios": [2, 1]})
    a1.plot(np.tile(r, d.shape[0]), d.ravel(), ",k", alpha=0.25, rasterized=True)
    a1.set(ylabel=r"$x$", ylim=(0, 1))
    a1.grid(False)
    a2.plot(r, lam, lw=0.5)
    a2.axhline(0, color="k", lw=0.8)
    a2.set(xlabel=r"$r$", ylabel=r"$\lambda$", ylim=(-3, 1), xlim=(2.5, 4.0))
    fig.subplots_adjust(hspace=0.05)
    p2 = plotting.savefig(fig, "bifurcation/bifurcation_with_lyapunov.png")

    # Natural invariant densities: long orbits against the exact result.
    n = 100_000 if quick else 1_000_000
    x0 = np.random.default_rng(SEED).random()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    xs = orbit(tent, x0, n, mu=1.99)
    axes[0].hist(xs, bins=50, density=True)
    axes[0].set(title=r"Tent map, $\mu=1.99$", xlabel=r"$x$", ylabel=r"$\rho(x)$")
    xs = orbit(logistic, x0, n, r=4.0)
    axes[1].hist(xs, bins=100, density=True, label=f"orbit, $n={n}$")
    g = np.linspace(0.005, 0.995, 500)
    axes[1].plot(g, 1 / (np.pi * np.sqrt(g * (1 - g))), "k", label=r"$1/(\pi\sqrt{x(1-x)})$")
    axes[1].set(title=r"Logistic map, $r=4$", xlabel=r"$x$", ylim=(0, 4))
    axes[1].legend()
    xs = orbit(logistic, x0, n, r=3.8)
    axes[2].hist(xs, bins=200, density=True)
    axes[2].set(title=r"Logistic map, $r=3.8$", xlabel=r"$x$")
    p3 = plotting.savefig(fig, "bifurcation/invariant_density.png")
    return [p1, p2, p3]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    plotting.use_headless()
    print(*run(a.quick), sep="\n")
