"""Chirikov standard map: phase portraits, Lyapunov exponent against K, last invariant curve."""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from chaos import plotting
from chaos.hamiltonian import largest_exponent, max_excursion, standard_map_many

KS = (0.5, 0.9716, 1.5, 2.5, 6.0)
GOLDEN = (np.sqrt(5.0) - 1.0) / 2.0
SEED = 1


def run(quick: bool = False) -> list:
    plotting.apply_style()
    paths = []

    n_grid = 12 if quick else 20
    th0, p0 = np.meshgrid(np.linspace(0, 2 * np.pi, n_grid, endpoint=False),
                          np.linspace(0, 2 * np.pi, n_grid, endpoint=False))
    n_it = 300 if quick else 1000
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.4), sharey=True)
    for ax, k in zip(axes, KS, strict=True):
        th, p = th0.ravel().copy(), p0.ravel().copy()
        for _ in range(n_it):
            th, p = standard_map_many(th, p, k, 1)
            ax.plot(th, np.mod(p, 2 * np.pi), ",k", alpha=0.6)
        ax.set(title=rf"$K={k}$", xlim=(0, 2 * np.pi), ylim=(0, 2 * np.pi), xlabel=r"$\theta$")
        ax.grid(False)
    axes[0].set_ylabel(r"$p \bmod 2\pi$".replace(r"\bmod", r"\;\mathrm{mod}\;"))
    paths.append(plotting.savefig(fig, "maps2d/standard_map_portraits.png"))

    # Lyapunov exponent against K, averaged over random starts, and the large-K approximation.
    ks = np.linspace(0.05, 10.0, 100 if quick else 400)
    n_ic = 6
    rng = np.random.default_rng(SEED)
    th = rng.uniform(0, 2 * np.pi, n_ic)[None, :]
    pp = rng.uniform(0, 2 * np.pi, n_ic)[None, :]
    lam = largest_exponent(ks[:, None], th, pp, 2000 if quick else 20_000)
    lam_mean = lam.mean(axis=1)
    fig, ax = plt.subplots()
    ax.plot(ks, lam_mean, lw=0.8, label=f"mean over {n_ic} random starts")
    kk = ks[ks > 2]
    ax.plot(kk, np.log(kk / 2), "--", label=r"$\ln(K/2)$")
    ax.axvline(0.9716, color="k", ls=":", lw=0.8)
    ax.set(xlabel=r"$K$", ylabel=r"$\lambda_1$")
    ax.legend()
    paths.append(plotting.savefig(fig, "maps2d/standard_map_lyapunov.png"))
    for kv in (6.0, 10.0):
        i = int(np.argmin(np.abs(ks - kv)))
        print(f"K = {ks[i]:.2f}: lambda_1 = {lam_mean[i]:.3f}, ln(K/2) = {np.log(ks[i] / 2):.3f}")

    # Last invariant (golden-mean) curve: the golden-mean orbit stays within a band of |p - p0|
    # of order K while the curve exists. Smallest K whose orbit leaves |p - p0| < 3 within n
    # steps is an upper-bound estimate of K_c: a broken curve leaks slowly, so the estimate
    # decreases towards K_c as n grows.
    kgrid = np.linspace(0.94, 1.06, 61 if quick else 241)
    rows = []
    for n_steps in ((50_000, 200_000) if quick else (200_000, 2_000_000)):
        exc = max_excursion(kgrid, 0.0, 2 * np.pi * GOLDEN, n_steps)
        broken = kgrid[exc > 3.0]
        k_est = broken.min() if broken.size else float("nan")
        rows.append((n_steps, k_est))
        print(f"n = {n_steps}: golden-mean orbit leaves |p-p0| < 3 for K >= {k_est:.4f} "
              f"(grid step {kgrid[1] - kgrid[0]:.4f}); literature K_c = 0.9716")
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    plotting.use_headless()
    print(*run(a.quick), sep="\n")
