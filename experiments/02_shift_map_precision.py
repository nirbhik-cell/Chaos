"""Doubling map: float64 collapse at slope 2, control at 1.99, exact-rational reference."""

import argparse
from fractions import Fraction

import matplotlib.pyplot as plt
import numpy as np

from chaos import plotting
from chaos.maps import doubling, first_hit, orbit, tent
from chaos.precision import float_vs_exact_error

SEED = 1


def run(quick: bool = False, seed: int = SEED) -> list:
    plotting.apply_style()
    paths = []

    # Graph: one branch at a time so no false vertical segments at x = 1/2.
    x = np.linspace(0, 1, 1000, endpoint=False)  # why no endpoint? x=1 is the same point as 0
    fig, ax = plt.subplots()
    for lo, hi in ((0, 0.5), (0.5, 1.0)):
        m = (x >= lo) & (x < hi)
        ax.plot(x[m], doubling(x[m]), color=plotting.COLORS[0])
    ax.set(xlabel=r"$x_n$", ylabel=r"$x_{n+1}$", title=r"Shift map $2x_n \;\mathrm{mod}\; 1$")
    paths.append(plotting.savefig(fig, "maps/shift_graph.png"))

    # Float64 vs exact rational from x0 = 1/3 (not representable in binary).
    n = 80
    err = float_vs_exact_error(Fraction(1, 3), n)
    k = np.arange(n + 1)
    fig, ax = plt.subplots()
    # why clip? once the error is exactly 0 the log axis can't draw it
    ax.semilogy(k, np.maximum(err, 1e-20), "o-", ms=3, label=r"$x_0=1/3$: float64 vs exact")
    # why 2^(n-55)? 1/3 is rounded to ~2^-55 off and the error doubles every step
    ax.semilogy(k, 2.0 ** (k - 55), "--", label=r"$2^{n-55}$")
    ax.set(xlabel=r"$n$", ylabel=r"$|x_n^{\rm float}-x_n^{\rm exact}|$")
    ax.set_ylim(1e-18, 2)
    ax.legend()
    paths.append(plotting.savefig(fig, "precision/shift_float_vs_exact.png"))

    # Iteration at which float64 orbits reach exactly 0.
    n_seeds = 50 if quick else 500
    seeds = np.random.default_rng(seed).random(n_seeds)
    # 300 steps is plenty, nothing collapses after ~64, and 1.99 never does
    hits = {a: [first_hit(orbit(doubling, s, 300, a=a)) for s in seeds] for a in (2.0, 1.99)}
    h2 = [h for h in hits[2.0] if h is not None]
    n199 = sum(h is not None for h in hits[1.99])
    fig, ax = plt.subplots()
    ax.hist(h2, bins=np.arange(40, 70) - 0.5)
    ax.set(xlabel="iteration of first exact 0", ylabel="count",
           title=rf"Slope 2, {n_seeds} seeds (seed {seed}); slope 1.99 collapsed: {n199}")
    paths.append(plotting.savefig(fig, "precision/shift_collapse_iteration_hist.png"))
    print(f"slope 2: {len(h2)}/{n_seeds} collapsed, iterations min {min(h2)} max {max(h2)}")
    print(f"slope 1.99: {n199}/{n_seeds} collapsed")

    # Seeds built like my first scripts' os.urandom(8) / (2**64 - 1): a 64-bit integer rounded to
    # float64. Small seeds keep finer bits than k / 2^53, so collapse can come after n = 53.
    ints = np.random.default_rng(seed).integers(0, 2**64, size=n_seeds, dtype=np.uint64)
    useeds = [int(i) / (2**64 - 1) for i in ints]
    uh = [first_hit(orbit(doubling, u, 300, a=2.0)) for u in useeds]
    fig, ax = plt.subplots()
    ax.hist(uh, bins=np.arange(40, 70) - 0.5)
    ax.axvline(53, color="k", ls=":", lw=0.8)
    ax.set(xlabel="iteration of first exact 0", ylabel="count",
           title=rf"Slope 2, seeds $u/(2^{{64}}-1)$, $u$ 64-bit ({n_seeds} seeds, seed {seed})")
    paths.append(plotting.savefig(fig, "precision/shift_collapse_urandom_style_hist.png"))
    print(f"doubling, 64-bit-integer seeds: collapsed {sum(h is not None for h in uh)}/{n_seeds}, "
          f"iterations min {min(uh)} max {max(uh)}, fraction after 53: "
          f"{np.mean(np.array(uh) > 53):.3f}")

    # Same experiment for the tent map (conjugate to the doubling map at mu = 2).
    thits = {m: [first_hit(orbit(tent, s, 300, mu=m)) for s in seeds] for m in (2.0, 1.99)}
    t2 = [h for h in thits[2.0] if h is not None]
    t199 = sum(h is not None for h in thits[1.99])
    fig, ax = plt.subplots()
    ax.hist(t2, bins=np.arange(40, 70) - 0.5)
    ax.set(xlabel="iteration of first exact 0", ylabel="count",
           title=rf"Tent map, $\mu=2$, {n_seeds} seeds (seed {seed}); $\mu=1.99$ collapsed: {t199}")
    paths.append(plotting.savefig(fig, "precision/tent_collapse_iteration_hist.png"))
    print(f"tent mu=2: {len(t2)}/{n_seeds} reached exactly 0"
          + (f", iterations min {min(t2)} max {max(t2)}" if t2 else ""))
    print(f"tent mu=1.99: {t199}/{n_seeds} reached exactly 0")
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    plotting.use_headless()
    print(*run(a.quick), sep="\n")
