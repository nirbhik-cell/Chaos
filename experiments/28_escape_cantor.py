"""Escape for r > 4: survival fraction, iterates of F, Cantor construction, box dimension."""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from chaos import plotting
from chaos.escape import box_count, survival_fraction, survivor_intervals
from chaos.maps import logistic, nth_iterate

RS = (4.1, 4.5, 5.0)


def run(quick: bool = False) -> list:
    plotting.apply_style()
    paths = []

    x = np.linspace(0, 1, 2000)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    for ax, n in zip(axes, (1, 2, 3), strict=True):
        ax.plot(x, nth_iterate(logistic, x, n, r=4.5))
        ax.axhline(1.0, color="k", ls=":", lw=0.8)
        ax.set(title=rf"$F^{{{n}}}(x)$, $r=4.5$", xlabel=r"$x$", ylim=(0, 7 if n == 3 else 5))
    axes[0].set_ylabel(r"$F^n(x)$")
    paths.append(plotting.savefig(fig, "maps/escape_iterates_r4p5.png"))

    n_max = 12 if quick else 18
    n_points = 400_000 if quick else 4_000_001
    fig, ax = plt.subplots()
    for r in RS:
        s = survival_fraction(r, n_max, n_points)
        n = np.arange(1, n_max + 1)
        k = n[s[1:] > 50.0 / n_points * 1.0 + 1e-12][-1]  # keep points above the sampling floor
        m = (n >= 2) & (n <= k) & (s[1:] > 200.0 / n_points)
        slope, icpt = np.polyfit(n[m], np.log(s[1:][m]), 1)
        resid = np.log(s[1:][m]) - (slope * n[m] + icpt)
        r2 = 1 - resid.var() / np.log(s[1:][m]).var()
        print(f"r = {r}: decay rate {-slope:.4f} per step (exp({slope:.4f} n)), R^2 = {r2:.5f}")
        assert r2 > 0.99
        ax.semilogy(n, s[1:], "o", ms=4, label=rf"$r={r}$: rate ${-slope:.3f}$")
        ax.semilogy(n[m], np.exp(icpt + slope * n[m]), "-", lw=0.8, color="k")
    ax.set(xlabel=r"$n$", ylabel="fraction of $[0,1]$ still inside after $n$ steps")
    ax.legend()
    paths.append(plotting.savefig(fig, "maps/survival_fraction.png"))

    # Cantor construction and box-counting dimension of the survivors.
    fig, ax = plt.subplots(figsize=(10, 4))
    r_show = 4.5
    for lev in range(6):
        iv = survivor_intervals(r_show, lev)
        for a, b in iv:
            ax.plot([a, b], [-lev, -lev], color="k", lw=4, solid_capstyle="butt")
    ax.set(xlabel=r"$x_0$", ylabel="level $k$ (surviving $k$ steps)",
           yticks=-np.arange(6), yticklabels=[str(i) for i in range(6)],
           title=rf"Points of $[0,1]$ that stay in $[0,1]$ for $k$ steps, $r={r_show}$")
    paths.append(plotting.savefig(fig, "maps/cantor_levels.png"))

    level = 14 if quick else 18
    for r in RS:
        iv = survivor_intervals(r, level)
        js = np.arange(2, 11)
        counts = np.array([box_count(iv, 2.0**-j) for j in js])
        m = js <= 8
        slope = np.polyfit(np.log(2.0**-js[m]), np.log(counts[m]), 1)[0]
        pts = np.concatenate([iv[:, 0], iv[:, 1]])
        min_slope = np.abs(r * (1 - 2 * pts)).min()
        print(f"r = {r}: box dimension estimate {-slope:.3f} (level {level}, boxes 2^-2..2^-8); "
              f"min |F'| on level-{level} endpoints = {min_slope:.3f}")
    print(f"2 + sqrt(5) = {2 + np.sqrt(5):.4f}")
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    plotting.use_headless()
    print(*run(a.quick), sep="\n")
