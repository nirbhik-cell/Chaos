"""Periodic windows, the period-3 cascade and intermittency of the logistic map."""

import argparse
import csv

import matplotlib.pyplot as plt
import numpy as np

from chaos import plotting
from chaos.bifurcation import logistic_diagram, logistic_period
from chaos.intermittency import R_C, mean_laminar_length
from chaos.maps import logistic, orbit


def _widest_window(r, period, p):
    """(start, end) of the longest contiguous run of ``period == p`` on the grid, or None."""
    best, start = None, None
    for i, v in enumerate(list(period == p) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if best is None or i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    return None if best is None else (r[best[0]], r[best[1] - 1])


def run(quick: bool = False) -> list:
    plotting.apply_style()
    paths = []
    r = np.linspace(3.5, 4.0, 1000 if quick else 5000)
    per = logistic_period(r, n_transient=5000 if quick else 20_000)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(r, np.where(per > 0, per, np.nan), ".", ms=1.5)
    ax.set_yscale("log", base=2)
    ax.set(xlabel=r"$r$", ylabel="period of the attractor (blank: $>64$ or chaotic)")
    paths.append(plotting.savefig(fig, "bifurcation/period_staircase.png"))

    docs = plotting.FIGURES_DIR.parent / "docs"
    with open(docs / "period_windows.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["period", "r_start", "r_end", "grid_step"])
        for p in (3, 5, 6, 7):
            win = _widest_window(r, per, p)
            if win:
                w.writerow([p, f"{win[0]:.5f}", f"{win[1]:.5f}", f"{r[1] - r[0]:.1e}"])
                print(f"period {p}: widest window r in [{win[0]:.4f}, {win[1]:.4f}]")
    p3 = r[np.argmax(per == 3)]
    print(f"first r with period 3: {p3:.6f}, exact 1+sqrt8 = {R_C:.6f}, diff {p3 - R_C:.1e}")
    assert abs(p3 - R_C) < 1e-3

    rz = np.linspace(3.8, 3.87, 2000 if quick else 8000)
    d = logistic_diagram(rz, 3000 if quick else 20_000, 200)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(np.tile(rz, d.shape[0]), d.ravel(), ",k", alpha=0.3, rasterized=True)
    ax.axvline(R_C, color=plotting.COLORS[1], ls=":", lw=0.8)
    ax.set(xlabel=r"$r$", ylabel=r"$x$", xlim=(3.8, 3.87))
    ax.grid(False)
    paths.append(plotting.savefig(fig, "bifurcation/period3_cascade.png"))

    eps0 = 1e-3
    xs = orbit(logistic, 0.3, 4000, r=R_C - eps0)[2000:2600]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(xs, "o-", ms=2, lw=0.5)
    ax.set(xlabel=r"$n$", ylabel=r"$x_n$",
           title=r"$r=r_c-10^{-3}$, $r_c=1+\sqrt{8}$: laminar bursts near a 3-cycle")
    paths.append(plotting.savefig(fig, "bifurcation/intermittency_series.png"))

    eps = np.logspace(-5, -2.5, 6 if quick else 10)
    n_steps = 100_000 if quick else 600_000
    L = np.array([mean_laminar_length(e, n_steps) for e in eps])
    slope, icpt = np.polyfit(np.log(eps), np.log(L), 1)
    print(f"intermittency: mean laminar length ~ eps^{slope:.3f} (expected -0.5)")
    fig, ax = plt.subplots()
    ax.loglog(eps, L, "o", label="simulation")
    ax.loglog(eps, np.exp(icpt) * eps**slope, "--", label=rf"fit: $\varepsilon^{{{slope:.2f}}}$")
    ax.loglog(eps, L[0] * (eps / eps[0]) ** -0.5, ":", label=r"$\varepsilon^{-1/2}$")
    ax.set(xlabel=r"$\varepsilon=r_c-r$", ylabel="mean laminar length (units of 3 steps)")
    ax.legend()
    paths.append(plotting.savefig(fig, "bifurcation/intermittency_scaling.png"))
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    plotting.use_headless()
    print(*run(a.quick), sep="\n")
