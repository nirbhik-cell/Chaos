"""Universality: the sine map r sin(pi x) has the same Feigenbaum constants as the logistic map."""

import argparse
import csv

import matplotlib.pyplot as plt
import numpy as np

from chaos import plotting
from chaos.bifurcation import _iterate_attractor
from chaos.maps import logistic, sine_map
from chaos.stability import (
    accumulation_point,
    alpha_ratios,
    feigenbaum_ratios,
    prong_widths,
    superstable_sequence_map,
)

DELTA, ALPHA = 4.669201609, -2.502907875  # literature values, comparison column only


def run(quick: bool = False) -> list:
    plotting.apply_style()
    paths = []
    n_max = 7 if quick else 9

    r = np.linspace(0.0, 1.0, 1000 if quick else 4000)
    d = _iterate_attractor(sine_map, r, 500 if quick else 2000, 150 if quick else 500)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(np.tile(r, d.shape[0]), d.ravel(), ",k", alpha=0.25, rasterized=True)
    ax.set(xlabel=r"$r$", ylabel=r"$x$", xlim=(0, 1), ylim=(0, 1))
    ax.grid(False)
    paths.append(plotting.savefig(fig, "bifurcation/sine_map_diagram.png"))

    res = {}
    for name, f, lo, hi in (("logistic", logistic, 1.0, 3.9), ("sine", sine_map, 0.01, 0.99)):
        rs = superstable_sequence_map(f, n_max, lo, hi)
        res[name] = {
            "R": rs,
            "delta": feigenbaum_ratios(rs),
            "alpha": alpha_ratios(prong_widths(f, rs)),
            "r_inf": accumulation_point(rs),
        }
        print(f"{name}: delta_{n_max - 1} = {res[name]['delta'][-1]:.6f}, "
              f"alpha_{n_max - 2} = {res[name]['alpha'][-1]:.5f}, r_inf = {res[name]['r_inf']:.7f}")

    csv_path = plotting.FIGURES_DIR.parent / "docs" / "universality_values.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["map", "n", "R_n", "delta_n", "alpha_n"])
        for name, v in res.items():
            for n, rn in enumerate(v["R"]):
                dn = v["delta"][n - 1] if 1 <= n <= len(v["delta"]) else ""
                an = v["alpha"][n - 1] if 1 <= n <= len(v["alpha"]) else ""
                w.writerow([name, n, f"{rn:.12f}", dn if dn == "" else f"{dn:.9f}",
                            an if an == "" else f"{an:.7f}"])

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, c in zip(res, plotting.COLORS, strict=False):
        a1.plot(range(1, len(res[name]["delta"]) + 1), res[name]["delta"], "o-", color=c,
                label=name)
        a2.plot(range(1, len(res[name]["alpha"]) + 1), res[name]["alpha"], "o-", color=c,
                label=name)
    a1.axhline(DELTA, color="k", ls=":", lw=0.8, label="literature")
    a2.axhline(ALPHA, color="k", ls=":", lw=0.8, label="literature")
    a1.set(xlabel=r"$n$", ylabel=r"$\delta_n$")
    a2.set(xlabel=r"$n$", ylabel=r"$d_n/d_{n+1}$")
    a1.legend()
    paths.append(plotting.savefig(fig, "bifurcation/universality_comparison.png"))
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    plotting.use_headless()
    print(*run(a.quick), sep="\n")
