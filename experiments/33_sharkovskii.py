"""Which periods exist? Counting periodic orbits of the logistic map (Sharkovskii, Li-Yorke)."""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from chaos import plotting
from chaos.maps import logistic, orbit
from chaos.stability import count_periodic_points

RS = {3.2: "period-2 attractor", 3.5: "period-4 attractor", 3.74: "period-5 window",
      3.84: "period-3 window"}


def run(quick: bool = False) -> list:
    plotting.apply_style()
    p_max = 8 if quick else 10
    n_grid = 400_001 if quick else 2_000_001
    counts = {r: count_periodic_points(r, p_max, n_grid) for r in RS}
    ps = list(range(1, p_max + 1))
    rows = [[f"{r}", RS[r], *[str(counts[r][p]) for p in ps]] for r in RS]
    colours = [["white", "white"] + ["#c8e6c8" if counts[r][p] > 0 else "#f4b6b6" for p in ps]
               for r in RS]
    for r, label in RS.items():
        present = [p for p in ps if counts[r][p] > 0]
        print(f"r = {r} ({label}): periods present {present}; counts {[counts[r][p] for p in ps]}")
    fig, ax = plt.subplots(figsize=(12, 2.6))
    ax.axis("off")
    tbl = ax.table(cellText=rows, cellColours=colours, loc="center",
                   colLabels=["$r$", "attractor", *[f"$p={p}$" for p in ps]])
    tbl.scale(1, 1.6)
    ax.set_title("Number of points of exact period $p$ of the logistic map "
                 "(green: present, red: none)", fontsize=10)
    paths = [plotting.savefig(fig, "bifurcation/sharkovskii_table.png")]

    # Li-Yorke illustration: two orbits at r = 3.9 get arbitrarily close and also far apart.
    n = 200_000 if quick else 2_000_000
    x = orbit(logistic, 0.2, n, r=3.9)
    y = orbit(logistic, 0.7, n, r=3.9)
    d = np.abs(x - y)[1000:]
    print(f"Li-Yorke illustration, r = 3.9, x0 = 0.2 and y0 = 0.7, n = {n}: "
          f"min |x_n - y_n| = {d.min():.2e}, max = {d.max():.3f}, "
          f"fraction of steps with |x_n - y_n| < 1e-3: {np.mean(d < 1e-3):.2e}")
    assert d.min() < 1e-3 and d.max() > 0.5
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    plotting.use_headless()
    print(*run(a.quick), sep="\n")
