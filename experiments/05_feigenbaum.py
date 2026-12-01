"""Feigenbaum delta from super-stable parameters R_n of the logistic map."""

import argparse
import csv

import matplotlib.pyplot as plt

from chaos import plotting
from chaos.stability import feigenbaum_ratios, superstable_sequence

DELTA = 4.669201609  # literature value, used only for the comparison column


def run(quick: bool = False) -> list:
    plotting.apply_style()
    n_max = 7 if quick else 9
    rs = superstable_sequence(n_max)
    ds = feigenbaum_ratios(rs)

    csv_path = plotting.FIGURES_DIR.parent / "docs" / "feigenbaum_values.csv"
    csv_path.parent.mkdir(exist_ok=True)
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["n", "R_n", "delta_n", "delta_n_minus_literature"])
        for n, r in enumerate(rs):
            d = ds[n - 1] if 1 <= n <= len(ds) else None
            w.writerow([n, f"{r:.12f}", "" if d is None else f"{d:.9f}",
                        "" if d is None else f"{d - DELTA:.2e}"])

    rows = [[str(n), f"{r:.10f}",
             f"{ds[n - 1]:.6f}" if 1 <= n <= len(ds) else "",
             f"{ds[n - 1] - DELTA:+.1e}" if 1 <= n <= len(ds) else ""]
            for n, r in enumerate(rs)]
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(rows) + 1))
    ax.axis("off")
    tbl = ax.table(cellText=rows,
                   colLabels=[r"$n$", r"$R_n$", r"$\delta_n$", r"$\delta_n-4.669201609$"],
                   loc="center")
    tbl.scale(1, 1.3)
    paths = [plotting.savefig(fig, "bifurcation/feigenbaum_table.png")]
    print(f"delta_{len(ds)} = {ds[-1]:.6f}")
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    plotting.use_headless()
    print(*run(a.quick), sep="\n")
