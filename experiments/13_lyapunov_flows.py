"""Lyapunov spectra of the Lorenz and Rossler flows (Benettin QR)."""

import argparse

import matplotlib.pyplot as plt

from chaos import plotting
from chaos.flows import lorenz, rossler
from chaos.lyapunov import lorenz_jacobian, lyapunov_spectrum, rossler_jacobian

LIT = {"Lorenz": 0.9056, "Rossler": 0.0714}  # literature lambda_1, comparison only


def run(quick: bool = False) -> list:
    plotting.apply_style()
    t_total = 300.0 if quick else 2000.0
    lor = lyapunov_spectrum(lorenz, lorenz_jacobian, [1, 1, 1], 50, t_total)
    ros = lyapunov_spectrum(rossler, rossler_jacobian, [1, 1, 1], 200, t_total)
    trace = -(10.0 + 1.0 + 8.0 / 3.0)
    print("Lorenz", lor, "sum", lor.sum(), "expected", trace)
    print("Rossler", ros, "sum", ros.sum(), "(trace is state dependent)")
    assert abs(lor.sum() - trace) < 1e-3

    rows = [
        ["Lorenz", *[f"{v:+.4f}" for v in lor], f"{lor.sum():+.4f}",
         f"{LIT['Lorenz']:.4f}"],
        ["Rossler", *[f"{v:+.4f}" for v in ros], f"{ros.sum():+.4f}",
         f"{LIT['Rossler']:.4f}"],
    ]
    fig, ax = plt.subplots(figsize=(10, 2.2))
    ax.axis("off")
    tbl = ax.table(cellText=rows, loc="center",
                   colLabels=["system", r"$\lambda_1$", r"$\lambda_2$", r"$\lambda_3$",
                              r"$\sum\lambda_i$", r"$\lambda_1$ (literature)"])
    tbl.scale(1, 1.6)
    ax.set_title(f"Benettin QR, $T={t_total:g}$ after transient; "
                 rf"Lorenz: $-(\sigma+1+\beta)={trace:.4f}$", fontsize=10)
    print("Lorenz lambda_1 error vs literature:", abs(lor[0] / LIT["Lorenz"] - 1))
    print("Kaplan-Yorke dim (Lorenz):", 2 + (lor[0] + lor[1]) / abs(lor[2]),
          " (Rossler):", 2 + (ros[0] + ros[1]) / abs(ros[2]))
    return [plotting.savefig(fig, "flows/lyapunov_spectrum_table.png")]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    plotting.use_headless()
    print(*run(a.quick), sep="\n")
