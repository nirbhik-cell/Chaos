"""Lorenz bifurcation scan in rho: local maxima of z, fixed points and the Hopf value."""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from chaos import plotting
from chaos.lorenz_scan import hopf_rho, scan_z_maxima


def run(quick: bool = False) -> list:
    plotting.apply_style()
    rhos = np.linspace(0.5, 200.0, 250 if quick else 1000)
    t_end, t_disc, dt = (120.0, 60.0, 0.01) if quick else (240.0, 120.0, 0.005)
    idx, zmax, _ = scan_z_maxima(rhos, t_end, t_disc, dt)
    rho_h = hopf_rho()
    n_with = np.unique(idx).size
    print(f"rho_H = {rho_h:.4f}; {n_with} of {rhos.size} values of rho have local maxima of z "
          f"after the transient (the others settle on a fixed point); smallest such rho = "
          f"{rhos[np.unique(idx)].min():.2f}")

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(rhos[idx], zmax, ",k", alpha=0.5, rasterized=True)
    r1 = np.linspace(1, 200, 400)
    ax.plot(r1[r1 <= rho_h], r1[r1 <= rho_h] - 1, color=plotting.COLORS[1], lw=1.5,
            label=r"$C_\pm$: $z^*=\rho-1$ (stable)")
    ax.plot(r1[r1 > rho_h], r1[r1 > rho_h] - 1, "--", color=plotting.COLORS[1], lw=1.0,
            label=r"$C_\pm$ (unstable)")
    ax.axvline(rho_h, color="k", ls=":", lw=0.8)
    ax.text(rho_h - 1, 60, rf"$\rho_H={rho_h:.2f}$", rotation=90, fontsize=9, ha="right")
    ax.axvline(28.0, color="0.6", ls=":", lw=0.8)
    ax.set(xlabel=r"$\rho$", ylabel=r"local maxima of $z(t)$", xlim=(0, 200))
    ax.legend(loc="upper left")
    ax.grid(False)
    paths = [plotting.savefig(fig, "flows/lorenz_rho_bifurcation.png")]
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    plotting.use_headless()
    print(*run(a.quick), sep="\n")
