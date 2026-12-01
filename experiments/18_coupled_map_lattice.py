"""Coupled map lattices: space-time diagrams and synchronisation measure."""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from chaos import plotting
from chaos.coupled import global_step, ring_step, run_lattice, sync_measure

N = 128
SEED = 1


def run(quick: bool = False) -> list:
    plotting.apply_style()
    paths = []
    n_steps = 100 if quick else 200
    n_trans = 1000 if quick else 3000

    fig, axes = plt.subplots(2, 4, figsize=(14, 7.5), sharey=True)
    for row, r in zip(axes, (3.8, 4.0), strict=True):
        for ax, e in zip(row, (0.05, 0.2, 0.4, 0.6), strict=True):
            h = run_lattice(ring_step, N, e, r, n_steps, SEED, n_trans)
            ax.imshow(h, aspect="auto", cmap="Greys", vmin=0, vmax=1, origin="upper",
                      interpolation="nearest")
            ax.set_title(rf"ring, $r={r}$, $\epsilon={e}$", fontsize=10)
            ax.grid(False)
        row[0].set_ylabel("time $n$ (downwards)")
    for ax in axes[1]:
        ax.set_xlabel("site $i$")
    fig.tight_layout()
    paths.append(plotting.savefig(fig, "coupled/cml_spacetime_grid.png"))

    eps = np.linspace(0, 1, 41 if quick else 101)
    fig, ax = plt.subplots()
    out = {}
    for name, step in (("global", global_step), ("ring", ring_step)):
        for r in (3.8, 4.0):
            s = np.array([sync_measure(run_lattice(step, N, e, r, 300 if quick else 500, SEED,
                                                   n_trans)) for e in eps])
            out[(name, r)] = s
            ax.semilogy(eps, np.maximum(s, 1e-34), label=rf"{name}, $r={r}$")
    ax.axvline(0.5, color="k", ls=":", lw=0.8)
    ax.set(xlabel=r"$\epsilon$",
           ylabel=r"$\sigma^2=\langle(x_i-\bar x)^2\rangle_{i,n}$ (floor $10^{-34}$)")
    ax.legend()
    paths.append(plotting.savefig(fig, "coupled/cml_sigma_vs_eps.png"))

    g = out[("global", 4.0)]
    print("global, r=4: sigma^2 at eps<0.45 min", f"{g[eps < 0.45].min():.2e}",
          "; at eps>0.55 max", f"{g[eps > 0.55].max():.2e}")
    assert g[eps < 0.45].min() > 1e-6
    assert g[eps > 0.55].max() < 1e-20
    print("ring, r=4: sigma^2 min over eps in (0,1]:", f"{out[('ring', 4.0)][1:].min():.3f}")
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    plotting.use_headless()
    print(*run(a.quick), sep="\n")
