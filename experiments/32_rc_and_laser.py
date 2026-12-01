"""RC circuit (a stable 1-D flow) and the laser threshold (a transcritical bifurcation)."""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from chaos import plotting
from chaos.flows import integrate, laser_rhs, rc_exact, rc_rhs

G, K, ALPHA = 2.0, 1.0, 0.5  # gain, loss, depletion; threshold pump N0c = K / G = 0.5


def run(quick: bool = False) -> list:
    plotting.apply_style()
    paths = []

    r_ohm, c_f, v0 = 2.0, 0.5, 3.0
    t = np.linspace(0, 8, 400)
    fig, ax = plt.subplots()
    for q0 in (0.0, 1.5, 4.5):
        sol = integrate(rc_rhs, [q0], (0, 8), t_eval=t, args=(v0, r_ohm, c_f))
        err = np.max(np.abs(sol.y[0] - rc_exact(t, q0, v0, r_ohm, c_f)))
        assert err < 1e-8, err
        ax.plot(t, sol.y[0], label=rf"$Q_0={q0}$")
    ax.axhline(c_f * v0, color="k", ls=":", lw=0.8)
    ax.set(xlabel=r"$t$", ylabel=r"$Q(t)$",
           title=rf"RC circuit, $R={r_ohm}$, $C={c_f}$, $V_0={v0}$: relaxation time $RC={r_ohm * c_f}$")
    ax.legend()
    paths.append(plotting.savefig(fig, "flows/rc_circuit.png"))

    n0c = K / G
    t = np.linspace(0, 40, 800)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for pump, ls in ((0.3, "--"), (0.5, ":"), (0.8, "-"), (1.5, "-")):
        sol = integrate(laser_rhs, [0.2], (0, 40), t_eval=t, args=(pump, G, K, ALPHA))
        a1.plot(t, sol.y[0], ls, label=rf"$N_0={pump}$")
    a1.set(xlabel=r"$t$", ylabel=r"$N(t)$ (photons)")
    a1.legend()
    pumps = np.linspace(0, 2, 200)
    top = np.maximum((G * pumps - K) / (ALPHA * G), 0.0)
    a2.plot(pumps, np.where(pumps >= n0c, top, np.nan), "k-", label="stable")
    a2.plot(pumps, np.where(pumps < n0c, 0.0, np.nan), "k-")
    a2.plot(pumps, np.where(pumps >= n0c, 0.0, np.nan), "k--", label="unstable")
    a2.plot(pumps, np.where(pumps < n0c, (G * pumps - K) / (ALPHA * G), np.nan), "k--")
    a2.axvline(n0c, color="0.6", ls=":", lw=0.8)
    a2.set(xlabel=r"pump $N_0$", ylabel=r"$N^*$", ylim=(-1.5, 3.5))
    a2.legend()
    paths.append(plotting.savefig(fig, "flows/laser_threshold.png"))
    print(f"laser threshold N0c = K/G = {n0c}; steady N* above threshold = (G N0 - K)/(alpha G)")
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    plotting.use_headless()
    print(*run(a.quick), sep="\n")
