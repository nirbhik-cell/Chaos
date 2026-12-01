"""1-D logistic flow: growth rate, phase line, trajectories (with finite-time blow-up)."""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from chaos import plotting
from chaos.flows import blow_up_time, integrate, logistic_exact, logistic_rhs

N0S = (0.1, 2.5, 5.0, 7.5, 10.0)
K = 5.0


def _blowup_event(t, N, r, K):
    return N[0] - 1e3


_blowup_event.terminal = True


def run(quick: bool = False) -> list:
    plotting.apply_style()
    paths = []

    # Growth rate f(N) = 2N(1 - N/10), the second parameter set used in the first draft.
    N = np.linspace(0, 12, 300)
    fig, ax = plt.subplots()
    ax.plot(N, logistic_rhs(0, N, 2.0, 10.0))
    ax.axhline(0, color="k", lw=0.8)
    ax.set(xlabel=r"$N$", ylabel=r"$\dot N$", title=r"$\dot N = 2N(1-N/10)$")
    paths.append(plotting.savefig(fig, "flows/logistic_growth_rate.png"))

    # Trajectories for r = +1 and -1, K = 5.
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    for ax, r in zip(axes, (1.0, -1.0), strict=True):
        for N0 in N0S:
            sol = integrate(logistic_rhs, [N0], (0, 8), args=(r, K), dense_output=True,
                            events=_blowup_event)
            t = np.linspace(0, sol.t[-1], 400)
            y = sol.sol(t)[0]
            if r > 0:  # closed form check
                err = np.max(np.abs(y - logistic_exact(t, N0, r, K)))
                assert err < 1e-8, err
            note = ""
            if r < 0 and N0 > K:
                note = rf" (blows up, $t_*={blow_up_time(N0, r, K):.2f}$)"
            ax.plot(t, y, label=rf"$N_0={N0}$" + note)
        ax.axhline(K, color="k", ls=":", lw=0.8)
        ax.set(xlabel=r"$t$", title=rf"$r={r:+g}$, $K={K:g}$", ylim=(-0.5, 12))
        ax.legend(fontsize=8)
    axes[0].set_ylabel(r"$N(t)$")
    paths.append(plotting.savefig(fig, "flows/logistic_trajectories.png"))

    # Phase line: f(N) with arrows on the axis, for r = +1 and r = -1.
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    N = np.linspace(-1, 8, 400)
    for ax, r in zip(axes, (1.0, -1.0), strict=True):
        ax.plot(N, logistic_rhs(0, N, r, K))
        ax.axhline(0, color="k", lw=0.8)
        for lo, hi in ((-1, 0), (0, K), (K, 8)):
            mid = 0.5 * (lo + hi)
            d = np.sign(float(logistic_rhs(0, mid, r, K)))
            ax.annotate("", xy=(mid + 0.4 * d, 0), xytext=(mid - 0.4 * d, 0),
                        arrowprops={"arrowstyle": "->", "color": plotting.COLORS[1]})
        fp_stable = (K if r > 0 else 0.0)
        ax.plot([fp_stable], [0], "o", color="k")
        ax.plot([0 if r > 0 else K], [0], "o", mfc="w", color="k")
        ax.set(ylabel=r"$\dot N$", title=rf"$r={r:+g}$: filled = stable, open = unstable")
    axes[1].set_xlabel(r"$N$")
    paths.append(plotting.savefig(fig, "flows/phase_line.png"))
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    plotting.use_headless()
    print(*run(a.quick), sep="\n")
