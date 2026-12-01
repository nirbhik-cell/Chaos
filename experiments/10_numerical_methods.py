"""Euler, midpoint and RK4 on the logistic ODE: global error against step size."""

import argparse

import matplotlib.pyplot as plt

from chaos import plotting
from chaos.flows import logistic_exact, logistic_rhs
from chaos.numerics import convergence_orders

R, K, N0, T_END = 1.0, 5.0, 0.5, 2.0


def run(quick: bool = False) -> list:
    plotting.apply_style()

    def f(t, N):
        return float(logistic_rhs(t, N, R, K))

    exact = float(logistic_exact(T_END, N0, R, K))
    ks = range(2, 9 if quick else 11)  # h = T_END / 2^k
    res = convergence_orders(f, exact, N0, T_END, ks)
    fig, ax = plt.subplots()
    for name, d in res.items():
        ax.loglog(d["h"], d["err"], "o-", label=f"{name}: slope {d['order']:.2f}")
        print(f"{name}: fitted order {d['order']:.3f}")
    ax.set(xlabel=r"$h$", ylabel=rf"$|N_{{\rm num}}(t={T_END:g})-N_{{\rm exact}}|$",
           title=rf"$\dot N=rN(1-N/K)$, $r={R:g}$, $K={K:g}$, $N_0={N0:g}$")
    ax.legend()
    return [plotting.savefig(fig, "flows/convergence_orders.png")]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    plotting.use_headless()
    print(*run(a.quick), sep="\n")
