"""Two coupled logistic maps at r = 4: synchronisation and the transverse Lyapunov exponent."""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from chaos import plotting
from chaos.coupled import (
    transverse_exponent,
    two_coupled_jacobian,
    two_coupled_orbit,
    two_coupled_step,
)
from chaos.maps2d import map_spectrum

LN2 = np.log(2.0)
X0, Y0 = 0.3, 0.30001


def run(quick: bool = False) -> list:
    plotting.apply_style()
    paths = []

    eps_list = (0.1, 0.3, 0.5, 0.8)
    x, y = two_coupled_orbit(X0, Y0, np.array(eps_list), 200)
    fig, ax = plt.subplots()
    for j, e in enumerate(eps_list):
        ax.semilogy(np.maximum(np.abs(x[:, j] - y[:, j]), 1e-17), lw=0.9,
                    label=rf"$\epsilon={e}$")
    ax.set(xlabel=r"$n$", ylabel=r"$|x_n-y_n|$", title=rf"$r=4$, $x_0={X0}$, $y_0={Y0}$")
    ax.legend()
    paths.append(plotting.savefig(fig, "coupled/sync_timeseries.png"))

    n_eps = 100 if quick else 400
    eps = np.linspace(0.005, 0.995, n_eps)
    n_qr = 3000 if quick else 40_000
    eps_qr = eps[:: max(1, n_eps // 50)]  # about 50 values of eps for the QR check
    lam_perp = np.array([
        map_spectrum(lambda s, e=e: two_coupled_step(s, e),
                     lambda s, e=e: two_coupled_jacobian(s, e), [0.3, 0.3], n=n_qr)[1]
        for e in eps_qr
    ])
    fig, ax = plt.subplots()
    ax.plot(eps, [transverse_exponent(LN2, e) for e in eps], label=r"$\ln2+\ln|1-2\epsilon|$")
    ax.plot(eps_qr, lam_perp, ".", ms=4, label="QR of the $2\\times2$ Jacobian")
    ax.axhline(0, color="k", lw=0.8)
    for e in (0.25, 0.75):
        ax.axvline(e, color="k", ls=":", lw=0.8)
    ax.set(xlabel=r"$\epsilon$", ylabel=r"$\lambda_\perp$", ylim=(-3, 0.8))
    ax.legend()
    paths.append(plotting.savefig(fig, "coupled/transverse_lyapunov.png"))

    xx, yy = two_coupled_orbit(X0, Y0, eps, 6000)
    mean_diff = np.abs(xx[-1000:] - yy[-1000:]).mean(axis=0)
    synced = mean_diff < 1e-8
    inside = (eps > 0.25) & (eps < 0.75)
    wrong = eps[synced != inside]
    print(f"synchronised for {synced.sum()} of {n_eps} values of eps; "
          f"disagreements with 1/4 < eps < 3/4 at eps = {np.round(wrong, 3).tolist()}")
    lo = eps[synced].min()
    hi = eps[synced].max()
    print(f"numerical synchronisation window: [{lo:.3f}, {hi:.3f}] (predicted 0.25 to 0.75)")
    fig, ax = plt.subplots()
    ax.semilogy(eps, np.maximum(mean_diff, 1e-17), ".", ms=3)
    for e in (0.25, 0.75):
        ax.axvline(e, color="k", ls=":", lw=0.8)
    ax.set(xlabel=r"$\epsilon$", ylabel=r"$\langle|x-y|\rangle$ (last 1000 of 6000 steps)")
    paths.append(plotting.savefig(fig, "coupled/sync_vs_epsilon.png"))
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    plotting.use_headless()
    print(*run(a.quick), sep="\n")
