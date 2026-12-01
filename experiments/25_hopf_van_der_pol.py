"""Hopf normal form and the Van der Pol oscillator."""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from chaos import plotting
from chaos.flows import hopf_normal_form, integrate, van_der_pol


def _period(mu, t_end):
    t = np.linspace(0, t_end, int(t_end * 40))
    sol = integrate(van_der_pol, [2.0, 0.0], (0, t_end), t_eval=t, args=(mu,),
                    rtol=1e-9, atol=1e-11)
    x = sol.y[0]
    up = np.flatnonzero((x[:-1] < 0) & (x[1:] >= 0))
    return np.diff(t[up])[2:].mean()


def run(quick: bool = False) -> list:
    plotting.apply_style()
    paths = []

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharey=True)
    starts = [(a, b) for a in (-1.2, 0.0, 1.2) for b in (-1.2, 0.0, 1.2) if (a, b) != (0, 0)]
    starts += [(0.1, 0.0), (0.0, 0.1)]
    for ax, mu in zip(axes, (-0.5, 0.0, 0.5), strict=True):
        for s in starts:
            sol = integrate(hopf_normal_form, list(s), (0, 40), args=(mu,),
                            t_eval=np.linspace(0, 40, 800), rtol=1e-9, atol=1e-11)
            ax.plot(sol.y[0], sol.y[1], lw=0.7)
        if mu > 0:
            th = np.linspace(0, 2 * np.pi, 200)
            ax.plot(np.sqrt(mu) * np.cos(th), np.sqrt(mu) * np.sin(th), "k--", lw=1.0,
                    label=r"$r=\sqrt{\mu}$")
            ax.legend(loc="upper right")
        ax.set(title=rf"$\mu={mu}$", xlabel=r"$x$", aspect="equal", xlim=(-1.5, 1.5),
               ylim=(-1.5, 1.5))
    axes[0].set_ylabel(r"$y$")
    paths.append(plotting.savefig(fig, "flows/hopf_portraits.png"))

    # Van der Pol, small mu: amplitude 2 (check within 2%).
    sol = integrate(van_der_pol, [0.5, 0.0], (0, 600), args=(0.1,),
                    t_eval=np.linspace(0, 600, 60_000))
    late = sol.t > 400
    amp = np.abs(sol.y[0][late]).max()
    print(f"Van der Pol mu=0.1: amplitude {amp:.4f} (expected about 2; {abs(amp / 2 - 1) * 100:.2f}% off)")
    assert abs(amp / 2 - 1) < 0.02
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for s in ((0.1, 0.0), (3.0, 0.0), (0.0, 3.0)):
        so = integrate(van_der_pol, list(s), (0, 150), args=(0.1,),
                       t_eval=np.linspace(0, 150, 6000))
        ax.plot(so.y[0], so.y[1], lw=0.7)
    ax.plot(sol.y[0][late], sol.y[1][late], "k", lw=1.2, label="late-time cycle")
    ax.set(xlabel=r"$x$", ylabel=r"$\dot x$", title=r"Van der Pol, $\mu=0.1$", aspect="equal")
    ax.legend()
    paths.append(plotting.savefig(fig, "flows/vdp_limit_cycle.png"))

    # Relaxation oscillations at mu = 10, and the period against the large-mu formula.
    mu = 10.0
    t = np.linspace(0, 120, 24_000)
    so = integrate(van_der_pol, [2.0, 0.0], (0, 120), args=(mu,), t_eval=t, rtol=1e-9, atol=1e-11)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    a1.plot(t, so.y[0])
    a1.set(xlabel=r"$t$", ylabel=r"$x$", title=rf"Van der Pol, $\mu={mu:g}$")
    a2.plot(so.y[0], so.y[1], lw=0.8)
    a2.set(xlabel=r"$x$", ylabel=r"$\dot x$")
    paths.append(plotting.savefig(fig, "flows/vdp_relaxation.png"))
    for m, te in ((10.0, 1500), (20.0, 1500), (40.0, 3000 if quick else 6000)):
        p = _period(m, te)
        lead = (3 - 2 * np.log(2)) * m
        print(f"Van der Pol mu={m:g}: period {p:.3f}, (3-2 ln 2) mu = {lead:.3f}, "
              f"{(p / lead - 1) * 100:.1f}% above")
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    plotting.use_headless()
    print(*run(a.quick), sep="\n")
