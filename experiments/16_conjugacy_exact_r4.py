"""Logistic map at r = 4: exact solution, float64 deviation, conjugacy to the tent map."""

import argparse

import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np

from chaos import plotting
from chaos.maps import logistic, orbit, tent
from chaos.precision import conjugacy_h, logistic_r4_exact, logistic_r4_iterated

SEED = 1
DPS = 220


def run(quick: bool = False) -> list:
    plotting.apply_style()
    paths = []
    mp.mp.dps = DPS
    theta0 = mp.mpf(float(np.random.default_rng(SEED).random())) * mp.pi / 2
    x0 = mp.sin(theta0) ** 2
    n = 100

    exact = logistic_r4_exact(theta0, n, DPS)
    hp = logistic_r4_iterated(x0, n, DPS)
    dev_hp = [abs(a - b) for a, b in zip(exact, hp, strict=True)]
    worst = max(dev_hp)
    print(f"max |closed form - {DPS}-digit iteration| over n <= {n}: {mp.nstr(worst, 3)}")
    assert worst < mp.mpf(10) ** -150

    xf = orbit(logistic, float(x0), n, r=4.0)
    dev_fl = np.array([float(abs(mp.mpf(float(a)) - b)) for a, b in zip(xf, exact, strict=True)])
    k = np.arange(n + 1)
    fig, ax = plt.subplots()
    ax.semilogy(k, np.maximum(dev_fl, 1e-20), "o-", ms=3, label="float64 iteration")
    ax.semilogy(k, np.maximum([float(d) for d in dev_hp], 1e-300), "s-", ms=3,
                label=f"{DPS}-digit iteration")
    ax.semilogy(k, 2.0 ** (k - 53), "--", color="k", lw=0.8, label=r"$2^{n-53}$")
    ax.set(xlabel=r"$n$", ylabel=r"$|x_n-\sin^2(2^n\theta_0)|$", ylim=(1e-260, 10))
    ax.legend()
    paths.append(plotting.savefig(fig, "maps/logistic_r4_exact_vs_float.png"))
    first_o1 = int(np.argmax(dev_fl > 0.1))
    print(f"float64 deviation exceeds 0.1 at n = {first_o1}")

    # Conjugacy x = h(y) = sin^2(pi y / 2): tent in y <-> logistic r = 4 in x.
    y = np.linspace(0, 1, 2001)
    resid = conjugacy_h(tent(y, 2.0)) - logistic(conjugacy_h(y), 4.0)
    print(f"max |h(tent(y)) - F_4(h(y))| = {np.max(np.abs(resid)):.2e}")
    y0 = float(np.random.default_rng(SEED + 1).random())
    nn = 40
    ty = orbit(tent, y0, nn, mu=2.0)
    lx = orbit(logistic, float(conjugacy_h(y0)), nn, r=4.0)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
    a1.plot(y, conjugacy_h(y))
    a1.set(xlabel=r"$y$", ylabel=r"$x=h(y)=\sin^2(\pi y/2)$")
    a2.plot(lx, "o", ms=5, mfc="none", label=r"logistic orbit $x_n$")
    a2.plot(conjugacy_h(ty), ".", ms=4, label=r"$h(y_n)$, $y_n$ from the tent map")
    a2.set(xlabel=r"$n$", ylabel=r"$x_n$")
    a2.legend()
    paths.append(plotting.savefig(fig, "maps/conjugacy_tent_logistic.png"))
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    plotting.use_headless()
    print(*run(a.quick), sep="\n")
