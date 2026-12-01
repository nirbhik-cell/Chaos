"""OGY-type parametric control of the unstable fixed point of the logistic map at r0 = 3.9."""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from chaos import plotting
from chaos.control import ogy_run

R0, ETA, DR_MAX = 3.9, 0.02, 0.1
SEED = 1


def run(quick: bool = False) -> list:
    plotting.apply_style()
    paths = []
    xs = 1.0 - 1.0 / R0
    n_starts = 200 if quick else 1000
    x0 = np.random.default_rng(SEED).random(n_starts)
    xh, dr, cap = ogy_run(x0, R0, ETA, DR_MAX, 5000)
    assert np.all(cap >= 0), "some starts were not captured"
    assert np.abs(dr).max() <= DR_MAX + 1e-15
    for j in range(n_starts):
        assert np.abs(xh[cap[j]:, j] - xs).max() < 1e-8
    print(f"captured {n_starts}/{n_starts}; capture time mean {cap.mean():.1f}, "
          f"median {np.median(cap):.0f}, max {cap.max()}; max |dr| = {np.abs(dr).max():.3f}")

    j = int(np.argsort(cap)[len(cap) // 2])  # a start with the median capture time
    n_show = int(cap[j]) + 40
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    a1.plot(xh[:n_show, j], "o-", ms=3, lw=0.7)
    a1.axhline(xs, color="k", ls=":", lw=0.8)
    a1.axvline(cap[j], color=plotting.COLORS[1], ls="--", lw=0.8)
    a1.set(ylabel=r"$x_n$",
           title=rf"OGY control, $r_0={R0}$, $\eta={ETA}$, $x_0={x0[j]:.4f}$ (seed {SEED})")
    a2.plot(dr[:n_show, j], ".-", ms=3, lw=0.7)
    a2.set(xlabel=r"$n$", ylabel=r"$\delta r_n$")
    paths.append(plotting.savefig(fig, "control/ogy_timeseries.png"))

    etas = (0.01, 0.02, 0.04)
    means = []
    for e in etas:
        c = ogy_run(x0, R0, e, DR_MAX, 20_000)[2]
        means.append(c[c >= 0].mean())
        print(f"eta = {e}: mean capture time {means[-1]:.1f} ({(c >= 0).mean() * 100:.0f}% captured)")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
    a1.hist(cap, bins=40)
    a1.set(xlabel="capture time (steps)", ylabel="count",
           title=rf"$\eta={ETA}$, {n_starts} starts")
    a2.loglog(etas, means, "o-")
    a2.loglog(etas, means[0] * (np.array(etas) / etas[0]) ** -1, "k:", label=r"$\propto1/\eta$")
    a2.set(xlabel=r"$\eta$", ylabel="mean capture time")
    a2.legend()
    paths.append(plotting.savefig(fig, "control/ogy_capture_time_hist.png"))
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    plotting.use_headless()
    print(*run(a.quick), sep="\n")
