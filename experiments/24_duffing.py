"""Driven double-well (Duffing) oscillator: trajectories, Poincare section, scan in gamma."""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from chaos import plotting
from chaos.flows import duffing_energy, duffing_rhs, duffing_stroboscopic, integrate

DELTA, OMEGA = 0.3, 1.2


def _ranges(mask, grid):
    """Contiguous (start, end) ranges of ``grid`` where ``mask`` is true."""
    out, start = [], None
    for i, m in enumerate(list(mask) + [False]):
        if m and start is None:
            start = i
        elif not m and start is not None:
            out.append((grid[start], grid[i - 1]))
            start = None
    return out


def run(quick: bool = False) -> list:
    plotting.apply_style()
    paths = []

    # Undriven: check E-dot = -delta v^2 through the energy balance E(0) - E(T) = delta int v^2.
    t = np.linspace(0, 60, 60_001)
    sol = integrate(duffing_rhs, [0.1, 0.5], (0, 60), t_eval=t, args=(0.0, DELTA, OMEGA))
    e = duffing_energy(*sol.y)
    diss = DELTA * np.trapezoid(sol.y[1] ** 2, t)
    print(f"gamma = 0: E(0) - E(T) = {e[0] - e[-1]:.8f}, delta * integral v^2 = {diss:.8f}")
    assert abs((e[0] - e[-1]) - diss) < 1e-6

    # Bifurcation scan: stroboscopic x against gamma.
    gammas = np.linspace(0.2, 0.6, 100 if quick else 400)
    xs, _ = duffing_stroboscopic(gammas, n_discard=60 if quick else 100,
                                 n_keep=100 if quick else 200, delta=DELTA, omega=OMEGA,
                                 steps_per_period=200 if quick else 400)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(np.tile(gammas, xs.shape[0]), xs.ravel(), ",k", alpha=0.4, rasterized=True)
    ax.set(xlabel=r"$\gamma$", ylabel=r"$x(2\pi k/\omega)$", xlim=(0.2, 0.6))
    ax.grid(False)
    paths.append(plotting.savefig(fig, "flows/duffing_bifurcation.png"))

    distinct = np.array([np.unique(np.round(xs[:, j], 5)).size for j in range(gammas.size)])
    aperiodic = distinct > 16
    rng = _ranges(aperiodic, gammas)
    rng = [(float(a), float(b)) for a, b in rng]
    print(f"{aperiodic.sum()} of {gammas.size} values of gamma have more than 16 distinct "
          f"stroboscopic values; ranges: {[(round(a, 3), round(b, 3)) for a, b in rng]}")
    widest = max(rng, key=lambda ab: ab[1] - ab[0])
    g_ch = float(0.5 * (widest[0] + widest[1]))
    print(f"widest aperiodic range: [{widest[0]:.3f}, {widest[1]:.3f}]; section taken at its "
          f"centre, gamma = {g_ch:.4f}")

    # Trajectories: damped (gamma = 0) and driven at the selected gamma.
    t = np.linspace(0, 120, 6001)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    s0 = integrate(duffing_rhs, [0.1, 0.5], (0, 120), t_eval=t, args=(0.0, DELTA, OMEGA))
    a1.plot(t, s0.y[0])
    a1.set(ylabel=r"$x$", title=r"$\gamma=0$: damped, settles in one well")
    s1 = integrate(duffing_rhs, [0.1, 0.5], (0, 120), t_eval=t, args=(g_ch, DELTA, OMEGA))
    a2.plot(t, s1.y[0])
    a2.set(xlabel=r"$t$", ylabel=r"$x$", title=rf"$\gamma={g_ch:.3f}$")
    paths.append(plotting.savefig(fig, "flows/duffing_trajectory.png"))

    # Poincare section (stroboscopic) at the selected gamma.
    n_keep = 2000 if quick else 8000
    xs1, vs1 = duffing_stroboscopic([g_ch], n_discard=100, n_keep=n_keep, delta=DELTA,
                                    omega=OMEGA, steps_per_period=200 if quick else 400)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(xs1[:, 0], vs1[:, 0], ".", ms=1.5, color="k")
    ax.set(xlabel=r"$x$", ylabel=r"$\dot x$",
           title=rf"stroboscopic section, $\gamma={g_ch:.3f}$, {n_keep} points")
    paths.append(plotting.savefig(fig, "flows/duffing_poincare.png"))
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    plotting.use_headless()
    print(*run(a.quick), sep="\n")
