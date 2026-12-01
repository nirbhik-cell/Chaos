"""Measuring chaos from a single time series: Lorenz x(t) and the logistic map."""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from chaos import plotting
from chaos.delay import (
    average_mutual_information,
    embed,
    false_nearest_neighbours,
    first_minimum,
)
from chaos.diagnostics import (
    autocorrelation,
    power_spectrum,
    rosenstein_divergence,
    zero_one_test,
)
from chaos.dimension import correlation_sum, fit_dimension, local_slopes
from chaos.flows import integrate, lorenz, rossler
from chaos.lyapunov import map_exponent
from chaos.maps import logistic, logistic_derivative, orbit
from chaos.maps2d import henon_orbit

DT = 0.01
LAMBDA_BENETTIN = 0.9095  # Lorenz, experiments/13_lyapunov_flows.py
D2_LIT = 2.05  # literature value for Lorenz, comparison only
ROS_WINDOW = (0.3, 2.5)  # fit window (time units) chosen by inspecting the divergence curve


def run(quick: bool = False) -> list:
    plotting.apply_style()
    paths = []
    t_end = 420.0 if quick else 2020.0
    t = np.arange(0, t_end, DT)
    sol = integrate(lorenz, [1, 1, 1], (0, t_end), t_eval=t)
    skip = 2000
    xyz = sol.y[:, skip:]
    x = xyz[0]
    print(f"Lorenz x(t): {x.size} samples, dt = {DT}")

    # Autocorrelation and spectrum, against a periodic signal (Rossler limit cycle, c = 2.5).
    ros = integrate(rossler, [1, 1, 1], (0, t_end), t_eval=t, args=(0.2, 0.2, 2.5))
    xr = ros.y[0][skip:]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    lag = np.arange(0, 600) * DT
    a1.plot(lag, autocorrelation(x, 599), label="Lorenz $x(t)$")
    a1.plot(lag, autocorrelation(xr, 599), label=r"Rössler, $c=2.5$ (periodic)")
    a1.set(xlabel=r"lag $t$", ylabel="autocorrelation")
    a1.legend()
    for sig, lab in ((x, "Lorenz $x(t)$"), (xr, r"Rössler, $c=2.5$")):
        f, p = power_spectrum(sig, DT)
        a2.semilogy(f[(f > 0) & (f < 5)], p[(f > 0) & (f < 5)], lw=0.6, label=lab)
    a2.set(xlabel="frequency", ylabel="power")
    a2.legend()
    paths.append(plotting.savefig(fig, "data/autocorr_spectrum.png"))

    # Delay: first minimum of the average mutual information.
    ami = average_mutual_information(x, 100)
    tau = first_minimum(ami)
    print(f"first minimum of I(tau) at lag {tau} samples (tau = {tau * DT:.2f} time units)")

    # Reconstruction beside the true attractor.
    y = embed(x, 3, tau)
    fig = plt.figure(figsize=(12, 5.5))
    a1 = fig.add_subplot(1, 2, 1, projection="3d")
    a1.plot(*xyz[:, :6000], lw=0.3)
    a1.set(xlabel="$x$", ylabel="$y$", zlabel="$z$", title="true attractor $(x,y,z)$")
    a2 = fig.add_subplot(1, 2, 2, projection="3d")
    a2.plot(y[:6000, 0], y[:6000, 1], y[:6000, 2], lw=0.3, color=plotting.COLORS[1])
    a2.set(xlabel=r"$x(t)$", ylabel=rf"$x(t+{tau * DT:.2f})$", zlabel=rf"$x(t+{2 * tau * DT:.2f})$",
           title=r"delay reconstruction from $x(t)$ only")
    for ax in (a1, a2):
        ax.view_init(elev=25, azim=-60)
    paths.append(plotting.savefig(fig, "data/lorenz_embedding.png"))

    # False nearest neighbours.
    dims = list(range(1, 8))
    fnn = false_nearest_neighbours(x, tau, dims, n_points=2000 if quick else 5000)
    print("false nearest neighbours:", dict(zip(dims, np.round(fnn, 3).tolist(), strict=True)))
    fig, ax = plt.subplots()
    ax.plot(dims, 100 * fnn, "o-")
    ax.set(xlabel="embedding dimension $d$", ylabel="false nearest neighbours (%)")
    paths.append(plotting.savefig(fig, "data/fnn_vs_dimension.png"))

    # Correlation dimension (embedding dimension 3, every 20th point to avoid close-in-time pairs).
    pts = y[::20]
    size = pts.std(axis=0).mean()
    sc = np.logspace(np.log10(0.01 * size), np.log10(1.0 * size), 25)
    c = correlation_sum(pts, sc)
    sl = local_slopes(sc, c, 5)
    lo, hi = 0.015 * size, 0.07 * size
    d2 = fit_dimension(sc, c, lo, hi)
    print(f"Lorenz correlation dimension (fit {lo / size:.3f} to {hi / size:.3f} of the data scale): "
          f"{d2:.3f} (literature {D2_LIT})")
    assert abs(d2 - D2_LIT) < (0.25 if quick else 0.15)
    h = henon_orbit(20_000 if quick else 60_000)[::2]
    sch = np.logspace(-3, 0, 25)
    ch = correlation_sum(h, sch)
    d2h = fit_dimension(sch, ch, 0.004, 0.03)
    print(f"Henon correlation dimension (fit 0.004 to 0.03): {d2h:.3f} (literature value about 1.2)")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    a1.loglog(sc / size, c, "o-", ms=3, label="Lorenz")
    a1.loglog(sch, ch, "s-", ms=3, label="Hénon")
    a1.set(xlabel=r"$\ell$ (Lorenz: in units of the data scale)", ylabel=r"$C(\ell)$")
    a1.legend()
    a2.semilogx(sc / size, sl, "o-", ms=3, label="Lorenz")
    a2.axhline(D2_LIT, color="k", ls=":", lw=0.8, label=f"literature {D2_LIT}")
    a2.axvspan(lo / size, hi / size, color="0.9")
    a2.set(xlabel=r"$\ell$ (units of the data scale)",
           ylabel=r"local slope of $\ln C$ against $\ln\ell$", ylim=(1, 3))
    a2.xaxis.set_minor_formatter(plt.NullFormatter())
    a2.legend()
    paths.append(plotting.savefig(fig, "data/correlation_dimension.png"))

    # Largest Lyapunov exponent from data (Rosenstein-style).
    steps = 400 if quick else 500
    div = rosenstein_divergence(y, steps, theiler=200, n_ref=1500 if quick else 3000)
    kt = np.arange(div.size) * DT
    m = (kt >= ROS_WINDOW[0]) & (kt <= ROS_WINDOW[1])
    slope, icpt = np.polyfit(kt[m], div[m], 1)
    spread = [np.polyfit(kt[(kt >= a) & (kt <= b)], div[(kt >= a) & (kt <= b)], 1)[0]
              for a, b in ((0.2, 2.0), (0.3, 2.5), (0.5, 3.0))]
    print(f"Rosenstein: slope {slope:.3f} over {ROS_WINDOW}; other windows {np.round(spread, 3)}; "
          f"Benettin {LAMBDA_BENETTIN} ({abs(slope / LAMBDA_BENETTIN - 1) * 100:.1f}% off)")
    assert abs(slope / LAMBDA_BENETTIN - 1) < 0.20
    fig, ax = plt.subplots()
    ax.plot(kt, div, lw=0.9)
    ax.plot(kt[m], icpt + slope * kt[m], "--", label=rf"fit: slope ${slope:.3f}$")
    ax.set(xlabel=r"$t$", ylabel=r"$\langle\ln\|\Delta y(t)\|\rangle$")
    ax.legend()
    paths.append(plotting.savefig(fig, "data/rosenstein_divergence.png"))

    # 0-1 test on logistic-map series.
    n_pts = 2000
    rs = np.linspace(3.5, 4.0, 60 if quick else 200)
    ks = []
    for r in rs:
        s = orbit(logistic, 0.3, 3000 + n_pts, r=r)[3000:]
        ks.append(zero_one_test(s))
    ks = np.array(ks)
    lam = map_exponent(logistic, logistic_derivative, rs, 1000, 20_000)
    agree = np.mean((ks > 0.5) == (lam > 0.0))
    k35 = zero_one_test(orbit(logistic, 0.3, 3000 + n_pts, r=3.5)[3000:])
    k39 = zero_one_test(orbit(logistic, 0.3, 3000 + n_pts, r=3.9)[3000:])
    print(f"0-1 test: K(r=3.5) = {k35:.3f}, K(r=3.9) = {k39:.3f}; on {rs.size} values of r in "
          f"[3.5, 4], K > 0.5 agrees with lambda > 0 at {agree * 100:.1f}%")
    assert k35 < 0.1 and k39 > 0.9
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(rs, ks, ".", ms=4, label=r"$K$ (0-1 test, $N=2000$)")
    ax.plot(rs, (lam > 0).astype(float), "-", lw=0.6, color="0.6", label=r"$\lambda>0$")
    ax.set(xlabel=r"$r$", ylabel=r"$K$")
    ax.legend()
    paths.append(plotting.savefig(fig, "data/zero_one_test.png"))
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    plotting.use_headless()
    print(*run(a.quick), sep="\n")
