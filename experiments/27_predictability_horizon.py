"""Lorenz predictability horizon: ensemble spread and T_pred against ln(1/delta_0)."""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from chaos import plotting
from chaos.escape import lorenz_batch_rk4

DELTAS = (1e-3, 1e-6, 1e-9, 1e-12)
FRACTION = 0.5  # horizon: RMS spread reaches this fraction of the attractor size
LAMBDA_BENETTIN = 0.9095  # from experiments/13_lyapunov_flows.py (T = 2000)
SEED = 1


def run(quick: bool = False) -> list:
    plotting.apply_style()
    rng = np.random.default_rng(SEED)
    dt = 0.01 if quick else 0.005
    n_members = 200 if quick else 1000

    # Base point on the attractor and attractor size Delta (RMS distance from the mean).
    _, traj = lorenz_batch_rk4(np.array([[1.0], [1.0], [1.0]]), 100.0 + (200.0 if quick else 600.0),
                               dt, 4000)
    pts = traj[200:, :, 0]
    big_delta = float(np.sqrt(np.mean(np.sum((pts - pts.mean(axis=0)) ** 2, axis=1))))
    base = traj[200, :, 0]
    print(f"attractor size Delta = {big_delta:.3f}; threshold {FRACTION} Delta = "
          f"{FRACTION * big_delta:.3f}")

    t_end = 50.0
    states = []
    for d0 in DELTAS:
        v = rng.normal(size=(3, n_members))
        v /= np.linalg.norm(v, axis=0)
        v *= d0 * rng.random(n_members) ** (1 / 3)  # uniform in a ball of radius d0
        states.append(base[:, None] + v)
    s0 = np.concatenate(states, axis=1)
    t, saved = lorenz_batch_rk4(s0, t_end, dt, 500)
    spreads = []
    fig, ax = plt.subplots()
    t_pred = []
    for i, d0 in enumerate(DELTAS):
        sl = saved[:, :, i * n_members:(i + 1) * n_members]
        dev = sl - sl.mean(axis=2, keepdims=True)
        rms = np.sqrt(np.mean(np.sum(dev**2, axis=1), axis=1))
        spreads.append(rms)
        ax.semilogy(t, rms, label=rf"$\delta_0=10^{{{int(np.log10(d0))}}}$")
        hit = np.flatnonzero(rms > FRACTION * big_delta)
        t_pred.append(t[hit[0]] if hit.size else np.nan)
    ax.axhline(FRACTION * big_delta, color="k", ls=":", lw=0.8)
    ax.set(xlabel=r"$t$", ylabel="RMS spread of the ensemble")
    ax.legend()
    paths = [plotting.savefig(fig, "flows/ensemble_spread.png")]

    x = np.log(1.0 / np.array(DELTAS))
    y = np.array(t_pred)
    slope, icpt = np.polyfit(x, y, 1)
    print("T_pred:", np.round(y, 2), " ln(1/delta_0):", np.round(x, 2))
    print(f"fitted slope {slope:.3f}; 1/lambda_1 = {1 / LAMBDA_BENETTIN:.3f} "
          f"({abs(slope * LAMBDA_BENETTIN - 1) * 100:.1f}% off)")
    print(f"extra horizon for 10^6 smaller error: {slope * np.log(1e6):.2f} time units "
          f"(13.8 / lambda_1 = {np.log(1e6) / LAMBDA_BENETTIN:.2f})")
    assert abs(slope * LAMBDA_BENETTIN - 1) < 0.20
    fig, ax = plt.subplots()
    ax.plot(x, y, "o")
    ax.plot(x, icpt + slope * x, "--", label=rf"fit: slope ${slope:.3f}$")
    ax.plot(x, icpt + x / LAMBDA_BENETTIN, ":", label=r"slope $1/\lambda_1$")
    ax.set(xlabel=r"$\ln(1/\delta_0)$", ylabel=r"$T_{\rm pred}$")
    ax.legend()
    paths.append(plotting.savefig(fig, "flows/predictability_vs_log_error.png"))
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    plotting.use_headless()
    print(*run(a.quick), sep="\n")
