"""Arnold's cat map: scrambling of a synthetic pattern and the period Pi(N)."""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from chaos import plotting
from chaos.maps2d import cat_period, cat_step, test_pattern

N_IMG = 101


def run(quick: bool = False) -> list:
    plotting.apply_style()
    paths = []
    period = cat_period(N_IMG)
    shown = [0, 1, 2, 3, 5, 10, period // 2, period]
    img = test_pattern(N_IMG)
    frames = {0: img}
    for k in range(1, period + 1):
        img = cat_step(img)
        if k in shown:
            frames[k] = img
    assert np.array_equal(frames[period], frames[0])
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.3))
    for ax, k in zip(axes.flat, shown, strict=True):
        ax.imshow(frames[k].T, origin="lower", cmap="Greys", interpolation="nearest")
        ax.set_title(rf"$n={k}$")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    fig.suptitle(rf"Cat map on a synthetic $N={N_IMG}$ pattern, period $\Pi={period}$")
    paths.append(plotting.savefig(fig, "maps2d/cat_scramble_sequence.png"))

    ns = np.arange(2, 201)
    pi = np.array([cat_period(int(n)) for n in ns])
    assert np.all(pi <= 3 * ns)
    fig, ax = plt.subplots()
    ax.plot(ns, pi, ".", ms=4, label=r"$\Pi(N)$")
    ax.plot(ns, 3 * ns, "--", lw=0.8, label=r"$3N$")
    ax.set(xlabel=r"$N$", ylabel=r"$\Pi(N)$")
    ax.legend()
    paths.append(plotting.savefig(fig, "maps2d/cat_period_vs_N.png"))
    print(f"max Pi(N)/N for N=2..200: {np.max(pi / ns):.2f}")
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    plotting.use_headless()
    print(*run(a.quick), sep="\n")
