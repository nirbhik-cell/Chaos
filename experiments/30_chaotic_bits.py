"""Educational comparison of chaotic-map bit streams with random ones.

This is not a statement that chaotic maps in floating point make good random number generators.
"""

import argparse
import os
import random

import matplotlib.pyplot as plt
import numpy as np

from chaos import plotting
from chaos.rng import logistic_bits, run_tests, serial_correlation, tent_bits

SEED = 1
ALPHA = 1e-3


def _float32_cycle(x0: float, r: float = 4.0, limit: int = 2_000_000):
    """Pre-period and period of the float32 logistic orbit (Brent's cycle detection)."""
    f32 = np.float32
    rr = f32(r)

    def step(x):
        return rr * x * (f32(1.0) - x)

    power = lam = 1
    tortoise, hare = f32(x0), step(f32(x0))
    while tortoise != hare:
        if power == lam:
            tortoise, power, lam = hare, power * 2, 0
        hare = step(hare)
        lam += 1
        if lam > limit:
            return None
    mu = 0
    tortoise = hare = f32(x0)
    for _ in range(lam):
        hare = step(hare)
    while tortoise != hare:
        tortoise, hare = step(tortoise), step(hare)
        mu += 1
    return mu, lam


def run(quick: bool = False) -> list:
    plotting.apply_style()
    n = 100_000 if quick else 1_000_000
    x0 = float(np.random.default_rng(SEED).random())
    rnd = random.Random(SEED)
    streams = {
        "logistic r=4": logistic_bits(x0, n),
        "tent mu=2": tent_bits(x0, n, 2.0),
        "tent mu=1.99": tent_bits(x0, n, 1.99),
        "random.Random(1)": np.array([rnd.getrandbits(1) for _ in range(n)], dtype=np.uint8),
        "os.urandom": np.unpackbits(np.frombuffer(os.urandom(n // 8), dtype=np.uint8)),
    }
    streams["tent mu=2"] = streams["tent mu=2"]
    results = {k: run_tests(v) for k, v in streams.items()}
    cols = ["monobit", "runs", "serial_min", "blocks_chi2"]
    rows, colours = [], []
    for name, res in results.items():
        rows.append([name, *[f"{res[c]:.3g}" for c in cols], str(res["serial_worst_lag"])])
        colours.append(["white"] + ["#f4b6b6" if res[c] < ALPHA else "#c8e6c8" for c in cols]
                       + ["white"])
        verdict = "all pass" if all(res[c] >= ALPHA for c in cols) else "FAIL: " + ", ".join(
            c for c in cols if res[c] < ALPHA)
        print(f"{name:18s} monobit {res['monobit']:.3g}  runs {res['runs']:.3g}  "
              f"serial(min over lags 1-10) {res['serial_min']:.3g} at lag {res['serial_worst_lag']}  "
              f"chi2 {res['blocks_chi2']:.3g}  -> {verdict}")
    fig, ax = plt.subplots(figsize=(11, 3.2))
    ax.axis("off")
    tbl = ax.table(cellText=rows, cellColours=colours, loc="center",
                   colLabels=["stream", "monobit p", "runs p", "serial p (min, lags 1-10)",
                              "8-bit chi2 p", "worst lag"])
    tbl.scale(1, 1.6)
    ax.set_title(f"p-values, {n} bits each; red: p < {ALPHA}. os.urandom changes on every run.",
                 fontsize=10)
    paths = [plotting.savefig(fig, "rng/test_results_table.png")]

    lags = np.arange(1, 51)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for name, bits in streams.items():
        if bits.std() == 0 or bits[: n // 2].std() == 0:
            continue
        ax.plot(lags, [serial_correlation(bits, int(k)) for k in lags], ".-", ms=3, lw=0.5,
                label=name)
    band = 3.3 / np.sqrt(n)
    ax.axhspan(-band, band, color="0.9", label=r"$\pm3.3/\sqrt{n}$")
    ax.set(xlabel="lag", ylabel="serial correlation of the bit stream")
    ax.legend(fontsize=8)
    paths.append(plotting.savefig(fig, "rng/autocorrelation.png"))

    # Failure modes. (1) tent mu = 2 collapses to all zeros; (2) finite precision forces a cycle.
    z = streams["tent mu=2"]
    ones = np.flatnonzero(z)
    if ones.size == 0:
        print(f"tent mu=2: all {n} bits are zero (the orbit had already collapsed to 0 during the "
              f"1000 discarded iterations)")
    else:
        print(f"tent mu=2: the last 1 is at position {int(ones[-1])}; the remaining "
              f"{n - 1 - int(ones[-1])} bits are zero (collapse)")
    cyc = _float32_cycle(0.3)
    print(f"float32 logistic r=4 from x0=0.3: (pre-period, period) = {cyc}")
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    plotting.use_headless()
    print(*run(a.quick), sep="\n")
