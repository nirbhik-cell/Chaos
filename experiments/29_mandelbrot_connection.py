"""Mandelbrot set with the logistic bifurcation diagram beneath it on the same c axis."""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from chaos import plotting
from chaos.bifurcation import logistic_diagram
from chaos.complexmaps import c_of_r, escape_time, z_of_x

MARKS = {  # r -> label, with c(r) = r/2 - r^2/4
    1.0: "$r=1$",
    3.0: "$r=3$",
    1 + np.sqrt(6): r"$r=1+\sqrt{6}$",
    1 + np.sqrt(8): r"$r=1+\sqrt{8}$",
    4.0: "$r=4$",
}
RE_LIM = (-2.1, 0.5)


def run(quick: bool = False) -> list:
    plotting.apply_style()
    w, h = (800, 500) if quick else (1600, 1000)
    t = escape_time(RE_LIM, (-1.0, 1.0), w, h, 300 if quick else 600)
    print(f"Mandelbrot image {w}x{h}, set fraction {np.mean(t == t.max()):.3f}")

    r = np.linspace(1.0, 4.0, 3000 if quick else 12_000)
    d = logistic_diagram(r, 1000 if quick else 3000, 150 if quick else 400)
    c = c_of_r(r)
    z = z_of_x(d, r)

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 9), sharex=True,
                                 gridspec_kw={"height_ratios": [1, 1], "hspace": 0.04})
    a1.imshow(np.log1p(t), extent=(*RE_LIM, -1.0, 1.0), cmap="magma_r", aspect="auto")
    a1.set(ylabel=r"$\mathrm{Im}\,c$")
    a1.grid(False)
    a2.plot(np.tile(c, d.shape[0]), z.ravel(), ",k", alpha=0.25, rasterized=True)
    a2.set(xlabel=r"$c=\frac{r}{2}-\frac{r^2}{4}$", ylabel=r"$z=r(\frac{1}{2}-x)$",
           xlim=RE_LIM, ylim=(-1.2, 1.2))
    a2.grid(False)
    for rv, lab in MARKS.items():
        cv = float(c_of_r(rv))
        for ax in (a1, a2):
            ax.axvline(cv, color=plotting.COLORS[1], lw=0.6, ls=":")
        a2.text(cv, 1.05, lab, rotation=90, ha="right", va="bottom", fontsize=8)
        print(f"{lab}: c = {cv:.5f}")
    return [plotting.savefig(fig, "complex/mandelbrot_with_bifurcation.png")]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    plotting.use_headless()
    print(*run(a.quick), sep="\n")
