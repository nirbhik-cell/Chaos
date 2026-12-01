"""Double-well potential and the normal-form bifurcations of 1-D flows."""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from chaos import plotting
from chaos.flows import double_well_potential, integrate, pitchfork_sub


def _branch(ax, r, x, fprime, color="k"):
    """Draw a branch solid where stable (f' < 0) and dashed where unstable."""
    stable = fprime < 0
    ax.plot(np.where(stable, r, np.nan), x, "-", color=color)
    ax.plot(np.where(~stable, r, np.nan), x, "--", color=color)


def _finish(ax, title, name):
    ax.set(xlabel=r"$r$", ylabel=r"$x^*$", title=title)
    ax.axhline(0, color="k", lw=0.3)
    return plotting.savefig(ax.figure, f"flows/{name}.png")


KICK = 1e-4  # small positive kick before each relaxation, so the origin can lose stability


def _sweep(rhs_sub, rs, x_start, T=200.0):
    """Quasi-static sweep: kick, then relax for time ``T`` at each r from the previous state.

    Near the bifurcation the relaxation time is long, so the observed jump is delayed past
    r = 0 by roughly ln(1/KICK)/T. The measured jump location is printed, not assumed.
    """
    x, out = x_start, []
    # why the kick? x = 0 is an exact fixed point, without it the sweep never leaves the origin
    for r in rs:
        sol = integrate(rhs_sub, [x + KICK], (0, T), args=(r,), rtol=1e-8, atol=1e-12)
        x = sol.y[0, -1]
        out.append(x)
    return np.array(out)


def run(quick: bool = False) -> list:
    plotting.apply_style()
    paths = []

    x = np.linspace(-1.8, 1.8, 400)
    fig, ax = plt.subplots()
    ax.plot(x, double_well_potential(x))
    ax.plot([-1, 1], [-0.25, -0.25], "o", color=plotting.COLORS[1])
    ax.set(xlabel=r"$x$", ylabel=r"$V(x)$", title=r"$V=-\frac{1}{2}x^2+\frac{1}{4}x^4$")
    paths.append(plotting.savefig(fig, "flows/double_well.png"))

    r = np.linspace(-1, 1, 400)
    fig, ax = plt.subplots()  # saddle-node, xdot = r + x^2: x* = +-sqrt(-r), r <= 0
    rr = np.linspace(-1, 0, 300)
    for s in (+1, -1):
        xs = s * np.sqrt(-rr)
        _branch(ax, rr, xs, 2 * xs)
    paths.append(_finish(ax, r"Saddle-node, $\dot x=r+x^2$", "saddle_node"))

    fig, ax = plt.subplots()  # transcritical, xdot = r x - x^2: x* = 0, r
    _branch(ax, r, np.zeros_like(r), r)
    _branch(ax, r, r, -r)
    paths.append(_finish(ax, r"Transcritical, $\dot x=rx-x^2$", "transcritical"))

    fig, ax = plt.subplots()  # supercritical pitchfork, f' = r - 3x^2
    _branch(ax, r, np.zeros_like(r), r)
    rp = np.linspace(0, 1, 300)
    for s in (+1, -1):
        xs = s * np.sqrt(rp)
        _branch(ax, rp, xs, rp - 3 * xs**2)
    paths.append(_finish(ax, r"Supercritical pitchfork, $\dot x=rx-x^3$", "pitchfork_super"))

    # Subcritical with x^5: x* = 0 and x^2 = (1 +- sqrt(1 + 4r)) / 2, f' = r + 3x^2 - 5x^4.
    fig, ax = plt.subplots()
    rs = np.linspace(-0.25, 0.5, 400)
    _branch(ax, np.linspace(-0.6, 0.5, 400), np.zeros(400), np.linspace(-0.6, 0.5, 400))
    for sign in (+1, -1):
        x2 = (1 + sign * np.sqrt(1 + 4 * rs)) / 2
        for s in (+1, -1):
            xs = s * np.sqrt(x2)
            _branch(ax, rs, xs, rs + 3 * xs**2 - 5 * xs**4)
    n = 25 if quick else 120
    up = np.linspace(-0.5, 0.5, n)
    down = up[::-1]
    x_up = _sweep(pitchfork_sub, up, 0.01)
    x_down = _sweep(pitchfork_sub, down, x_up[-1])
    ax.plot(up, x_up, "o", ms=3, color=plotting.COLORS[0], label=r"$r$ increasing")
    ax.plot(down, x_down, "s", ms=3, color=plotting.COLORS[1], label=r"$r$ decreasing")
    ax.axvline(-0.25, color="k", ls=":", lw=0.8)
    ax.legend(loc="upper left")
    ax.set_ylim(-1.5, 1.5)
    paths.append(_finish(ax, r"Subcritical, $\dot x=rx+x^3-x^5$, $r_s=-\frac{1}{4}$",
                         "pitchfork_sub_hysteresis"))

    # Check: swept states sit on the analytic fixed-point branches.
    def on_branch(rv, xv):
        x2 = (1 + np.sqrt(1 + 4 * rv)) / 2 if rv > -0.25 else np.nan
        return abs(xv) < 2 * KICK or abs(xv * xv - x2) < 1e-3
    # Points near the two bifurcations relax too slowly to sit on a branch after the time T:
    # just after r = 0 on the way up (the origin is only weakly unstable) and within 0.02 of
    # the saddle-node r_s = -1/4 (where the stable and unstable branches merge).
    # why skip these? the relaxation time blows up at a bifurcation, T = 200 is not enough there
    def skip(rv, upward):
        return (upward and 0 < rv < 0.15) or abs(rv + 0.25) < 0.02
    bad = [(a, b) for a, b in zip(up, x_up, strict=True) if not skip(a, True) and not on_branch(a, b)]
    bad += [(a, b) for a, b in zip(down, x_down, strict=True)
            if not skip(a, False) and not on_branch(a, b)]
    assert not bad, bad[:3]
    jump_up = up[np.argmax(np.abs(x_up) > 0.5)]
    jump_down = down[np.argmax(np.abs(x_down) < 0.5)]
    print(f"upward jump near r={jump_up:.3f} (expected 0), downward near r={jump_down:.3f} "
          f"(expected -0.25)")
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    plotting.use_headless()
    print(*run(a.quick), sep="\n")
