import numpy as np
import pytest
import sympy as sp

from chaos.flows import (
    blow_up_time,
    integrate,
    logistic_exact,
    logistic_rhs,
    lorenz,
    pitchfork_sub,
)
from chaos.numerics import convergence_orders


def _f(t, N):
    return logistic_rhs(t, N, r=1.0, K=5.0)


def test_rk4_euler_midpoint_orders():
    exact = float(logistic_exact(2.0, 0.5, 1.0, 5.0))
    res = convergence_orders(_f, exact, 0.5, 2.0, range(3, 9))
    assert res["euler"]["order"] == pytest.approx(1.0, abs=0.2)
    assert res["midpoint"]["order"] == pytest.approx(2.0, abs=0.2)
    assert 3.8 <= res["rk4"]["order"] <= 4.2


def test_solve_ivp_matches_closed_form():
    sol = integrate(logistic_rhs, [0.1], (0, 6), t_eval=np.linspace(0, 6, 50), args=(1.0, 5.0))
    assert np.max(np.abs(sol.y[0] - logistic_exact(sol.t, 0.1, 1.0, 5.0))) < 1e-8


def test_blow_up_time_sympy():
    t = sp.symbols("t")
    r, K, N0 = sp.Rational(-1), sp.Integer(5), sp.Integer(10)
    sol = K / (1 + (K / N0 - 1) * sp.exp(-r * t))
    ts = sp.solve(sp.Eq(1 + (K / N0 - 1) * sp.exp(-r * t), 0), t)[0]
    assert float(ts) == pytest.approx(blow_up_time(10, -1, 5))
    assert sol.subs(t, 0) == N0


def test_subcritical_saddle_node_value():
    x, r = sp.symbols("x r", real=True)
    f = r * x + x**3 - x**5
    sols = sp.solve([sp.diff(f, x) / 1, f / x], [x, r], dict=True)
    # f/x = r + x^2 - x^4 = 0 and f' = r + 3x^2 - 5x^4 = 0
    vals = {(sp.simplify(s[x] ** 2), sp.simplify(s[r])) for s in sols}
    assert (sp.Rational(1, 2), sp.Rational(-1, 4)) in vals
    assert pitchfork_sub(0, 0.0, -0.25) == 0.0


def test_lorenz_divergence_and_boundedness():
    sigma, beta = 10.0, 8 / 3
    x, y, z = sp.symbols("x y z")
    F = [sigma * (y - x), x * (28 - z) - y, x * y - beta * z]
    div = sum(sp.diff(F[i], v) for i, v in enumerate((x, y, z)))
    assert float(div) == pytest.approx(-(sigma + 1 + beta))
    sol = integrate(lorenz, [1, 1, 1], (0, 50), t_eval=np.linspace(0, 50, 2000))
    assert np.abs(sol.y).max() < 100


def test_rc_circuit_matches_exact_and_time_constant():
    from chaos.flows import rc_exact, rc_rhs

    r_ohm, c_f, v0 = 2.0, 0.5, 3.0
    t = np.linspace(0, 6, 200)
    sol = integrate(rc_rhs, [0.0], (0, 6), t_eval=t, args=(v0, r_ohm, c_f))
    assert np.max(np.abs(sol.y[0] - rc_exact(t, 0.0, v0, r_ohm, c_f))) < 1e-8
    # linearisation: f'(Q*) = -1/(RC), so the deviation decays by 1/e after t = RC = 1
    dev = rc_exact(np.array([0.0, r_ohm * c_f]), 0.0, v0, r_ohm, c_f) - c_f * v0
    assert dev[1] / dev[0] == pytest.approx(np.exp(-1.0))


def test_laser_threshold_is_transcritical_at_k_over_g():
    from chaos.flows import laser_rhs

    g, k, a = 2.0, 1.0, 0.5
    n0c = k / g
    for pump, expected in ((0.3, 0.0), (1.5, (g * 1.5 - k) / (a * g))):
        sol = integrate(laser_rhs, [0.2], (0, 200), t_eval=[200.0], args=(pump, g, k, a))
        assert sol.y[0, -1] == pytest.approx(expected, abs=1e-6)
    assert pump > n0c
