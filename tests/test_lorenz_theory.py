import numpy as np
import pytest
import sympy as sp

from chaos.lyapunov import lorenz_jacobian

sigma, beta, rho, lam = sp.symbols("sigma beta rho lambda", positive=True)


def _jac_at_c_plus():
    xs = sp.sqrt(beta * (rho - 1))
    return sp.Matrix([[-sigma, sigma, 0], [1, -1, -xs], [xs, xs, -beta]])


def test_fixed_points_solve_lorenz():
    x = sp.sqrt(beta * (rho - 1))
    f = [sigma * (x - x), x * (rho - (rho - 1)) - x, x * x - beta * (rho - 1)]
    assert [sp.simplify(e) for e in f] == [0, 0, 0]


def test_characteristic_polynomial_at_c_pm():
    poly = sp.expand((lam * sp.eye(3) - _jac_at_c_plus()).det())
    target = lam**3 + (sigma + beta + 1) * lam**2 + beta * (sigma + rho) * lam \
        + 2 * sigma * beta * (rho - 1)
    assert sp.simplify(poly - sp.expand(target)) == 0


def test_hopf_value():
    rho_h = sigma * (sigma + beta + 3) / (sigma - beta - 1)
    # Cubic l^3 + a l^2 + b l + c has a pure-imaginary pair iff a b = c.
    a, b, c = sigma + beta + 1, beta * (sigma + rho), 2 * sigma * beta * (rho - 1)
    assert sp.simplify((a * b - c).subs(rho, rho_h)) == 0
    assert float(rho_h.subs({sigma: 10, beta: sp.Rational(8, 3)})) == pytest.approx(24.7368, abs=1e-4)


def test_eigenvalues_pure_imaginary_pair_at_hopf():
    s, b = 10.0, 8.0 / 3.0
    r_h = s * (s + b + 3) / (s - b - 1)
    x = np.sqrt(b * (r_h - 1))
    ev = np.linalg.eigvals(lorenz_jacobian([x, x, r_h - 1], s, b, r_h))
    pair = ev[np.argsort(np.abs(ev.real))][:2]
    assert np.allclose(pair.real, 0, atol=1e-9)
    assert np.allclose(np.abs(pair.imag), np.sqrt(b * (s + r_h)))
    assert ev.real.min() == pytest.approx(-(s + b + 1))


def test_saddle_node_normal_form_rescaling():
    # xdot = (r - 1) - x^2/2 with x = 2 u, r - 1 = 2 r' gives udot = r' - u^2.
    u, rp = sp.symbols("u rp")
    xdot = (2 * rp) - (2 * u) ** 2 / 2
    assert sp.simplify(xdot / 2 - (rp - u**2)) == 0
