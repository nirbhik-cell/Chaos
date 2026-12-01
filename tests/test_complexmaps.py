import numpy as np
import pytest
import sympy as sp

from chaos.complexmaps import c_of_r, escape_time, z_of_x
from chaos.maps import logistic, orbit


def test_conjugacy_algebra_with_sympy():
    x, r = sp.symbols("x r")
    z = r * (sp.Rational(1, 2) - x)
    z_next = r * (sp.Rational(1, 2) - r * x * (1 - x))
    c = r / 2 - r**2 / 4
    assert sp.simplify(z_next - (z**2 + c)) == 0
    assert sp.simplify(x * (1 - x) - (sp.Rational(1, 4) - z**2 / r**2)) == 0


@pytest.mark.parametrize(
    "r, c",
    [(1.0, 0.25), (3.0, -0.75), (1 + np.sqrt(6), -1.25), (1 + np.sqrt(8), -1.75), (4.0, -2.0)],
)
def test_special_parameter_values(r, c):
    assert c_of_r(r) == pytest.approx(c, abs=1e-12)


def test_feigenbaum_point_maps_to_minus_1p4012():
    assert c_of_r(3.5699456) == pytest.approx(-1.4012, abs=1e-3)


def test_orbits_correspond_under_z_of_x():
    r = 3.7
    xs = orbit(logistic, 0.3, 30, r=r)
    zs = [z_of_x(xs[0], r)]
    for _ in range(30):
        zs.append(zs[-1] ** 2 + c_of_r(r))
    assert np.allclose(z_of_x(xs, r), zs, atol=1e-8)


def test_escape_time_inside_and_outside():
    t = escape_time((-2.0, 0.5), (-1.0, 1.0), 61, 41, 200)
    assert t.max() == 200  # points inside the set exist
    assert escape_time((0.0, 0.0), (0.0, 0.0), 1, 1, 100)[0, 0] == 100  # c = 0 never escapes
    assert escape_time((-2.0, -2.0), (0.0, 0.0), 1, 1, 100)[0, 0] == 100  # c = -2: |z| stays 2
    assert escape_time((-2.1, -2.1), (0.0, 0.0), 1, 1, 100)[0, 0] < 100  # c = -2.1 escapes
    assert escape_time((1.0, 1.0), (0.0, 0.0), 1, 1, 100)[0, 0] < 5  # c = 1 escapes quickly
