import numpy as np
import pytest

from chaos.lyapunov import map_exponent
from chaos.maps import cobweb, logistic, logistic_derivative, tent
from chaos.stability import (
    feigenbaum_ratios,
    logistic_fixed_points,
    period_multiplier,
    period_two_points,
    superstable_sequence,
)


def _lam(r, **kw):
    return map_exponent(logistic, logistic_derivative, [r], **kw)[0]


def test_lyapunov_logistic_r4_is_ln2():
    assert _lam(4.0, n_iter=200_000) == pytest.approx(np.log(2), abs=1e-2)


def test_lyapunov_negative_in_period_window_and_at_fixed_point():
    assert _lam(3.83) < 0
    assert _lam(2.5) == pytest.approx(np.log(abs(2 - 2.5)), abs=1e-6)


def test_lyapunov_tent_is_ln_mu():
    def df(x, mu):
        return np.full_like(x, -mu) * np.sign(x - 0.5) + 0.0 * x

    lam = map_exponent(lambda x, mu: tent(x, mu), df, [1.99], n_iter=50_000)[0]
    assert lam == pytest.approx(np.log(1.99), abs=1e-9)


def test_period_two_multiplier_at_endpoints():
    xp, xm = period_two_points(3.0)
    assert period_multiplier([xp, xm], 3.0) == pytest.approx(1.0)
    r = 1 + np.sqrt(6)
    assert period_multiplier(period_two_points(r), r) == pytest.approx(-1.0)


def test_fixed_points():
    assert logistic_fixed_points(2.5) == (0.0, pytest.approx(0.6))


def test_feigenbaum_delta():
    rs = superstable_sequence(7)  # n <= 6 doublings need R_0..R_7
    d = feigenbaum_ratios(rs)
    assert abs(d[-1] - 4.6692) < 1e-2
    errs = [abs(x - 4.669201609) for x in d]
    assert errs[-1] < errs[-2] < errs[-3]
    assert rs[2] == pytest.approx(3.4985617, abs=1e-6)


def test_cobweb_converges_to_fixed_point():
    xs, _ = cobweb(logistic, 0.2, 200, r=2.8)
    assert xs[-1] == pytest.approx(1 - 1 / 2.8, abs=1e-6)
    assert xs.size == 2 * 200 + 1


def test_lorenz_spectrum_sum_and_sign():
    from chaos.flows import lorenz
    from chaos.lyapunov import lorenz_jacobian, lyapunov_spectrum

    lam = lyapunov_spectrum(lorenz, lorenz_jacobian, [1, 1, 1], 50, 150)
    assert lam.sum() == pytest.approx(-(10 + 1 + 8 / 3), abs=1e-3)
    assert 0.7 < lam[0] < 1.1
    assert abs(lam[1]) < 0.1


def test_sine_map_has_same_feigenbaum_constants():
    from chaos.maps import sine_map
    from chaos.stability import (
        accumulation_point,
        alpha_ratios,
        prong_widths,
        superstable_sequence_map,
    )

    rs = superstable_sequence_map(sine_map, 7, 0.01, 0.99)
    assert rs[0] == pytest.approx(0.5)  # r sin(pi/2) = 1/2
    assert abs(feigenbaum_ratios(rs)[-1] - 4.6692) < 1e-2
    assert abs(alpha_ratios(prong_widths(sine_map, rs))[-1] + 2.5029) < 5e-3
    assert 0.86 < accumulation_point(rs) < 0.87


def test_schwarzian_derivative_negative_for_both_maps():
    import sympy as sp

    x, r = sp.symbols("x r", positive=True)

    def schwarzian(f):
        d1, d2, d3 = (sp.diff(f, x, k) for k in (1, 2, 3))
        return sp.simplify(d3 / d1 - sp.Rational(3, 2) * (d2 / d1) ** 2)

    s_log = schwarzian(r * x * (1 - x))
    assert sp.simplify(s_log + 6 / (1 - 2 * x) ** 2) == 0
    s_sin = schwarzian(r * sp.sin(sp.pi * x))
    assert sp.simplify(s_sin + sp.pi**2 + sp.Rational(3, 2) * sp.pi**2 * sp.tan(sp.pi * x) ** 2) == 0
