from fractions import Fraction

import numpy as np

from chaos.precision import doubling_exact, doubling_float, float_vs_exact_error


def test_dyadic_start_is_exact_in_float64():
    x0 = Fraction(12345, 2**20)
    assert float_vs_exact_error(x0, 30).max() == 0.0


def test_exact_orbit_of_one_third_is_periodic():
    orb = doubling_exact(Fraction(1, 3), 6)
    assert orb[:3] == [Fraction(1, 3), Fraction(2, 3), Fraction(1, 3)]


def test_error_grows_like_two_to_the_n_then_saturates():
    err = float_vs_exact_error(Fraction(1, 3), 80)
    assert 1e-18 < err[0] < 2.0**-53
    for n in (10, 20, 30):
        assert err[n] / err[0] == np.float64(2.0**n) or abs(err[n] / err[0] / 2.0**n - 1) < 1e-6
    assert err[70:].min() > 0.05


def test_float_orbit_matches_helper():
    assert doubling_float(0.3, 5)[0] == 0.3


def test_logistic_r4_closed_form_matches_200_digit_iteration():
    import mpmath as mp

    from chaos.precision import logistic_r4_exact, logistic_r4_iterated

    mp.mp.dps = 220
    theta0 = mp.mpf("0.3") * mp.pi / 2 + mp.mpf(1) / 7  # arbitrary non-special angle
    ex = logistic_r4_exact(theta0, 100, dps=220)
    it = logistic_r4_iterated(mp.sin(theta0) ** 2, 100, dps=220)
    assert max(abs(a - b) for a, b in zip(ex, it, strict=True)) < mp.mpf(10) ** -150


def test_tent_logistic_conjugacy():
    from chaos.maps import logistic, tent
    from chaos.precision import conjugacy_h

    y = np.linspace(0, 1, 2001)
    assert np.max(np.abs(conjugacy_h(tent(y, 2.0)) - logistic(conjugacy_h(y), 4.0))) < 1e-14
