import numpy as np
import pytest

from chaos.escape import box_count, lorenz_batch_rk4, survival_fraction, survivor_intervals
from chaos.maps import logistic, nth_iterate


def test_r_equal_4_nothing_escapes():
    s = survival_fraction(4.0, 10, 50_000)
    assert s.min() > 0.999


def test_survival_decays_exponentially_r4p5():
    s = survival_fraction(4.5, 14, 400_000)
    n = np.arange(2, 15)
    slope, icpt = np.polyfit(n, np.log(s[2:]), 1)
    resid = np.log(s[2:]) - (slope * n + icpt)
    r2 = 1 - resid.var() / np.log(s[2:]).var()
    assert slope < 0 and r2 > 0.99


def test_survivor_intervals_match_direct_iteration():
    r, level = 4.5, 4
    iv = survivor_intervals(r, level)
    assert iv.shape[0] == 2**level
    mid = 0.5 * (iv[:, 0] + iv[:, 1])
    assert np.all(nth_iterate(logistic, mid, level, r=r) >= 0)
    assert np.all(nth_iterate(logistic, mid, level, r=r) <= 1)
    total = (iv[:, 1] - iv[:, 0]).sum()
    s = survival_fraction(r, level, 2_000_001)[level]
    assert total == pytest.approx(s, abs=1e-3)


def test_uniform_expansion_threshold_two_plus_sqrt5():
    def min_slope(r):
        iv = survivor_intervals(r, 12)
        pts = np.concatenate([iv[:, 0], iv[:, 1]])
        return np.abs(r * (1 - 2 * pts)).min()

    assert min_slope(4.5) > 1.0 and min_slope(5.0) > 1.0
    assert min_slope(4.1) < 1.0
    # The boundary of the first gap is the point that F maps to 1; |F'| there is
    # r sqrt(1 - 4/r) = sqrt(r^2 - 4r), which equals 1 exactly when r = 2 + sqrt(5).
    r = 2 + np.sqrt(5)
    assert r * np.sqrt(1 - 4 / r) == pytest.approx(1.0, abs=1e-12)
    assert 4.5 * np.sqrt(1 - 4 / 4.5) > 1.0 > 4.1 * np.sqrt(1 - 4 / 4.1)


def test_box_count_of_full_interval():
    assert box_count(np.array([[0.0, 1.0]]), 0.125) in (8, 9)


def test_batch_rk4_matches_scalar_solution():
    from chaos.flows import integrate, lorenz

    s0 = np.array([[1.0], [1.0], [1.0]])
    _, saved = lorenz_batch_rk4(s0, 5.0, 0.002, 5)
    ref = integrate(lorenz, [1, 1, 1], (0, 5), t_eval=[5.0]).y[:, 0]
    assert np.allclose(saved[-1][:, 0], ref, atol=1e-5)
