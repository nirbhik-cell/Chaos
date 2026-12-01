import numpy as np
import pytest

from chaos.maps import (
    doubling,
    first_hit,
    iterate,
    logistic,
    logistic_derivative,
    nth_iterate,
    orbit,
    tent,
)


@pytest.mark.parametrize("r", [1.5, 2.0, 2.8, 3.0])
def test_logistic_fixed_point_and_multiplier(r):
    xs = 1.0 - 1.0 / r
    assert logistic(xs, r) == pytest.approx(xs)
    assert logistic_derivative(xs, r) == pytest.approx(2.0 - r)
    assert logistic_derivative(0.0, r) == pytest.approx(r)


def test_period_two_points_at_r_3p3():
    r = 3.3
    root = np.sqrt((r + 1) * (r - 3))
    xp, xm = ((r + 1) + root) / (2 * r), ((r + 1) - root) / (2 * r)
    assert nth_iterate(logistic, xp, 2, r=r) == pytest.approx(xp)
    assert nth_iterate(logistic, xm, 2, r=r) == pytest.approx(xm)
    assert logistic(xp, r) == pytest.approx(xm)


def test_period_two_multiplier_formula():
    for r in (3.0, 3.2, 1 + np.sqrt(6)):
        root = np.sqrt(max((r + 1) * (r - 3), 0.0))
        xp, xm = ((r + 1) + root) / (2 * r), ((r + 1) - root) / (2 * r)
        lam = logistic_derivative(xp, r) * logistic_derivative(xm, r)
        assert lam == pytest.approx(-(r**2) + 2 * r + 4)


def test_orbit_in_unit_interval_tent():
    xs = orbit(tent, 0.3141, 200, mu=1.99)
    assert xs.min() >= 0.0 and xs.max() <= 1.0


def test_iterate_shape_and_vectorised():
    out = iterate(logistic, np.array([0.1, 0.2]), 5, r=3.5)
    assert out.shape == (6, 2)
    assert out[5, 0] == pytest.approx(orbit(logistic, 0.1, 5, r=3.5)[5])


def test_logistic_period_four_at_r_3p5():
    xs = orbit(logistic, 0.456, 400, r=3.5)
    assert np.allclose(xs[-8:-4], xs[-4:], atol=1e-9)
    assert not np.allclose(xs[-4:-2], xs[-2:], atol=1e-3)


def test_doubling_float64_collapses_at_53():
    # x0 = k / 2^53 with k odd has a non-zero last bit, so exactly 53 shifts clear it.
    rng = np.random.default_rng(1)
    for _ in range(5):
        k = int(rng.integers(0, 2**52)) * 2 + 1
        xs = orbit(doubling, k / 2**53, 80, a=2.0)
        assert first_hit(xs) == 53


def test_doubling_slope_1p99_does_not_collapse():
    xs = orbit(doubling, np.random.default_rng(1).random(), 300, a=1.99)
    assert first_hit(xs) is None


def _trailing_zeros(k: int) -> int:
    return (k & -k).bit_length() - 1


def test_collapse_iteration_is_53_minus_trailing_zeros():
    # random() returns k / 2^53; k = m 2^t with m odd clears after exactly 53 - t doublings.
    for s in np.random.default_rng(1).random(200):
        k = int(s * 2**53)
        assert first_hit(orbit(doubling, s, 300, a=2.0)) == 53 - _trailing_zeros(k)


def test_tent_collapses_one_step_after_doubling():
    # Doubling reaches 1/2 one step before 0, and tent(1/2) = 1, tent(1) = 0.
    for s in np.random.default_rng(1).random(200):
        k = int(s * 2**53)
        assert first_hit(orbit(tent, s, 300, mu=2.0)) == 53 - _trailing_zeros(k) + 1


def test_collapse_iteration_is_minus_exponent_of_lowest_set_bit():
    # Any float64 u = mi * 2^(e - 53) (mi a 53-bit integer) clears after -(lowest bit exponent).
    import math

    rng = np.random.default_rng(7)
    for u in rng.integers(1, 2**64, size=300, dtype=np.uint64):
        x = int(u) / (2**64 - 1)
        m, e = math.frexp(x)
        mi = int(m * 2**53)
        lowest_exponent = e - 53 + ((mi & -mi).bit_length() - 1)
        assert first_hit(orbit(doubling, x, 400, a=2.0)) == -lowest_exponent
