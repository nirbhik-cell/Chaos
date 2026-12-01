import numpy as np
import pytest

from chaos.maps2d import (
    cat_period,
    cat_step,
    henon,
    henon_jacobian,
    henon_orbit,
    map_spectrum,
)
from chaos.maps2d import (
    test_pattern as make_pattern,
)


def test_henon_jacobian_determinant_is_minus_b():
    for s in ([0.1, 0.2], [-0.7, 0.3], [1.1, -0.1]):
        assert np.linalg.det(henon_jacobian(s)) == pytest.approx(-0.3)


def test_henon_spectrum_sum_is_ln_b():
    lam = map_spectrum(henon, henon_jacobian, [0.1, 0.1], n=50_000)
    assert lam.sum() == pytest.approx(np.log(0.3), abs=1e-3)
    assert 0.3 < lam[0] < 0.5  # literature value about 0.42


def test_henon_attractor_bounded():
    pts = henon_orbit(5000)
    assert np.abs(pts).max() < 2


def test_cat_matrix_determinant_and_eigenvalue():
    ev = np.linalg.eigvals(np.array([[2, 1], [1, 1]]))
    assert max(ev) == pytest.approx((3 + np.sqrt(5)) / 2)
    assert np.log(max(ev)) == pytest.approx(0.9624, abs=1e-4)


def test_cat_periods_finite_and_bounded():
    for n in range(2, 201):
        assert cat_period(n) <= 3 * n
    assert cat_period(2) == 3 and cat_period(3) == 4 and cat_period(5) == 10


def test_cat_period_matches_pixel_permutation_return_time():
    # Independent check: first return of a pattern with all-distinct pixel labels.
    for n in (7, 12, 101):
        labels = np.arange(n * n).reshape(n, n)
        out, k = cat_step(labels), 1
        while not np.array_equal(out, labels):
            out, k = cat_step(out), k + 1
        assert k == cat_period(n)


def test_cat_returns_after_period():
    n = 24
    img = make_pattern(n)
    out = img.copy()
    for _ in range(cat_period(n)):
        out = cat_step(out)
    assert np.array_equal(out, img)
