import numpy as np
import pytest

from chaos.delay import (
    average_mutual_information,
    embed,
    false_nearest_neighbours,
    first_minimum,
)
from chaos.diagnostics import autocorrelation, power_spectrum, zero_one_test
from chaos.dimension import correlation_sum, fit_dimension
from chaos.maps import logistic, orbit


def _series(r, n=2000):
    return orbit(logistic, 0.3, 3000 + n, r=r)[3000:]


def test_embed_shape_and_content():
    x = np.arange(20.0)
    y = embed(x, 3, 4)
    assert y.shape == (12, 3)
    assert y[0].tolist() == [0.0, 4.0, 8.0] and y[-1].tolist() == [11.0, 15.0, 19.0]


def test_mutual_information_of_sine_is_smallest_near_quarter_period():
    t = np.arange(20000) * 0.05
    x = np.sin(t) + 1e-3 * np.random.default_rng(0).normal(size=t.size)
    ami = average_mutual_information(x, 120)
    period = 2 * np.pi / 0.05
    assert abs((int(np.argmin(ami)) + 1) - period / 4) < 0.15 * period / 4


def test_first_minimum_ignores_small_noise_on_a_decline():
    lag = np.arange(1, 81, dtype=float)
    clean = (lag - 20.0) ** 2 / 100 + 1.0
    noisy = clean + 0.004 * np.sin(5 * lag)  # bumps smaller than the decline per step
    assert first_minimum(clean) == 20
    assert abs(first_minimum(noisy) - 20) <= 2


def test_autocorrelation_and_spectrum_of_sine():
    dt = 0.05
    t = np.arange(8192) * dt
    x = np.sin(2 * np.pi * 0.5 * t)
    ac = autocorrelation(x, 100)
    assert ac[0] == pytest.approx(1.0)
    f, p = power_spectrum(x, dt)
    assert f[np.argmax(p)] == pytest.approx(0.5, abs=0.01)


def test_zero_one_test_separates_regular_and_chaotic():
    assert zero_one_test(_series(3.5)) < 0.1
    assert zero_one_test(_series(3.83)) < 0.1
    assert zero_one_test(_series(3.9)) > 0.9


def test_false_nearest_neighbours_drop_for_henon_x_series():
    from chaos.maps2d import henon_orbit

    x = henon_orbit(20000)[:, 0]
    fnn = false_nearest_neighbours(x, 1, [1, 2, 3], n_points=2000)
    assert fnn[0] > 0.3 and fnn[1] < 0.1 and fnn[2] < 0.1


def test_correlation_dimension_of_line_and_square():
    rng = np.random.default_rng(1)
    sc = np.logspace(-2, -0.5, 15)
    line = np.stack([rng.random(6000), np.zeros(6000)], axis=1)
    square = rng.random((6000, 2))
    assert fit_dimension(sc, correlation_sum(line, sc), 0.02, 0.2) == pytest.approx(1.0, abs=0.1)
    assert fit_dimension(sc, correlation_sum(square, sc), 0.02, 0.2) == pytest.approx(2.0, abs=0.15)
