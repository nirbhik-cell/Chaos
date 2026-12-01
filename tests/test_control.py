import numpy as np
import pytest

from chaos.control import ogy_gain, ogy_run, threshold_run
from chaos.maps import logistic


def test_ogy_gain_formula():
    r0 = 3.9
    xs = 1 - 1 / r0
    assert ogy_gain(r0) == pytest.approx(-(2 - r0) / (xs * (1 - xs)))


def test_ogy_linearisation_cancels_first_order_error():
    r0, xs = 3.9, 1 - 1 / 3.9
    e = 1e-4
    dr = ogy_gain(r0) * e
    x1 = logistic(xs + e, r0 + dr)
    assert abs(x1 - xs) < 10 * e**2  # only second-order terms are left


def test_ogy_capture_and_bounds():
    x0 = np.random.default_rng(1).random(200)
    xh, dr, cap = ogy_run(x0, r0=3.9, eta=0.02, dr_max=0.1, n_steps=5000)
    xs = 1 - 1 / 3.9
    assert np.all(cap >= 0)
    assert np.abs(dr).max() <= 0.1 + 1e-15
    for j in range(x0.size):
        assert np.abs(xh[cap[j]:, j] - xs).max() < 1e-8


def test_ogy_capture_time_scales_like_inverse_eta():
    x0 = np.random.default_rng(1).random(400)
    m = []
    for eta in (0.01, 0.02):
        cap = ogy_run(x0, eta=eta, n_steps=20_000)[2]
        m.append(cap[cap >= 0].mean())
    assert 1.5 < m[0] / m[1] < 2.6


def test_threshold_control_fixed_point_below_three_quarters():
    d = threshold_run(4.0, [0.7, 0.74], 2000, 50)
    assert np.allclose(d[:, 0], 0.7) and np.allclose(d[:, 1], 0.74)
    chaotic = threshold_run(4.0, [0.85], 2000, 200)
    assert np.ptp(chaotic) > 0.1


def test_threshold_condition_f_of_c_exceeds_c_iff_c_below_three_quarters():
    c = np.linspace(0.01, 0.99, 99)
    assert np.array_equal(logistic(c, 4.0) > c, c < 0.75)
