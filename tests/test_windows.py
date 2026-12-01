import numpy as np
import pytest

from chaos.bifurcation import logistic_period
from chaos.intermittency import R_C, mean_laminar_length


def test_periods_at_known_values():
    p = logistic_period([2.8, 3.2, 3.5, 3.84, 3.9], n_transient=20_000)
    assert p.tolist()[:4] == [1, 2, 4, 3]
    assert p[4] == 0 or p[4] > 8  # chaotic at r = 3.9 within the tested window


def test_period3_onset_close_to_one_plus_sqrt8():
    r = np.linspace(3.82, 3.84, 800)
    per = logistic_period(r, n_transient=50_000)
    assert r[np.argmax(per == 3)] == pytest.approx(R_C, abs=1e-3)


def test_laminar_length_scaling_exponent():
    eps = np.array([1e-4, 1e-3])
    L = np.array([mean_laminar_length(e, 100_000) for e in eps])
    slope = np.log(L[1] / L[0]) / np.log(eps[1] / eps[0])
    assert -0.65 < slope < -0.35
