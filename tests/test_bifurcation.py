import numpy as np
import pytest

from chaos.bifurcation import logistic_diagram, logistic_with_transients


def test_shape():
    assert logistic_diagram(np.linspace(2.5, 4, 7), 50, 20).shape == (20, 7)


@pytest.mark.parametrize("r", [2.5, 2.9])
def test_converges_to_fixed_point(r):
    d = logistic_diagram([r], 5000, 10)
    assert np.allclose(d, 1 - 1 / r, atol=1e-6)


def test_period_counts():
    d = logistic_diagram([3.2, 3.5, 3.83], 5000, 64)
    counts = [np.unique(np.round(d[:, i], 6)).size for i in range(3)]
    assert counts == [2, 4, 3]


def test_period3_window_onset():
    r_c = 1 + np.sqrt(8)
    below = logistic_diagram([r_c - 0.01], 20000, 200)[:, 0]
    above = logistic_diagram([r_c + 0.01], 20000, 200)[:, 0]
    assert np.unique(np.round(above, 6)).size == 3
    assert np.unique(np.round(below, 6)).size > 3


def test_transients_start_at_first_iterate():
    d = logistic_with_transients([3.0], 3, x0=0.5)
    assert d[0, 0] == pytest.approx(0.75)
