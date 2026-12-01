import pytest

from chaos.stability import _mobius, count_periodic_points


def test_mobius_small_values():
    assert [_mobius(n) for n in range(1, 13)] == [1, -1, -1, 0, -1, 1, -1, 0, 0, 1, -1, 0]


def test_period_three_window_has_every_period():
    c = count_periodic_points(3.84, 8)
    assert all(c[p] > 0 for p in range(1, 9))
    assert c[1] == 2 and c[3] % 3 == 0 and c[3] > 0  # x = 0 and 1 - 1/r are the fixed points


def test_period_five_window_has_no_period_three():
    c = count_periodic_points(3.74, 8)
    assert c[3] == 0
    assert c[5] > 0 and c[6] > 0 and c[7] > 0 and c[4] > 0 and c[2] > 0


def test_period_four_regime_has_only_powers_of_two():
    c = count_periodic_points(3.5, 8)
    assert [p for p in range(1, 9) if c[p] > 0] == [1, 2, 4]  # r = 3.5 is before the next doubling
    assert c[4] == 4


def test_period_two_regime_has_only_periods_one_and_two():
    c = count_periodic_points(3.2, 8)
    assert [p for p in range(1, 9) if c[p] > 0] == [1, 2]
    assert c[2] == pytest.approx(2)
