import numpy as np
import pytest

from chaos.lorenz_scan import hopf_rho, scan_z_maxima


def test_hopf_value():
    assert hopf_rho() == pytest.approx(24.7368, abs=1e-4)


def test_stable_fixed_points_below_hopf():
    rhos = np.array([0.5, 20.0])
    idx, _zmax, s = scan_z_maxima(rhos, t_end=120.0, t_discard=100.0, dt=0.01)
    assert np.allclose(s[:, 0], 0.0, atol=1e-6)  # origin for rho < 1
    beta = 8 / 3
    xs = np.sqrt(beta * 19.0)
    # The orbit from (1, 1, 1) ends on C_- or C_+ (x, y = -/+ sqrt(beta (rho - 1)), z = rho - 1).
    assert np.allclose(np.abs(s[:2, 1]), xs, atol=1e-5) and s[2, 1] == pytest.approx(19.0, abs=1e-5)
    assert idx.size == 0 or np.all(idx != 0)  # no maxima left at rho = 0.5 (monotone decay)


def test_chaos_above_onset_has_many_distinct_maxima():
    _, zmax, _ = scan_z_maxima(np.array([28.0]), t_end=200.0, t_discard=50.0, dt=0.01)
    assert zmax.size > 100 and np.unique(np.round(zmax, 3)).size > 100
