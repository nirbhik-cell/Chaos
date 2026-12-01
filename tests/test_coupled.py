import numpy as np
import pytest

from chaos.coupled import (
    global_step,
    ring_is_sync_stable,
    ring_step,
    run_lattice,
    sync_measure,
    transverse_exponent,
    two_coupled_jacobian,
    two_coupled_orbit,
    two_coupled_step,
)
from chaos.maps2d import map_spectrum

LN2 = np.log(2.0)


def test_two_maps_synchronise_only_between_one_quarter_and_three_quarters():
    eps = np.array([0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9])
    x, y = two_coupled_orbit(0.3, 0.30001, eps, 4000)
    final = np.abs(x[-500:] - y[-500:]).max(axis=0)
    synced = final < 1e-8
    assert synced.tolist() == [False, False, True, True, True, False, False]


def test_transverse_exponent_zero_at_one_quarter_and_three_quarters():
    assert transverse_exponent(LN2, 0.25) == pytest.approx(0.0, abs=1e-12)
    assert transverse_exponent(LN2, 0.75) == pytest.approx(0.0, abs=1e-12)
    assert transverse_exponent(LN2, 0.5) == -np.inf or transverse_exponent(LN2, 0.5) < -10


def test_qr_spectrum_on_sync_manifold_matches_theory():
    for eps in (0.1, 0.3, 0.9):
        lam = map_spectrum(
            lambda s, e=eps: two_coupled_step(s, e),
            lambda s, e=eps: two_coupled_jacobian(s, e),
            [0.3, 0.3], n=100_000,
        )
        assert lam[0] == pytest.approx(LN2, abs=0.02)
        assert lam[1] == pytest.approx(LN2 + np.log(abs(1 - 2 * eps)), abs=0.02)


def test_global_coupling_sync_threshold_at_r4():
    # lambda + ln(1 - eps) < 0  <=>  eps > 1 - exp(-ln 2) = 1/2
    sigma_low = sync_measure(run_lattice(global_step, 64, 0.3, 4.0, 500, n_transient=2000))
    sigma_high = sync_measure(run_lattice(global_step, 64, 0.6, 4.0, 500, n_transient=2000))
    assert sigma_low > 1e-4
    assert sigma_high < 1e-20


def test_ring_fourier_prediction_small_and_large_rings():
    assert ring_is_sync_stable(4, 0.6, LN2)  # multipliers 1 - eps, 1 - 2 eps: 0.4, -0.2
    assert not ring_is_sync_stable(4, 0.4, LN2)
    assert not ring_is_sync_stable(4, 0.8, LN2)  # |1 - 2 eps| = 0.6 > 1/2
    assert not any(ring_is_sync_stable(128, e, LN2) for e in np.linspace(0, 1, 101))


def test_ring_simulation_agrees_with_fourier_prediction_for_n4():
    s_stable = sync_measure(run_lattice(ring_step, 4, 0.6, 4.0, 500, n_transient=2000))
    s_unstable = sync_measure(run_lattice(ring_step, 4, 0.4, 4.0, 500, n_transient=2000))
    assert s_stable < 1e-20
    assert s_unstable > 1e-4
