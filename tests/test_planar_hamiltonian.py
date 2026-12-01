import numpy as np
import pytest

from chaos.flows import (
    duffing_energy,
    duffing_rhs,
    hopf_normal_form,
    integrate,
    van_der_pol,
)
from chaos.hamiltonian import standard_map, standard_map_jacobian
from chaos.lyapunov import map_exponent  # noqa: F401  (kept to assert the module imports)
from chaos.maps2d import map_spectrum


def test_hopf_limit_cycle_radius_is_sqrt_mu():
    for mu in (0.25, 0.5, 1.0):
        sol = integrate(hopf_normal_form, [0.05, 0.0], (0, 80), args=(mu,), t_eval=[80.0])
        assert np.hypot(*sol.y[:, -1]) == pytest.approx(np.sqrt(mu), abs=1e-6)


def test_hopf_decays_for_negative_mu():
    sol = integrate(hopf_normal_form, [0.5, 0.0], (0, 80), args=(-0.5,), t_eval=[80.0])
    assert np.hypot(*sol.y[:, -1]) < 1e-6


def test_van_der_pol_small_mu_amplitude_is_2():
    sol = integrate(van_der_pol, [0.5, 0.0], (0, 600), args=(0.1,), t_eval=np.linspace(0, 600, 60000))
    amp = np.abs(sol.y[0][sol.t > 400]).max()
    assert amp == pytest.approx(2.0, rel=0.02)


def _vdp_period(mu, t_end):
    t = np.linspace(0, t_end, int(t_end * 40))
    sol = integrate(van_der_pol, [2.0, 0.0], (0, t_end), args=(mu,), t_eval=t,
                    rtol=1e-9, atol=1e-11)
    x = sol.y[0]
    up = np.flatnonzero((x[:-1] < 0) & (x[1:] >= 0))
    return np.diff(t[up])[2:].mean()


def test_van_der_pol_period_approaches_relaxation_formula():
    # T -> (3 - 2 ln 2) mu for large mu; at mu = 10 the measured period is 18% above it.
    errs = []
    for mu, t_end in ((10.0, 1500), (20.0, 1500), (40.0, 6000)):
        errs.append(_vdp_period(mu, t_end) / ((3 - 2 * np.log(2)) * mu) - 1)
    assert errs[0] == pytest.approx(0.18, abs=0.02)
    assert errs[0] > errs[1] > errs[2] > 0
    assert errs[1] < 0.10 and errs[2] < 0.05


def test_standard_map_is_area_preserving():
    for s in ([0.3, 1.0], [2.0, -0.5], [5.5, 3.0]):
        for k in (0.5, 2.5, 6.0):
            assert np.linalg.det(standard_map_jacobian(s, k)) == pytest.approx(1.0, abs=1e-14)


def test_standard_map_exponents_sum_to_zero():
    lam = map_spectrum(lambda s: standard_map(s, 2.5), lambda s: standard_map_jacobian(s, 2.5),
                       [0.3, 1.0], n=20_000)
    assert lam.sum() == pytest.approx(0.0, abs=1e-8)
    assert lam[0] > 0


def test_duffing_energy_balance_without_drive():
    delta = 0.3
    t = np.linspace(0, 40, 40001)
    sol = integrate(duffing_rhs, [0.3, 0.5], (0, 40), args=(0.0, delta, 1.2), t_eval=t)
    x, v = sol.y
    e = duffing_energy(x, v)
    dissipated = delta * np.trapezoid(v**2, t)
    assert e[0] - e[-1] == pytest.approx(dissipated, rel=1e-6)
    assert np.all(np.diff(e) <= 1e-9)


def test_vectorised_exponent_matches_qr_and_is_zero_for_integrable_case():
    from chaos.hamiltonian import largest_exponent

    lam_vec = largest_exponent(np.array([2.5]), 0.3, 1.0, 20_000)[0]
    lam_qr = map_spectrum(lambda s: standard_map(s, 2.5), lambda s: standard_map_jacobian(s, 2.5),
                          [0.3, 1.0], n=20_000)[0]
    # Different orbits (map_spectrum discards a transient), so agreement is statistical only.
    assert lam_vec == pytest.approx(lam_qr, abs=0.05)
    assert abs(largest_exponent(np.array([0.0]), 0.3, 1.0, 5000)[0]) < 1e-2  # K = 0: shear only


def test_small_k_golden_curve_stays_bounded():
    from chaos.hamiltonian import max_excursion

    g = (np.sqrt(5) - 1) / 2
    assert max_excursion(np.array([0.5]), 0.0, 2 * np.pi * g, 100_000)[0] < 1.0
