import numpy as np
import pytest

from chaos.rng import (
    blocks_chi2_p,
    logistic_bits,
    monobit_p,
    run_tests,
    runs_p,
    serial_correlation,
    tent_bits,
)

ALPHA = 1e-3


def _reference(n=200_000):
    return np.random.default_rng(12345).integers(0, 2, size=n, dtype=np.uint8)


def test_reference_stream_passes_all_tests():
    res = run_tests(_reference())
    assert res["monobit"] > ALPHA and res["runs"] > ALPHA
    assert res["serial_min"] > ALPHA and res["blocks_chi2"] > ALPHA


def test_all_zero_stream_is_rejected():
    res = run_tests(np.zeros(100_000, dtype=np.uint8))
    assert res["monobit"] < ALPHA and res["runs"] < ALPHA and res["blocks_chi2"] < ALPHA


def test_alternating_stream_fails_runs_and_serial():
    bits = np.tile(np.array([0, 1], dtype=np.uint8), 50_000)
    assert runs_p(bits) < ALPHA
    assert serial_correlation(bits, 1) == pytest.approx(-1.0, abs=1e-6)


def test_biased_stream_fails_monobit():
    bits = (np.random.default_rng(0).random(100_000) < 0.52).astype(np.uint8)
    assert monobit_p(bits) < ALPHA


def test_tent_at_mu2_collapses_to_all_zeros():
    bits = tent_bits(0.5118216247002567, 5000, 2.0)
    assert bits[200:].sum() == 0
    assert run_tests(bits)["monobit"] < ALPHA


def test_tent_at_1p99_does_not_collapse_and_is_roughly_balanced():
    bits = tent_bits(0.5118216247002567, 20_000, 1.99)
    assert 0.3 < bits.mean() < 0.7


def test_logistic_r4_stream_is_roughly_balanced():
    bits = logistic_bits(0.3141592653589793, 100_000)
    assert abs(bits.mean() - 0.5) < 0.02


def test_chi2_blocks_uniform_stream():
    assert blocks_chi2_p(_reference()) > ALPHA
