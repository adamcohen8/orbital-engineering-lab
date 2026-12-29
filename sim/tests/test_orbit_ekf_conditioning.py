"""Independent Gaussian conditioning checks for the Cartesian orbit EKF."""

import numpy as np
import pytest

from sim.core.models import Measurement, StateBelief
from sim.estimation.orbit_ekf import OrbitEKFEstimator


@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize("exact_axis", [False, True])
@pytest.mark.parametrize("correlated", [False, True])
def test_orbit_ekf_mixed_scale_gaussian_conditioning(backend, exact_axis, correlated, monkeypatch):
    # In units of the per-coordinate sigma, the measurement covariance is
    # identity on uncertain axes. Multiplying the two Gaussian densities
    # gives precision C^-1 + I and information vector [0, 2] for (x, vx).
    # For prior correlation 1/2 the inverse precision is [[7, 2], [2, 7]] / 15.
    sigma = np.array([10.0, 2.0, 0.0 if exact_axis else 1.0, 1e-7, 2e-7, 1e-7])
    state = np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0])
    observed = state.copy()
    observed[3] = 2 * sigma[3]
    prior = np.diag(sigma**2)
    expected_cov = prior / 2
    expected_state = state.copy()
    if correlated:
        prior[0, 3] = prior[3, 0] = sigma[0] * sigma[3] / 2
        expected_cov[0, 0] = sigma[0] ** 2 * 7 / 15
        expected_cov[3, 3] = sigma[3] ** 2 * 7 / 15
        expected_cov[0, 3] = expected_cov[3, 0] = sigma[0] * sigma[3] * 2 / 15
        expected_state[0] += sigma[0] * 4 / 15
        expected_state[3] = sigma[3] * 14 / 15
        expected_nis = 32 / 15
    else:
        expected_state[3] = sigma[3]
        expected_nis = 2.0

    if backend == "rust":
        # A successful reduced native solve must not use the host fallback.
        def unexpected_fallback(*args):
            pytest.fail("unexpected Python innovation solve")

        monkeypatch.setattr("sim.estimation.orbit_ekf._solve_innovation_gain_and_vector", unexpected_fallback)

    estimator = OrbitEKFEstimator(398600.4418, 1.0, np.zeros(6), sigma**2, numeric_backend=backend)
    result = estimator.update(StateBelief(state, prior, 0.0), Measurement(observed, 0.0), 0.0)
    diagnostics = estimator.last_update_diagnostics
    assert diagnostics.update_applied
    np.testing.assert_array_equal(diagnostics.innovation, observed - state)
    np.testing.assert_array_equal(diagnostics.innovation_covariance, prior + np.diag(sigma**2))
    np.testing.assert_allclose(result.state, expected_state, rtol=2e-14, atol=0)
    np.testing.assert_allclose(result.covariance, expected_cov, rtol=2e-14, atol=0)
    assert diagnostics.nis == pytest.approx(expected_nis, rel=2e-14, abs=0)


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_orbit_ekf_fully_deterministic_same_epoch_update(backend):
    state = np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0])
    prior = np.zeros((6, 6))
    estimator = OrbitEKFEstimator(398600.4418, 1.0, np.zeros(6), np.zeros(6), numeric_backend=backend)
    result = estimator.update(StateBelief(state, prior, 0.0), Measurement(state, 0.0), 0.0)
    np.testing.assert_array_equal(result.state, state)
    np.testing.assert_array_equal(result.covariance, prior)
    np.testing.assert_array_equal(estimator.last_update_diagnostics.innovation_covariance, prior)
    assert estimator.last_update_diagnostics.nis == 0


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_orbit_ekf_redundant_position_observations_preserve_velocity_information(backend):
    # The two perfectly correlated positions have the same error. Measuring
    # both without noise reveals that one error exactly, independent of vx.
    state = np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0])
    observed = state + np.array([0.0, 2.0, 2.0, 2e-7, 0.0, 0.0])
    noise = np.array([100.0, 0.0, 0.0, 1e-14, 2e-14, 1e-14])
    prior = np.diag(noise)
    prior[1:3, 1:3] = 4.0
    estimator = OrbitEKFEstimator(398600.4418, 1.0, np.zeros(6), noise, numeric_backend=backend)
    result = estimator.update(StateBelief(state, prior, 0.0), Measurement(observed, 0.0), 0.0)
    expected_state = observed.copy()
    expected_state[3] /= 2
    np.testing.assert_allclose(result.state, expected_state, rtol=2e-14, atol=0)
    np.testing.assert_allclose(result.covariance, np.diag(noise / 2), rtol=2e-14, atol=1e-27)
    assert estimator.last_update_diagnostics.nis == pytest.approx(1 + 2, rel=2e-14, abs=0)
