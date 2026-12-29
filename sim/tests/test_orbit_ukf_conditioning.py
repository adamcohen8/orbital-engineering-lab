"""Analytic identity-observation updates with mixed units and exact coordinates."""

import numpy as np
import pytest

from sim.core.models import Measurement, StateBelief
from sim.dynamics.orbit.accelerations import OrbitContext
from sim.dynamics.orbit.propagator import OrbitPropagator
from sim.estimation.orbit_ukf import OrbitUKFEstimator


@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize("redundant", [False, True])
def test_orbit_ukf_singular_position_preserves_velocity_observation(backend, redundant):
    state = np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0])
    noise = np.array([100.0, 0.0, 0.0, 1e-14, 2e-14, 1e-14])
    p = np.diag(noise)
    observed = state.copy()
    observed[3] = 2e-7
    if redundant:
        # Two noiseless measurements of the same uncertain coordinate.
        p[1:3, 1:3] = 4.0
        observed[1:3] = 2.0
    estimator = OrbitUKFEstimator(
        OrbitPropagator(), OrbitContext(398600.4418, 100.0), 1.0,
        np.zeros(6), noise, numeric_backend=backend,
    )
    result = estimator.update(StateBelief(state, p, 0.0), Measurement(observed, 0.0), 0.0)
    # Equal prior and observation variances halve the variance and residual
    # in every uncertain velocity component independently of position.
    expected = observed.copy()
    expected[3] = 1e-7
    np.testing.assert_allclose(result.state, expected, rtol=2e-14, atol=0.0)
    np.testing.assert_allclose(result.covariance, np.diag(noise / 2), rtol=2e-14, atol=1e-27)
