"""Independent additive UKF checks, including the lag used by RTS.

Särkkä & Svensson, Bayesian Filtering and Smoothing (2nd ed.), section 8.8.
The time-update noise belongs to the distribution seen by the sensor.
"""

import numpy as np
import pytest

from sim.estimation.tracking_estimator import (
    DynamicsStep,
    FrameContract,
    JointODProblem,
    JointStateLayout,
    ObservationRecord,
    filter_estimate,
)


class _RandomWalk:
    def __init__(self, covariance):
        self.covariance = covariance

    def transition(self, state, start, end, **kwargs):
        return DynamicsStep(state, np.eye(6), self.covariance * (end - start))


def _problem(x, p, q, sensor, measurement, variance):
    return JointODProblem(
        0.0, x, p, (ObservationRecord(1.0, [measurement], [[variance]]),),
        JointStateLayout(("target",)), _RandomWalk(q), sensor,
        FrameContract(
            origin="earth", axes="inertial", epoch="2026-01-01T00:00:00Z", time_scale="TAI",
            units=("km",) * 3 + ("km/s",) * 3, component_order=("x", "y", "z", "vx", "vy", "vz"),
        ),
    )


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_joint_ukf_conditions_correlated_process_noise_and_preserves_lag(backend):
    q = np.zeros((6, 6))
    q[:2, :2] = [[3.0, 1.0], [1.0, 2.0]]
    problem = _problem(np.zeros(6), np.eye(6), q, lambda x, *_: x[:1], 5.0, 1.0)
    result = filter_estimate(problem, estimator="ukf", numeric_backend=backend, smoothing_backend=backend)
    last = result.records[-1]
    # Conditional Gaussian moments. Cov(x1, z)=(4,1,0,...) but
    # Cov(x0, z)=(1,0,0,...) because the increment is independent.
    np.testing.assert_allclose(last.predicted_covariance, np.eye(6) + q, rtol=0, atol=1e-13)
    np.testing.assert_allclose(last.innovation_covariance, [[5.0]], rtol=0, atol=1e-13)
    np.testing.assert_allclose(last.cross_covariance_from_previous, np.eye(6), rtol=0, atol=1e-13)
    np.testing.assert_allclose(result.filtered_state, [4, 1, 0, 0, 0, 0], rtol=0, atol=1e-13)
    expected = np.eye(6)
    expected[:2, :2] = [[0.8, 0.2], [0.2, 2.8]]
    np.testing.assert_allclose(result.filtered_covariance, expected, rtol=0, atol=1e-13)
    np.testing.assert_allclose(result.smoothed_state, [1, 0, 0, 0, 0, 0], rtol=0, atol=1e-13)
    np.testing.assert_allclose(result.smoothed_covariance, np.diag([0.8, 1, 1, 1, 1, 1]), rtol=0, atol=1e-13)


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_joint_ukf_quadratic_sensor_sees_noise_from_exact_prior(backend):
    # The sole uncertain direction is X ~ N(2,1). Set n+kappa=1 so
    # the transform reduces to the univariate rule with beta=2.
    q = np.diag([1.0, 0, 0, 0, 0, 0])
    problem = _problem(np.array([2.0, 0, 0, 0, 0, 0]), np.zeros((6, 6)), q, lambda x, *_: x[:1]**2, 10.0, 2.0)
    result = filter_estimate(
        problem, estimator="ukf", numeric_backend=backend, ukf_alpha=0.5, ukf_kappa=-5.0, smooth=False
    )
    # E[X²]=5, Var(X²)=18, Cov(X,X²)=4. These determine the linear
    # regression update, not the exact nonlinear posterior.
    last = result.records[-1]
    np.testing.assert_allclose(last.innovation, [5.0], rtol=0, atol=1e-13)
    np.testing.assert_allclose(last.innovation_covariance, [[20.0]], rtol=0, atol=1e-13)
    np.testing.assert_allclose(result.filtered_state, [3, 0, 0, 0, 0, 0], rtol=0, atol=1e-13)
    np.testing.assert_allclose(result.filtered_covariance, 0.2 * q, rtol=0, atol=1e-13)


@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize("increment", [0.0, 1.0e4])
def test_joint_ukf_preserves_precise_measurement_variance(backend, increment):
    p = np.diag([1.0e4, 1.0, 1.0, 1.0, 1.0, 1.0])
    q = np.diag([increment, 0.0, 0.0, 0.0, 0.0, 0.0])
    variance = 1.0e-14
    x = np.array([7000.0 if increment else 0.0, 0, 0, 0, 0, 0])
    problem = _problem(x, p, q, lambda x, *_: x[:1], x[0] + 5.0, variance)
    result = filter_estimate(
        problem, estimator="ukf", numeric_backend=backend, smooth=bool(increment), smoothing_backend=backend,
    )
    prior = p[0, 0] + increment
    expected = prior * variance / (prior + variance)
    np.testing.assert_allclose(result.filtered_covariance[0, 0], expected, rtol=1e-12, atol=0)
    np.testing.assert_allclose(result.records[-1].cross_covariance_from_previous, p, rtol=1e-12, atol=0)
    if increment:
        expected_lag = p[0, 0] * (increment + variance) / (prior + variance)
        np.testing.assert_allclose(result.smoothed_covariance[0, 0], expected_lag, rtol=1e-12, atol=0)


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_joint_ukf_preserves_unobserved_increment_below_position_spacing(backend):
    x = np.array([8192.0, 0, 0, 0, 0, 0])
    q = np.diag([1.0e-26, 1.0, 0, 0, 0, 0])
    problem = _problem(x, np.zeros((6, 6)), q, lambda x, *_: x[1:2], 1.0, 1.0)
    result = filter_estimate(problem, estimator="ukf", numeric_backend=backend, smooth=False)
    np.testing.assert_allclose(result.filtered_covariance[0, 0], q[0, 0], rtol=1e-12, atol=0)


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_joint_ukf_retains_mixed_scale_process_block_and_centers_sensor(backend):
    # Measure only the first position. A redraw must preserve
    # the correlated velocities even at very different scales.
    q = np.eye(6)
    q[3:, 3:] = [[1, 1e-11, 0.25], [1e-11, 1e-20, -1e-11], [0.25, -1e-11, 1]]
    q[0, 0] = 1e-6
    q[2, 2] = 0.0
    x = np.zeros(6)
    x[0] = 8192.0
    problem = _problem(x, np.zeros((6, 6)), q, lambda x, *_: x[:1], x[0], q[0, 0])
    result = filter_estimate(problem, estimator="ukf", numeric_backend=backend, smooth=False)
    np.testing.assert_allclose(result.filtered_covariance[3:, 3:], q[3:, 3:], rtol=1e-10, atol=0)
    np.testing.assert_array_equal(result.filtered_covariance[2], np.zeros(6))
    np.testing.assert_array_equal(result.records[-1].innovation, [0.0])
