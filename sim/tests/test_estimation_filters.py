from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

from sim.core.models import Measurement, StateBelief
from sim.dynamics.orbit.accelerations import OrbitContext
from sim.dynamics.orbit.propagator import OrbitPropagator
from sim.estimation.attitude_ekf import AttitudeEKFEstimator
from sim.estimation.joint_state import JointStateEstimator
from sim.estimation.orbit_ekf import OrbitEKFEstimator
from sim.estimation.orbit_ukf import OrbitUKFEstimator
from sim.utils.quaternion import normalize_quaternion


class _RecordingPropagator(OrbitPropagator):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[float] = []

    def propagate(self, x_eci, dt_s, t_s, command_accel_eci_km_s2, env, ctx):
        self.calls.append(float(dt_s))
        out = np.array(x_eci, dtype=float).copy()
        out[:3] = out[:3] + out[3:] * float(dt_s)
        return out


class _IdentityPropagator(OrbitPropagator):
    def propagate(self, x_eci, dt_s, t_s, command_accel_eci_km_s2, env, ctx):
        return np.asarray(x_eci, dtype=float).copy()


def test_orbit_ekf_ignores_partial_measurements_instead_of_zero_padding() -> None:
    estimator = OrbitEKFEstimator(
        mu_km3_s2=398600.4418,
        dt_s=1.0,
        process_noise_diag=np.ones(6) * 1e-10,
        meas_noise_diag=np.ones(6) * 1e-6,
    )
    belief = StateBelief(
        state=np.array([7000.0, 0.0, 0.0, 0.0, 7.546049108166282, 0.0], dtype=float),
        covariance=np.eye(6) * 1e-3,
        last_update_t_s=0.0,
    )

    predicted = estimator.update(belief, None, 1.0)
    partial = estimator.update(belief, Measurement(vector=np.array([12.0, -0.1]), t_s=1.0), 1.0)

    assert np.allclose(partial.state, predicted.state)
    assert np.allclose(partial.covariance, predicted.covariance)
    assert estimator.last_update_diagnostics is not None
    assert estimator.last_update_diagnostics.measurement_available is True
    assert estimator.last_update_diagnostics.update_applied is False


@pytest.mark.parametrize("numeric_backend", ["python", "rust"])
@pytest.mark.parametrize("acceleration_mode", ["off", "numba"])
@pytest.mark.parametrize("output_t_s", [0.0, -0.0])
def test_orbit_ekf_repeated_same_epoch_prediction_is_identity(
    numeric_backend, acceleration_mode, output_t_s, monkeypatch
) -> None:
    monkeypatch.delenv("OEL_ACCELERATION", raising=False)
    estimator = OrbitEKFEstimator(
        mu_km3_s2=398600.4415,
        dt_s=1.0,
        process_noise_diag=np.full(6, 1.0e-4),
        meas_noise_diag=np.full(6, 1.0e-8),
        numeric_backend=numeric_backend,
        acceleration_mode=acceleration_mode,
    )
    if acceleration_mode == "numba" and not estimator._acceleration_enabled():
        pytest.skip("Numba route unavailable; do not count the scalar fallback as acceleration")
    state = np.array([42164.0, 0.02, -0.01, 0.001, 3.074666284, -0.002])
    covariance = np.diag([4.0, 9.0, 16.0, 0.01, 0.02, 0.03])
    covariance[0, 4] = covariance[4, 0] = 0.05
    covariance[1, 2] = covariance[2, 1] = -0.25
    belief = StateBelief(state.copy(), covariance.copy(), 0.0)
    for _ in range(4):
        belief = estimator.update(belief, None, output_t_s)
        np.testing.assert_array_equal(belief.state, state)
        np.testing.assert_array_equal(belief.covariance, covariance)
        assert not np.shares_memory(belief.state, state)
        assert not np.shares_memory(belief.covariance, covariance)
        assert estimator.last_update_diagnostics is not None
        assert not estimator.last_update_diagnostics.update_applied
    jacobian = estimator._numerical_jacobian(state, dt_s=output_t_s)
    np.testing.assert_array_equal(jacobian, np.eye(6))
    assert not np.shares_memory(jacobian, estimator._i6)


@pytest.mark.parametrize("numeric_backend", ["python", "rust"])
def test_orbit_ekf_same_epoch_measurement_still_assimilates(numeric_backend) -> None:
    estimator = OrbitEKFEstimator(
        mu_km3_s2=398600.4415,
        dt_s=1.0,
        process_noise_diag=np.full(6, 100.0),
        meas_noise_diag=np.full(6, 2.0),
        numeric_backend=numeric_backend,
    )
    state = np.array([7001.0, 2.0, -0.5, 0.01, 7.49, -0.015])
    belief = StateBelief(state.copy(), np.eye(6) * 2.0, 5.0)
    offset = np.array([0.01, -0.02, 0.03, 0.001, -0.002, 0.003])
    measurement = Measurement(vector=state + offset, t_s=5.0)
    updated = estimator.update(belief, measurement, 5.0)
    np.testing.assert_array_equal(updated.state, state + 0.5 * (measurement.vector - state))
    np.testing.assert_array_equal(updated.covariance, np.eye(6))
    assert estimator.last_update_diagnostics is not None
    assert estimator.last_update_diagnostics.update_applied
    np.testing.assert_array_equal(estimator.last_update_diagnostics.innovation_covariance, np.eye(6) * 4.0)

    partial = estimator.update(belief, Measurement(vector=np.ones(2), t_s=5.0), 5.0)
    np.testing.assert_array_equal(partial.state, state)
    np.testing.assert_array_equal(partial.covariance, belief.covariance)
    assert not estimator.last_update_diagnostics.update_applied


@pytest.mark.parametrize("numeric_backend", ["python", "rust"])
def test_orbit_ekf_zero_duration_retains_symmetrization_and_private_time_clamp(numeric_backend) -> None:
    estimator = OrbitEKFEstimator(
        mu_km3_s2=398600.4415, dt_s=1.0,
        process_noise_diag=np.ones(6), meas_noise_diag=np.ones(6),
        numeric_backend=numeric_backend,
    )
    state = np.array([7001.0, 2.0, -0.5, 0.01, 7.49, -0.015])
    covariance = np.eye(6)
    covariance[0, 1] = 0.125
    for output in (5.0, 4.0):
        predicted, propagated = estimator._predict(state, covariance, from_t_s=5.0, to_t_s=output)
        np.testing.assert_array_equal(predicted, state)
        np.testing.assert_array_equal(propagated, 0.5 * (covariance + covariance.T))


@pytest.mark.parametrize("numeric_backend", ["python", "rust"])
def test_orbit_ekf_epoch_validation_precedes_zero_duration_prediction(numeric_backend, monkeypatch) -> None:
    estimator = OrbitEKFEstimator(
        mu_km3_s2=398600.4415, dt_s=1.0,
        process_noise_diag=np.ones(6), meas_noise_diag=np.ones(6),
        numeric_backend=numeric_backend,
    )
    belief = StateBelief(np.full(6, np.nan), np.eye(6), 5.0)

    def unexpected_prediction(*args, **kwargs):
        raise AssertionError("invalid epochs must fail before prediction")

    monkeypatch.setattr(estimator, "_predict", unexpected_prediction)
    for output in (4.0, np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="output epoch must be finite and not precede"):
            estimator.update(belief, None, output)
    for epoch in (4.0, 6.0, np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="measurement epoch must lie"):
            estimator.update(belief, Measurement(vector=np.full(6, np.nan), t_s=epoch), 5.0)


@pytest.mark.parametrize("numeric_backend", ["python", "rust"])
@pytest.mark.parametrize("acceleration_mode", ["off", "numba"])
def test_orbit_ekf_zero_duration_keeps_nonfinite_state_route_behavior(
    numeric_backend, acceleration_mode, monkeypatch
) -> None:
    monkeypatch.delenv("OEL_ACCELERATION", raising=False)
    estimator = OrbitEKFEstimator(
        mu_km3_s2=398600.4415, dt_s=1.0,
        process_noise_diag=np.zeros(6), meas_noise_diag=np.ones(6),
        numeric_backend=numeric_backend,
        acceleration_mode=acceleration_mode,
    )
    if acceleration_mode == "numba" and not estimator._acceleration_enabled():
        pytest.skip("Numba route unavailable; do not count the scalar fallback as acceleration")
    state = np.array([np.nan, 2.0, -0.5, 0.01, 7.49, -0.015])
    belief = StateBelief(state, np.eye(6), 0.0)
    if numeric_backend == "rust":
        with pytest.raises(ValueError, match="must contain only finite values"):
            estimator.update(belief, None, 0.0)
    else:
        result = estimator.update(belief, None, 0.0)
        assert not np.all(np.isfinite(result.state))
        assert not np.all(np.isfinite(result.covariance))


def test_orbit_ekf_update_avoids_np_inv_and_preserves_symmetric_covariance() -> None:
    estimator = OrbitEKFEstimator(
        mu_km3_s2=398600.4418,
        dt_s=1.0,
        process_noise_diag=np.ones(6) * 1e-10,
        meas_noise_diag=np.ones(6) * 1e-6,
    )
    belief = StateBelief(
        state=np.array([7000.0, 1.0, -0.5, -0.001, 7.5460, 0.002], dtype=float),
        covariance=np.array(
            [
                [1e-3, 2e-5, 0.0, 0.0, 0.0, 0.0],
                [2e-5, 1.1e-3, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 9e-4, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1e-5, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 1.2e-5, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 8e-6],
            ],
            dtype=float,
        ),
        last_update_t_s=0.0,
    )
    measurement = Measurement(vector=belief.state + np.array([1e-3, -2e-3, 1e-3, 1e-6, -1e-6, 2e-6]), t_s=1.0)

    with patch("numpy.linalg.inv", side_effect=AssertionError("np.linalg.inv should not be used")):
        updated = estimator.update(belief, measurement, 1.0)

    assert np.allclose(updated.covariance, updated.covariance.T, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(updated.covariance) >= -1e-12)


def test_orbit_ukf_measurement_update_includes_additive_process_noise() -> None:
    estimator = OrbitUKFEstimator(
        propagator=_IdentityPropagator(),
        context=OrbitContext(mu_km3_s2=0.0, mass_kg=1.0),
        dt_s=1.0,
        process_noise_diag=np.full(6, 100.0),
        meas_noise_diag=np.ones(6),
    )
    belief = StateBelief(state=np.zeros(6), covariance=np.eye(6), last_update_t_s=0.0)

    updated = estimator.update(belief, Measurement(vector=np.zeros(6), t_s=1.0), 1.0)

    np.testing.assert_allclose(np.diag(updated.covariance), np.full(6, 101.0 / 102.0), rtol=1.0e-8)


@pytest.mark.parametrize("measurement_t_s", [-1.0, 2.0, float("nan")])
def test_orbit_ukf_rejects_measurements_outside_filter_interval(measurement_t_s: float) -> None:
    estimator = OrbitUKFEstimator(
        propagator=_IdentityPropagator(),
        context=OrbitContext(mu_km3_s2=0.0, mass_kg=1.0),
        dt_s=1.0,
        process_noise_diag=np.zeros(6),
        meas_noise_diag=np.ones(6),
    )
    belief = StateBelief(state=np.zeros(6), covariance=np.eye(6), last_update_t_s=0.0)

    with pytest.raises(ValueError, match="measurement epoch must lie"):
        estimator.update(belief, Measurement(vector=np.zeros(6), t_s=measurement_t_s), 1.0)


def test_attitude_ekf_update_avoids_np_inv_and_preserves_symmetric_covariance() -> None:
    estimator = AttitudeEKFEstimator(
        dt_s=0.1,
        inertia_kg_m2=np.diag([10.0, 12.0, 8.0]),
        process_noise_diag=np.ones(7) * 1e-8,
        meas_noise_diag=np.ones(7) * 1e-6,
    )
    belief = StateBelief(
        state=np.hstack((normalize_quaternion(np.array([1.0, 0.01, -0.02, 0.0])), np.array([0.01, -0.02, 0.03]))),
        covariance=np.eye(7) * 1e-3,
        last_update_t_s=0.0,
    )
    measurement = Measurement(
        vector=np.hstack(
            (normalize_quaternion(np.array([1.0, 0.012, -0.018, 0.002])), np.array([0.011, -0.019, 0.029]))
        ),
        t_s=0.1,
    )

    with patch("numpy.linalg.inv", side_effect=AssertionError("np.linalg.inv should not be used")):
        updated = estimator.update(belief, measurement, 0.1)

    assert np.allclose(updated.covariance, updated.covariance.T, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(updated.covariance) >= -1e-12)


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("other_rate_variance", [0.0, 1e-6])
def test_attitude_ekf_singular_innovation_keeps_precise_gyro_channels(
    backend: str, other_rate_variance: float
) -> None:
    noise = np.zeros(7)
    noise[4] = other_rate_variance  # Also exercise singular conditioning with mixed noise.
    estimator = AttitudeEKFEstimator(1.0, np.eye(3), np.zeros(7), noise, numeric_backend=backend)
    state = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    covariance = np.diag([0.0, 0.0, 0.0, 0.0, 1.0, 1e-18, 0.0])
    measured = state.copy()
    measured[5] = 1e-9
    result = estimator.update(StateBelief(state, covariance, 0.0), Measurement(measured, 0.0), 0.0)
    np.testing.assert_allclose(result.state, measured, rtol=1e-12, atol=0.0)
    assert result.covariance[5, 5] < 1e-40


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_attitude_ekf_exact_observation_fixes_quaternion_and_rates_at_sample_time(backend: str) -> None:
    estimator = AttitudeEKFEstimator(1.0, np.eye(3), np.zeros(7), np.zeros(7), numeric_backend=backend)
    prior = StateBelief(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), np.eye(7) * 0.01, 0.0)
    half_angle = np.deg2rad(0.5)
    observed = np.array([np.cos(half_angle), 0.0, np.sin(half_angle), 0.0, 0.0, 0.0, 0.0])
    measurement = Measurement(observed, 1.0)

    result = estimator.update(prior, measurement, 1.0)
    np.testing.assert_allclose(result.state, observed, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(result.covariance, np.zeros((7, 7)))

    # Antipodal packets still align to the prediction before a delayed output.
    observed[6] = 0.1
    antipodal = observed.copy()
    antipodal[:4] *= -1
    delayed = estimator.update(prior, Measurement(antipodal, 1.0), 1.5)
    expected = estimator._propagate_state(observed, dt_s=0.5)
    np.testing.assert_allclose(delayed.state, expected, rtol=0, atol=1e-14)
    assert delayed.last_update_t_s == 1.5


def test_attitude_ekf_predict_reuses_nominal_propagation_exactly() -> None:
    estimator = AttitudeEKFEstimator(
        numeric_backend="python",
        dt_s=0.1,
        inertia_kg_m2=np.diag([10.0, 12.0, 8.0]),
        process_noise_diag=np.arange(1.0, 8.0) * 1e-10,
        meas_noise_diag=np.ones(7) * 1e-6,
    )
    state = np.hstack(
        (
            normalize_quaternion(np.array([1.0, 0.01, -0.02, 0.005])),
            np.array([0.01, -0.02, 0.03]),
        )
    )
    covariance = np.diag(np.arange(1.0, 8.0) * 1e-4)
    dt_s = 0.25
    expected_state = estimator._propagate_state(state, dt_s=dt_s)
    legacy_jacobian = estimator._numerical_jacobian(state, dt_s=dt_s)
    q = np.diag(estimator.process_noise_diag) * (dt_s / estimator.dt_s)
    expected_covariance = legacy_jacobian @ covariance @ legacy_jacobian.T + q

    with patch.object(estimator, "_propagate_state", wraps=estimator._propagate_state) as propagate:
        actual_state, actual_covariance = estimator._predict(
            state,
            covariance,
            from_t_s=0.0,
            to_t_s=dt_s,
        )

    assert propagate.call_count == 8
    assert np.array_equal(actual_state, expected_state)
    assert np.array_equal(actual_covariance, expected_covariance)


def test_attitude_ekf_propagates_by_elapsed_belief_time() -> None:
    estimator = AttitudeEKFEstimator(
        dt_s=1.0,
        inertia_kg_m2=np.diag([10.0, 12.0, 8.0]),
        process_noise_diag=np.ones(7) * 1e-10,
        meas_noise_diag=np.ones(7) * 1e-6,
    )
    belief = StateBelief(
        state=np.hstack((np.array([1.0, 0.0, 0.0, 0.0], dtype=float), np.array([0.0, 0.0, 0.2], dtype=float))),
        covariance=np.eye(7) * 1e-4,
        last_update_t_s=0.0,
    )

    updated = estimator.update(belief, None, 0.25)

    expected_q = normalize_quaternion(np.array([1.0, 0.0, 0.0, 0.025], dtype=float))
    assert np.allclose(updated.state[:4], expected_q, atol=1e-10)
    assert np.isclose(updated.last_update_t_s, 0.25)


def test_attitude_ekf_updates_at_measurement_epoch_then_propagates_to_output_time() -> None:
    estimator = AttitudeEKFEstimator(
        dt_s=1.0,
        inertia_kg_m2=np.diag([10.0, 12.0, 8.0]),
        process_noise_diag=np.ones(7) * 1e-12,
        meas_noise_diag=np.ones(7) * 1e-14,
    )
    belief = StateBelief(
        state=np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float),
        covariance=np.eye(7) * 1e-9,
        last_update_t_s=0.0,
    )
    z = np.array([1.0, 0.0, 0.0, 0.0, 0.05, 0.0, 0.0], dtype=float)
    measurement = Measurement(vector=z, t_s=1.0)

    updated = estimator.update(belief, measurement, 3.0)
    expected = estimator._propagate_state(z, dt_s=2.0)

    assert updated.last_update_t_s == 3.0
    assert np.linalg.norm(updated.state[:4] - z[:4]) > 1e-4
    assert np.linalg.norm(updated.state - expected) < 1e-3


@pytest.mark.parametrize("size", [7, 9, 12, 14])
def test_joint_ekf_rejects_ambiguous_measurement_layout(size: int) -> None:
    from sim.estimation.joint_ekf import JointStateEKFEstimator

    orbit = OrbitEKFEstimator(398600.4418, 1.0, np.zeros(6), np.ones(6))
    attitude = AttitudeEKFEstimator(1.0, np.eye(3), np.zeros(7), np.ones(7))
    estimator = JointStateEKFEstimator(orbit, attitude)
    state = np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    belief = StateBelief(state, np.eye(13), 0.0)
    observed = np.zeros(size)
    observed[0] = 1.0
    with pytest.raises(ValueError, match="6 orbit states or 13 joint states"):
        estimator.update(belief, Measurement(observed, 0.0), 0.0)
    assert orbit.last_update_diagnostics is None


def test_joint_state_estimator_uses_attitude_ekf_measurement_update() -> None:
    orbit_estimator = OrbitEKFEstimator(
        mu_km3_s2=398600.4418,
        dt_s=1.0,
        process_noise_diag=np.ones(6) * 1e-10,
        meas_noise_diag=np.ones(6) * 1e-8,
    )
    estimator = JointStateEstimator(
        orbit_estimator=orbit_estimator,
        dt_s=1.0,
        inertia_kg_m2=np.diag([10.0, 12.0, 8.0]),
        attitude_process_var=1e-10,
        attitude_meas_var=1e-12,
    )
    q_initial = normalize_quaternion(np.array([1.0, 0.0, 0.0, 0.0], dtype=float))
    q_measured = normalize_quaternion(np.array([1.0, 0.05, -0.02, 0.01], dtype=float))
    state = np.hstack(
        (
            np.array([7000.0, 0.0, 0.0, 0.0, 7.546049108166282, 0.0], dtype=float),
            q_initial,
            np.array([0.0, 0.0, 0.0], dtype=float),
        )
    )
    belief = StateBelief(state=state, covariance=np.eye(13) * 1e-2, last_update_t_s=0.0)
    meas = Measurement(
        vector=np.hstack((state[:6], q_measured, np.array([0.01, -0.02, 0.03], dtype=float))),
        t_s=1.0,
    )

    with patch("numpy.linalg.inv", side_effect=AssertionError("np.linalg.inv should not be used")):
        updated = estimator.update(belief, meas, 1.0)

    assert np.linalg.norm(updated.state[6:10] - q_measured) < 1e-5
    assert np.linalg.norm(updated.state[10:13] - np.array([0.01, -0.02, 0.03])) < 1e-5
    assert np.allclose(updated.covariance, updated.covariance.T, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(updated.covariance[6:13, 6:13]) >= -1e-12)


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_joint_state_rejects_nonfinite_quaternion_before_orbit_update(invalid: float) -> None:
    orbit = OrbitEKFEstimator(398600.4418, 1.0, np.zeros(6), np.ones(6))
    estimator = JointStateEstimator(orbit, 1.0)
    state = np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0, 0.8, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0])
    belief = StateBelief(state, np.eye(13), 0.0)
    measured = state.copy()
    measured[6] = invalid
    with pytest.raises(ValueError, match="attitude measurement vector must contain finite values"):
        estimator.update(belief, Measurement(measured, 1.0), 1.0)
    assert orbit.last_update_diagnostics is None


def test_joint_state_estimator_rejects_ambiguous_partial_measurement_layout() -> None:
    estimator = JointStateEstimator(
        orbit_estimator=OrbitEKFEstimator(
            mu_km3_s2=398600.4418,
            dt_s=1.0,
            process_noise_diag=np.ones(6) * 1e-10,
            meas_noise_diag=np.ones(6) * 1e-8,
        ),
        dt_s=1.0,
    )
    belief = StateBelief(
        state=np.hstack(([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0])),
        covariance=np.eye(13),
        last_update_t_s=0.0,
    )

    with pytest.raises(ValueError, match="6 orbit states or 13 joint states"):
        estimator.update(belief, Measurement(vector=np.zeros(9), t_s=1.0), 1.0)


@pytest.mark.parametrize("index", [(0, 6), (6, 0)])
def test_joint_filters_reject_nan_between_orbit_and_attitude_blocks(index: tuple[int, int]) -> None:
    from sim.estimation.joint_ekf import JointStateEKFEstimator

    orbit = OrbitEKFEstimator(398600.4418, 1.0, np.zeros(6), np.ones(6))
    attitude = AttitudeEKFEstimator(1.0, np.eye(3), np.zeros(7), np.ones(7))
    state = np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    covariance = np.eye(13)
    covariance[index] = np.nan
    for estimator in (JointStateEstimator(orbit, 1.0), JointStateEKFEstimator(orbit, attitude)):
        with pytest.raises(ValueError, match="orbit-attitude cross covariance"):
            estimator.update(StateBelief(state, covariance, 0.0), None, 1.0)


def test_joint_state_estimator_rejects_cross_covariance_it_cannot_propagate() -> None:
    estimator = JointStateEstimator(
        orbit_estimator=OrbitEKFEstimator(
            mu_km3_s2=398600.4418,
            dt_s=1.0,
            process_noise_diag=np.ones(6) * 1e-10,
            meas_noise_diag=np.ones(6) * 1e-8,
        ),
        dt_s=1.0,
    )
    covariance = np.eye(13)
    covariance[0, 6] = covariance[6, 0] = 0.1
    belief = StateBelief(
        state=np.hstack(([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0])),
        covariance=covariance,
        last_update_t_s=0.0,
    )

    with pytest.raises(ValueError, match="does not support orbit-attitude cross covariance"):
        estimator.update(belief, None, 1.0)


def test_orbit_ukf_update_avoids_np_inv_and_preserves_symmetric_covariance() -> None:
    estimator = OrbitUKFEstimator(
        propagator=OrbitPropagator(),
        context=OrbitContext(mu_km3_s2=398600.4418, mass_kg=100.0),
        dt_s=1.0,
        process_noise_diag=np.ones(6) * 1e-10,
        meas_noise_diag=np.ones(6) * 1e-6,
    )
    belief = StateBelief(
        state=np.array([7000.0, 0.5, -0.2, -0.001, 7.5458, 0.001], dtype=float),
        covariance=np.eye(6) * 1e-3,
        last_update_t_s=0.0,
    )
    measurement = Measurement(vector=belief.state + np.array([2e-3, -1e-3, 1e-3, 2e-6, -1e-6, 1e-6]), t_s=1.0)

    with patch("numpy.linalg.inv", side_effect=AssertionError("np.linalg.inv should not be used")):
        updated = estimator.update(belief, measurement, 1.0)

    assert np.allclose(updated.covariance, updated.covariance.T, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(updated.covariance) >= -1e-12)


def test_orbit_ukf_propagates_by_elapsed_belief_time() -> None:
    propagator = _RecordingPropagator()
    estimator = OrbitUKFEstimator(
        propagator=propagator,
        context=OrbitContext(mu_km3_s2=398600.4418, mass_kg=100.0),
        dt_s=1.0,
        process_noise_diag=np.ones(6) * 1e-10,
        meas_noise_diag=np.ones(6) * 1e-6,
    )
    belief = StateBelief(
        state=np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0], dtype=float),
        covariance=np.eye(6) * 1e-3,
        last_update_t_s=10.0,
    )

    updated = estimator.update(belief, None, 12.5)

    assert propagator.calls
    assert all(np.isclose(dt, 2.5) for dt in propagator.calls)
    assert np.isclose(updated.last_update_t_s, 12.5)


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("wrapper", ["joint_ekf", "joint_state"])
@pytest.mark.parametrize("size", [6, 13])
def test_joint_rejection_preserves_pending_orbit_recovery(backend, wrapper, size):
    from sim.estimation.innovation_recovery import InnovationRecoveryConfig
    from sim.estimation.joint_ekf import JointStateEKFEstimator

    def make_filter():
        orbit = OrbitEKFEstimator(
            0.0, 1.0, np.zeros(6), np.full(6, 1e-8), numeric_backend=backend,
            innovation_recovery=InnovationRecoveryConfig(enabled=True),
        )
        if wrapper == "joint_state":
            return JointStateEstimator(orbit, 1.0, attitude_numeric_backend=backend)
        attitude = AttitudeEKFEstimator(1.0, np.eye(3), np.zeros(7), np.full(7, 1e-6), numeric_backend=backend)
        return JointStateEKFEstimator(orbit, attitude)

    state = np.zeros(13)
    state[0], state[6] = 7000.0, 1.0
    initial = StateBelief(state, np.eye(13) * 1e-8, 0.0)
    observed = state.copy()
    observed[1] = 1.0
    first = Measurement(observed, 1.0)
    second = Measurement(observed[:size], 2.0)
    clean, retry = make_filter(), make_filter()
    expected = clean.update(clean.update(initial, first, 1.0), second, 2.0)
    held = retry.update(initial, first, 1.0)
    pending = retry.orbit_estimator.last_update_diagnostics
    assert pending.recovery_diagnostics.action == "held"

    invalid = held.covariance.copy()
    invalid[6, 6] = -1.0
    with pytest.raises(ValueError, match="belief covariance"):
        retry.update(StateBelief(held.state, invalid, 1.0), second, 2.0)
    assert retry.orbit_estimator.last_update_diagnostics is pending
    bad = observed.copy()
    bad[10] = np.nan
    with pytest.raises(ValueError, match="attitude measurement"):
        retry.update(held, Measurement(bad, 2.0), 2.0)
    assert retry.orbit_estimator.last_update_diagnostics is pending

    actual = retry.update(held, second, 2.0)
    np.testing.assert_array_equal(actual.state, expected.state)
    np.testing.assert_array_equal(actual.covariance, expected.covariance)
    decision = retry.orbit_estimator.last_update_diagnostics.recovery_diagnostics
    assert decision == clean.orbit_estimator.last_update_diagnostics.recovery_diagnostics
    assert decision.action == "reinitialized"


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("angle,sign", [(0.0, 1.0), (0.7, -1.0)])
def test_attitude_ekf_exact_orientation_conditions_noisy_rates(backend, angle, sign) -> None:
    q = np.array([np.cos(angle), 0.0, 0.0, np.sin(angle)])
    prior = StateBelief(np.r_[q, np.zeros(3)], np.eye(7) * 0.01, 0.0)
    half = np.deg2rad(0.5)
    # Body +Y rotation from the prior. Also exercise the antipodal measurement.
    observed = np.cos(half) * q + np.sin(half) * np.array([0.0, -q[3], q[0], 0.0])
    measurement = Measurement(np.r_[sign * observed, np.zeros(3)], 1.0)
    gyro_variance = 1.0e-7
    noise = np.r_[np.zeros(4), np.full(3, gyro_variance)]
    filt = AttitudeEKFEstimator(1.0, np.eye(3), np.zeros(7), noise, numeric_backend=backend)
    result = filt.update(prior, measurement, 1.0)

    # At zero spin each tangent component advances by 0.5 * rate.
    # Conditioning that component gives rate gain 0.005 / 0.0125 and
    # variance 0.01 - 0.005**2 / 0.0125 before the noisy gyro update.
    weight = gyro_variance / (0.008 + gyro_variance)
    np.testing.assert_allclose(result.state[:4], observed, atol=2e-15, rtol=0.0)
    np.testing.assert_allclose(result.state[4:], [0.0, 0.4 * np.sin(half) * weight, 0.0], atol=1e-13, rtol=0.0)
    np.testing.assert_array_equal(result.covariance[:4], 0.0)
    np.testing.assert_allclose(result.covariance[4:, 4:], np.eye(3) * (0.008 * weight), atol=1e-16, rtol=0.0)
    delayed = filt.update(prior, measurement, 1.25)
    advanced = filt.update(result, None, 1.25)
    np.testing.assert_allclose(delayed.state, advanced.state, atol=1e-15, rtol=0.0)
    np.testing.assert_allclose(delayed.covariance, advanced.covariance, atol=1e-15, rtol=0.0)

    # With Q=0 the next exact attitude observes all remaining rate
    # uncertainty. No negative roundoff may invalidate the third update.
    for epoch in (2.0, 3.0):
        result = filt.update(result, Measurement(measurement.vector, epoch), epoch)
        np.testing.assert_array_equal(result.covariance, np.zeros((7, 7)))


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("attitude_variance", [0.0, 1e-20])
def test_attitude_ekf_exact_orientation_and_tiny_independent_gyro_noise(backend, attitude_variance):
    prior = StateBelief(
        np.array([1., 0., 0., 0., 0., 0., 0.]),
        np.diag([attitude_variance] * 4 + [0.01] * 3),
        0.0,
    )
    half = np.deg2rad(0.5)
    z = np.array([np.cos(half), 0., np.sin(half), 0., 0., 0., 0.])
    noise = np.r_[np.zeros(4), 1e-7, 1e-20, 1e-10]
    filt = AttitudeEKFEstimator(1.0, np.eye(3), np.zeros(7), noise, numeric_backend=backend)
    result = filt.update(prior, Measurement(z, 1.0), 1.0)

    # Propagated tangent = initial tangent + 0.5 * rate. Avoid
    # subtracting nearly equal variances to form the analytic check.
    total = attitude_variance + 0.25 * 0.01
    conditioned = 0.01 * attitude_variance / total
    weight = noise[5] / (conditioned + noise[5])
    assert result.state[5] == pytest.approx(0.005 / total * np.sin(half) * weight, abs=1e-13)
    assert result.covariance[5, 5] == pytest.approx(conditioned * weight, rel=1e-10, abs=1e-35)


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_attitude_ekf_exact_orientation_preserves_uncorrelated_rate_update(backend):
    x = np.array([1., 0., 0., 0., 0., 0., 0.])
    prior = StateBelief(x, np.diag([0.01] * 4 + [0., 0.01, 0.04]), 0.0)
    z = np.array([0.8, 0., 0.6, 0., 0.03, 0.04, 0.01])
    noise = np.r_[np.zeros(4), 0.01, 0.03, 0.01]
    filt = AttitudeEKFEstimator(1.0, np.eye(3), np.zeros(7), noise, numeric_backend=backend)
    result = filt.update(prior, Measurement(z, 0.0), 0.0)
    np.testing.assert_allclose(result.state[4:], [0., 0.01, 0.008], rtol=0., atol=1e-15)
    np.testing.assert_allclose(result.covariance[4:, 4:], np.diag([0., 0.0075, 0.008]), rtol=0., atol=1e-15)

    # A rank-one rate prior must retain its fixed component ratios even
    # when adding the gyro variance would not change its diagonal in float64.
    direction = np.array([0.1, 0.2, 0.3])
    covariance = np.zeros((7, 7))
    covariance[4:, 4:] = np.outer(direction, direction)
    noise = np.r_[np.zeros(4), np.full(3, 1e-20)]
    filt = AttitudeEKFEstimator(1.0, np.eye(3), np.zeros(7), noise, numeric_backend=backend)
    result = filt.update(StateBelief(x, covariance, 0.0), Measurement(z, 0.0), 0.0)
    expected = direction * (direction @ z[4:]) / (direction @ direction + noise[4])
    np.testing.assert_allclose(result.state[4:], expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("spin", [0.0, 0.6])
def test_attitude_ekf_exact_orientation_preserves_cancelling_tangent(backend, spin):
    from sim.utils.quaternion import omega_matrix

    axis = np.array([0., 0., 1.]) if spin == 0. else np.array([2., -1., 2.]) / 3.
    q = np.array([1., 0., 0., 0.]) if spin == 0. else normalize_quaternion(np.array([.9, .1, -.2, .3]))
    x = np.r_[q, spin * axis]
    # For a one-second Euler step the half-angle advances by atan(spin / 2).
    # A unit tangent and this correlated rate change therefore cancel exactly.
    slope = -2. * (1. + (spin / 2.) ** 2)
    direction = np.r_[omega_matrix(axis) @ q, slope * axis]
    prior = StateBelief(x, .01 * np.outer(direction, direction), 0.)
    noise = np.r_[np.zeros(4), np.full(3, .01)]
    filt = AttitudeEKFEstimator(1., np.eye(3), np.zeros(7), noise, numeric_backend=backend)
    z = filt._propagate_state(x)
    z[4:] += .1 * axis
    updated = filt.update(prior, Measurement(z, 1.), 1.)
    weight = slope**2 / (1. + slope**2)
    np.testing.assert_allclose(updated.state[4:], (spin + .1 * weight) * axis, atol=1e-14, rtol=0.)
    np.testing.assert_allclose(updated.covariance[4:, 4:], .01 * weight * np.outer(axis, axis), atol=1e-15, rtol=0.)


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_attitude_ekf_exact_tiny_gyro_determines_correlated_rate(backend):
    x = np.r_[1., np.zeros(6)]
    covariance = np.diag([.01] * 4 + [0., 0., .01])
    direction = np.array([1e-16, .1])
    covariance[4:6, 4:6] = np.outer(direction, direction)
    z = x.copy()
    z[4] = direction[0]  # One standard deviation, observed exactly.
    noise = np.r_[np.zeros(5), .01, .01]
    filt = AttitudeEKFEstimator(1., np.eye(3), np.zeros(7), noise, numeric_backend=backend)
    result = filt.update(StateBelief(x, covariance, 0.), Measurement(z, 0.), 0.)
    assert result.state[5] == pytest.approx(direction[1], abs=1e-14)
    assert result.covariance[5, 5] < 1e-28


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_attitude_ekf_constraint_derivative_matches_general_inertia(backend):
    inertia = np.array([[9., .8, -.4], [.8, 11., .6], [-.4, .6, 7.]])
    x = np.array([.87, -.1, .2, .4, .3, -.2, .1])
    filt = AttitudeEKFEstimator(.37, inertia, np.zeros(7), np.r_[np.zeros(4), np.ones(3)], numeric_backend=backend)
    q = filt._propagate_state(x)[:4]
    tangent = np.eye(7)
    tangent[:4, :4] -= np.outer(q, q)
    step = 1e-5
    reference = np.column_stack([
        (filt._propagate_state(x + dx) - filt._propagate_state(x - dx)) / (2 * step)
        for dx in step * np.eye(7)
    ])
    np.testing.assert_allclose(tangent @ filt._constraint_transition(x, .37), reference, rtol=0., atol=2e-10)


def test_attitude_ekf_missing_native_constraint_derivative_fails_closed():
    from sim.rust_attitude_ekf_backend import constraint_transition

    with patch("sim.rust_attitude_ekf_backend._context", return_value=object()):
        with pytest.raises(RuntimeError, match="AttitudeEKFContext.constraint_transition"):
            constraint_transition(np.r_[1., np.zeros(6)], np.eye(3), 1.)


@pytest.mark.parametrize("shape", [(1, 7), (7, 1)])
def test_attitude_ekf_native_exact_orientation_accepts_reshaped_state(shape):
    # The native predictor accepts any array containing seven state values.
    x = np.r_[1., np.zeros(6)]
    measurement = Measurement(x.copy(), 1.)
    noise = np.r_[np.zeros(4), np.full(3, .01)]
    filt = AttitudeEKFEstimator(1., np.eye(3), np.zeros(7), noise, numeric_backend="rust")
    expected = filt.update(StateBelief(x, np.eye(7), 0.), measurement, 1.)
    result = filt.update(StateBelief(x.reshape(shape), np.eye(7), 0.), measurement, 1.)
    np.testing.assert_array_equal(result.state, expected.state)
    np.testing.assert_array_equal(result.covariance, expected.covariance)


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("gyro", [0., 1e-18])
def test_attitude_ekf_redundant_constraints_keep_unscaled_least_squares(backend, gyro):
    x = np.r_[1., np.zeros(6)]
    direction = np.array([0., 1e-8, 1., 0., 0., 0., 1.])
    independent = np.array([0., 0., 0., 0., gyro, .1, 0.])
    covariance = .01 * np.outer(direction, direction) + np.outer(independent, independent)
    prior = StateBelief(x, covariance, 0.)
    noise = np.r_[np.zeros(5), .01, .01]
    filt = AttitudeEKFEstimator(1., np.eye(3), np.zeros(7), noise, numeric_backend=backend)
    # The prior only permits X and Y tangent changes in a fixed ratio.
    # An incompatible exact X observation still fixes the orientation.
    z = x.copy()
    z[1] = 1e-4
    z[4] = gyro
    result = filt.update(prior, Measurement(z, 0.), 0.)
    expected = direction[1] * normalize_quaternion(z[:4])[1] / (1. + direction[1] ** 2)
    np.testing.assert_allclose(result.state[:4], normalize_quaternion(z[:4]))
    assert result.state[5] == pytest.approx(.1 if gyro else 0., abs=1e-13)
    assert result.state[6] == pytest.approx(expected, rel=1e-6, abs=1e-18)


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("orientation_prior,gyro_variance", [(.01, 1e-7), (0., 1e-20)])
def test_positive_orientation_noise_conditions_tangent_without_radial_rate(
    backend, orientation_prior, gyro_variance,
):
    state = np.r_[1., np.zeros(6)]
    prior = StateBelief(state, np.diag([orientation_prior] * 4 + [.01] * 3), 0.)
    half_angle = np.pi / 360
    z = np.r_[np.cos(half_angle), 0., np.sin(half_angle), 0., np.zeros(3)]
    variance = 1e-20
    noise = np.r_[np.full(4, variance), np.full(3, gyro_variance)]
    filt = AttitudeEKFEstimator(1., np.eye(3), np.zeros(7), noise, numeric_backend=backend)
    out = filt.update(prior, Measurement(z, 1.), 1.)

    # For this Euler step q_y' = q_y + .5 * rate_y to first order.
    # Integrate out q_y. Its prior variance adds to the observation noise.
    effective = orientation_prior + variance
    posterior = 1. / (100. + .25 / effective + 1. / gyro_variance)
    mean = posterior * .5 * np.sin(half_angle) / effective
    np.testing.assert_allclose(out.state[4:], [0., mean, 0.], atol=1e-15, rtol=1e-10)
    np.testing.assert_allclose(out.covariance[4:, 4:] / posterior, np.eye(3), atol=1e-12, rtol=1e-10)
    assert out.covariance[2, 2] > 0.


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("variance", [1e-20, 1e-6])
def test_positive_orientation_noise_keeps_cancelling_rate_uncertainty(backend, variance):
    from sim.utils.quaternion import omega_matrix

    axis = np.array([2., -1., 2.]) / 3.
    q = normalize_quaternion(np.array([.9, .1, -.2, .3]))
    spin = .6
    slope = -2. * (1. + (spin / 2.) ** 2)
    direction = np.r_[omega_matrix(axis) @ q, slope * axis]
    x = np.r_[q, spin * axis]
    prior = StateBelief(x, .01 * np.outer(direction, direction), 0.)
    noise = np.r_[np.full(4, variance), np.full(3, .01)]
    filt = AttitudeEKFEstimator(1., np.eye(3), np.zeros(7), noise, numeric_backend=backend)
    z = filt._propagate_state(x)
    # The orientation has zero linear sensitivity along the prior direction.
    z[:4] = normalize_quaternion(z[:4] + 1e-4 * omega_matrix(axis) @ z[:4])
    z[4:] += .1 * axis
    out = filt.update(prior, Measurement(z, 1.), 1.)
    weight = slope**2 / (1. + slope**2)
    np.testing.assert_allclose(out.state[4:], (spin + .1 * weight) * axis, atol=1e-14, rtol=0.)
    np.testing.assert_allclose(out.covariance[4:, 4:], .01 * weight * np.outer(axis, axis), atol=1e-15, rtol=0.)
    # The returned covariance must remain usable on the next call.
    filt.update(out, None, 1.0)


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("gyro", [[0., 1e-7, 1e-7], [1e-7, 0., 0.], [0., 0., 0.]])
def test_positive_orientation_noise_respects_exact_gyro_axes(backend, gyro):
    state = np.r_[1., np.zeros(6)]
    prior = StateBelief(state, np.eye(7) * .01, 0.)
    noise = np.r_[np.full(4, 1e-20), gyro]
    filt = AttitudeEKFEstimator(1., np.eye(3), np.zeros(7), noise, numeric_backend=backend)
    half_angle = np.pi / 360
    z = np.r_[np.cos(half_angle), 0., np.sin(half_angle), 0., .03, -.02, .01]
    out = filt.update(prior, Measurement(z, 1.), 1.)

    # For independent axes at rest, first condition the rate on the
    # orientation, then combine with each gyro, including exact readings.
    orientation_only = .005 * z[1:4] / .0125
    variance = .01 * .01 / .0125
    weight = np.asarray(gyro) / (variance + np.asarray(gyro))
    expected = weight * orientation_only + (1. - weight) * z[4:]
    np.testing.assert_allclose(out.state[4:], expected, rtol=0., atol=1e-14)
    np.testing.assert_allclose(out.covariance[4:, 4:], np.diag(variance * weight), atol=1e-19)
    delayed = filt.update(prior, Measurement(np.r_[-z[:4], z[4:]], 1.), 1.25)
    split = filt.update(out, None, 1.25)
    np.testing.assert_allclose(delayed.state, split.state, atol=1e-15)
    np.testing.assert_allclose(delayed.covariance, split.covariance, atol=1e-20)


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_small_positive_process_and_measurement_noise_retain_radial_variance(backend):
    state = np.r_[1., np.zeros(6)]
    prior = StateBelief(state, np.eye(7) * .01, 0.)
    process = np.r_[np.full(4, 3e-20), np.zeros(3)]
    noise = np.r_[np.full(4, 1e-20), np.full(3, 1e-7)]
    filt = AttitudeEKFEstimator(1., np.eye(3), process, noise, numeric_backend=backend)
    half_angle = np.pi / 360
    z = np.r_[np.cos(half_angle), 0., np.sin(half_angle), 0., np.zeros(3)]
    out = filt.update(prior, Measurement(z, 1.), 1.)

    # At rest, the radial prior comes only from process noise. The radial
    # gain is 3/4. The gyro sees only the independent tangent observation.
    mean = .005 * np.sin(half_angle) / .0125 * 1e-7 / (.008 + 1e-7)
    np.testing.assert_allclose(out.state[4:], [0., mean, 0.], rtol=1e-10, atol=1e-15)
    assert out.covariance[0, 0] == pytest.approx(.75e-20, rel=1e-12, abs=1e-35)
    np.testing.assert_allclose(out.covariance[0, 1:], 0., atol=1e-30)
    expected = normalize_quaternion([1. + .75 * (z[0] - 1.), 0., z[2], 0.])
    np.testing.assert_allclose(out.state[:4], expected, rtol=0., atol=1e-14)


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("variance", [1.8626451492293746e-10, np.nextafter(1.8626451492293746e-10, np.inf), 1.e-6])
def test_isotropic_attitude_measurement_has_no_radial_rate_at_solver_boundary(backend, variance):
    state = np.r_[1., np.zeros(6)]
    prior = StateBelief(state, np.eye(7) * .01, 0.)
    noise = np.r_[np.full(4, variance), np.full(3, .01)]
    filt = AttitudeEKFEstimator(1., np.eye(3), np.zeros(7), noise, numeric_backend=backend)
    half_angle = np.pi / 360
    z = np.r_[np.cos(half_angle), 0., np.sin(half_angle), 0., np.zeros(3)]
    out = filt.update(prior, Measurement(z, 1.), 1.)
    effective = .01 + variance
    posterior = 1. / (200. + .25 / effective)
    mean = posterior * .5 * np.sin(half_angle) / effective
    np.testing.assert_allclose(out.state[4:], [0., mean, 0.], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(out.covariance[4:, 4:], posterior * np.eye(3), atol=1e-16, rtol=1e-12)


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("scale", [1., .22, -.22])
@pytest.mark.parametrize("cross", [.005, .0099, .00999])
def test_exact_rate_constraint_does_not_create_tangent_information(backend, cross, scale):
    state = np.r_[1., np.zeros(6)]
    p = np.eye(7) * .01
    p[2, 4] = p[4, 2] = .01
    p[2, 5] = p[5, 2] = p[4, 5] = p[5, 4] = cross
    p[4, :] *= scale
    p[:, 4] *= scale
    prior = StateBelief(state, p, 0.)
    noise = np.r_[np.full(4, 1e-20), 0., .01, .01]
    filt = AttitudeEKFEstimator(1., np.eye(3), np.zeros(7), noise, numeric_backend=backend)
    half_angle = np.pi / 360
    z = np.r_[np.cos(half_angle), 0., np.sin(half_angle), 0., np.zeros(3)]
    out = filt.update(prior, Measurement(z, 0.), 0.)
    # The prior locks the y quaternion component to the exact x gyro.
    # No tangent sensitivity remains along y after applying that constraint.
    np.testing.assert_allclose(out.state, state, rtol=0., atol=1e-14)
    remaining = .01 - cross**2 / .01
    assert out.covariance[5, 5] == pytest.approx(.01 * remaining / (.01 + remaining), rel=1e-11)


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("scale", [1., .7, -.7])
@pytest.mark.parametrize("cross", [.005, .0099, .00999])
def test_isotropic_noise_does_not_observe_unsupported_tangent_difference(backend, cross, scale):
    state = np.r_[1., np.zeros(6)]
    p = np.eye(7) * .01
    p[1, 2] = p[2, 1] = .01
    p[1, 5] = p[5, 1] = p[2, 5] = p[5, 2] = cross
    p[1, :] *= scale
    p[:, 1] *= scale
    prior = StateBelief(state, p, 0.)
    noise = np.r_[np.full(4, 1e-20), np.full(3, .01)]
    filt = AttitudeEKFEstimator(1., np.eye(3), np.zeros(7), noise, numeric_backend=backend)
    half_angle = np.pi / 360
    z = np.r_[np.cos(half_angle), 0., np.sin(half_angle), 0., np.zeros(3)]
    out = filt.update(prior, Measurement(z, 0.), 0.)
    # The observations see one tangent component through [scale, 1].
    # Condition the correlated y rate, then weight it against its gyro.
    remaining = .01 - cross**2 / .01
    expected = z[2] * cross / ((1. + scale**2) * (.01 + remaining))
    np.testing.assert_allclose(out.state[4:], [0., expected, 0.], rtol=1e-11, atol=1e-15)


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_dependent_attitude_observations_ignore_the_unobservable_combination(backend):
    state = np.r_[1., np.zeros(6)]
    p = np.eye(7) * .01
    p[5, 2] = p[2, 5] = .00999
    p[3] = .7 * p[1] + .6 * p[2]
    p[:, 3] = .7 * p[:, 1] + .6 * p[:, 2]
    noise = np.r_[np.full(4, 1e-20), np.full(3, .01)]
    filt = AttitudeEKFEstimator(1., np.eye(3), np.zeros(7), noise, numeric_backend=backend)
    half_angle = np.pi / 360
    z = np.r_[np.cos(half_angle), 0., np.sin(half_angle), 0., np.zeros(3)]
    out = filt.update(StateBelief(state, p, 0.), Measurement(z, 0.), 0.)
    # Orthogonal projection onto the plane q_z = .7 q_x + .6 q_y.
    resolved_y = z[2] * (1. + .7**2) / (1. + .7**2 + .6**2)
    expected = resolved_y * .999 / (2. - .999**2)
    np.testing.assert_allclose(out.state[4:], [0., expected, 0.], rtol=1e-11, atol=1e-15)


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("independent_block", [False, True])
def test_dependent_tangents_keep_independent_tiny_rate_column(backend, independent_block):
    p = np.diag([0., .01, .01, 0., 1e-20, 0., 0.])
    p[1, 2] = p[2, 1] = .01
    if independent_block:
        # This nearly singular z block carries no information about x.
        p[3, 3] = p[6, 6] = .01
        p[3, 6] = p[6, 3] = .01 * (1. - 1e-12)
    prior = StateBelief(np.r_[1., np.zeros(6)], p, 0.)
    noise = np.r_[np.full(4, 1e-24), np.full(3, .01)]
    filt = AttitudeEKFEstimator(1., np.eye(3), np.zeros(7), noise, numeric_backend=backend)
    z = np.r_[np.cos(np.pi / 360), 0., np.sin(np.pi / 360), 0., np.zeros(3)]
    out = filt.update(prior, Measurement(z, 1.), 1.)
    # The x minus y observation cancels the common initial tangent.
    # A half-second of the tiny x rate remains, with twice the noise.
    weight = 1. / (1. + 8e-4)
    assert out.state[4] == pytest.approx(-2. * z[2] * weight, rel=1e-7)
    assert out.covariance[4, 4] == pytest.approx(8e-24 * weight, rel=1e-7, abs=1e-30)


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_dependent_tangents_preserve_short_step_rate_sensitivity(backend):
    p = np.diag([0., .01, .01, 0., .01, 0., 0.])
    p[1, 2] = p[2, 1] = .01
    prior = StateBelief(np.r_[1., np.zeros(6)], p, 0.)
    noise = np.r_[np.full(4, 1e-24), np.full(3, .01)]
    filt = AttitudeEKFEstimator(1., np.eye(3), np.zeros(7), noise, numeric_backend=backend)
    z = np.r_[1., 0., 1e-11, 0., np.zeros(3)]
    out = filt.update(prior, Measurement(z, 1e-9), 1e-9)
    # The prior and gyro each contribute precision 100. The tangent
    # difference observes half the elapsed time times the x rate.
    precision = 200. + (5e-10)**2 / (2e-24)
    assert out.state[4] == pytest.approx(-5e-10 * z[2] / (2e-24 * precision), rel=1e-6)
    assert out.covariance[4, 4] == pytest.approx(1. / precision, rel=1e-6)


def test_attitude_prior_root_distinguishes_diagonal_and_correlated_seven_entry_priors():
    diagonal = np.diag([1e-24, 4., 9., 16., 25., 36., 49.])
    correlated = np.diag([0., 4., 9., 16., 25., 36., 0.])
    correlated[1, 2] = correlated[2, 1] = 6.
    for covariance, rank in ((diagonal, 7), (correlated, 4)):
        original = covariance.copy()
        root, pivots = AttitudeEKFEstimator._prior_root(covariance)
        np.testing.assert_array_equal(covariance, original)
        assert root.shape == (7, rank)
        assert pivots.shape == (rank,)
        np.testing.assert_allclose(root @ root.T, original, atol=0., rtol=1e-14)
