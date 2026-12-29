"""Deep-space covariance transport, empirical acceleration and consider controls."""

from __future__ import annotations

import numpy as np
import pytest

from sim.dynamics.orbit.accelerations import OrbitContext
from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
from sim.dynamics.orbit.propagator import OrbitPropagator
from sim.estimation.augmented_dynamics import AugmentedONPDynamics
from sim.estimation.deep_space_covariance import (
    JointTrackingUpdate,
    MultiArcCovariance,
    calibrate_onp_process_noise,
    combine_uncertainty_budget,
    discretize_process_noise_history,
    estimate_empirical_acceleration,
    estimate_empirical_acceleration_from_onp,
    onp_transition_history,
    propagate_multi_arc_covariance,
    smooth_covariance_chain,
    solve_joint_tracking_update,
)
from sim.estimation.process_noise_calibration import PhysicalNoiseComponent, ProcessNoiseModel


def _onp_dynamics(*, spectral_density=(0.0, 0.0, 0.0)):
    return AugmentedONPDynamics(
        propagator=OrbitPropagator(model="two_body", numeric_backend="python", integrator="rk4"),
        context=OrbitContext(EARTH_MU_KM3_S2, 100.0),
        environment={},
        step_s=5.0,
        acceleration_spectral_density=spectral_density,
    )


def _onp_state():
    return np.asarray([7000.0, 0.0, 0.0, 0.0, 7.5, 1.0])


def test_process_noise_history_delegates_named_van_loan_model():
    model = ProcessNoiseModel(
        ("vx_km_s", "vy_km_s", "vz_km_s"),
        (PhysicalNoiseComponent("drag", "drag", ("vx_km_s", "vy_km_s", "vz_km_s"), 2.0e-6, direction=(1.0, 0.0, 0.0)),),
    )
    jacobians = np.zeros((2, 3, 3))
    jacobians[:, 0, 1] = 1.0
    result = discretize_process_noise_history(
        model,
        [0.5, 1.0],
        states=np.zeros((2, 3)),
        epochs_s=[10.0, 11.0],
        dynamics_jacobians=jacobians,
    )
    assert result.shape == (2, 3, 3)
    np.testing.assert_allclose(
        result[1], model.discrete_covariance(1.0, state=np.zeros(3), epoch_s=11.0, dynamics_jacobian=jacobians[1])
    )
    assert result[0, 0, 0] > 0.0
    with pytest.raises(ValueError, match="strictly increasing"):
        discretize_process_noise_history(
            model,
            [0.5, 1.0],
            states=np.zeros((2, 3)),
            epochs_s=[11.0, 10.0],
            dynamics_jacobians=jacobians,
        )


def test_multi_arc_transport_preserves_events_boundaries_and_cross_time_blocks():
    transitions = np.asarray([[[1.0]], [[2.0]], [[1.0]]])
    process = np.asarray([[[0.5]], [[0.0]], [[0.25]]])
    events = np.zeros((4, 1, 1))
    events[2, 0, 0] = 0.75
    result = propagate_multi_arc_covariance(
        np.asarray([[1.0]]),
        transitions,
        process,
        arc_ids=("a", "a", "b", "b"),
        event_covariances=events,
        boundary_process_covariances={2: np.asarray([[0.25]])},
    )
    # P0=1, P1=1^2*1+.5=1.5, P2=2^2*1.5+.75+.25=7, P3=7+.25.
    np.testing.assert_allclose(result.covariances[:, 0, 0], [1.0, 1.5, 7.0, 7.25])
    np.testing.assert_allclose(result.cross_covariances[1, 3], [[3.0]])
    assert result.arc_ids == ("a", "a", "b", "b")
    assert result.arc_ranges == {"a": (0, 2), "b": (2, 4)}
    with pytest.raises(ValueError, match="event covariance"):
        propagate_multi_arc_covariance(
            np.asarray([[1.0]]),
            np.asarray([[[1.0]]]),
            event_covariances=np.asarray([[[0.0]], [[-0.1]]]),
        )


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_multi_arc_rejects_one_sided_process_cross_term(backend):
    process = np.eye(3)
    process[0, 1] = 0.8
    with pytest.raises(ValueError, match="process covariance.*symmetric"):
        propagate_multi_arc_covariance(np.eye(3), np.eye(3)[None], process[None], numeric_backend=backend)


def test_multi_arc_cross_blocks_preserve_tolerance_and_error_order():
    covariance = np.stack([np.eye(2)] * 3)
    cross = np.zeros((3, 3, 2, 2), order="F")
    for i in range(3):
        cross[i, i] = covariance[i]
    cross[0, 2, 0, 1] = cross[2, 0, 1, 0] = 0.25

    def history():
        return MultiArcCovariance(covariance, covariance, ("a",) * 3, {"a": (0, 3)}, cross)

    assert history().cross_covariances is cross
    cross[2, 0, 0, 1] = 1e-10
    assert history().cross_covariances[2, 0, 0, 1] == 1e-10
    cross[2, 0, 0, 1] = np.nextafter(1e-10, np.inf)
    cross[1, 1, 0, 0] += 2e-12
    # Row zero's symmetry violation precedes row one's bad diagonal.
    with pytest.raises(ValueError, match="must be block symmetric"):
        history()
    cross[2, 0, 0, 1] = 0.0
    with pytest.raises(ValueError, match="diagonal blocks must equal"):
        history()


def test_multi_arc_rejects_noncontiguous_arc_identity():
    with pytest.raises(ValueError, match="contiguous"):
        propagate_multi_arc_covariance(
            np.eye(1),
            np.asarray([[[1.0]], [[1.0]]]),
            arc_ids=("a", "b", "a"),
        )


def test_rts_covariance_smoothing_stops_at_arc_boundary():
    filtered = np.asarray([[[4.0]], [[3.0]], [[2.0]], [[1.0]]])
    predicted = np.asarray([[[4.0]], [[5.0]], [[4.0]], [[3.0]]])
    transitions = np.ones((3, 1, 1))
    stopped = smooth_covariance_chain(filtered, predicted, transitions, arc_ids=("a", "a", "b", "b"))
    crossed = smooth_covariance_chain(
        filtered, predicted, transitions, arc_ids=("a", "a", "b", "b"), smooth_across_arc_boundaries=True
    )
    assert stopped[1, 0, 0] == pytest.approx(3.0)
    assert stopped[0, 0, 0] < filtered[0, 0, 0]
    assert crossed[1, 0, 0] < stopped[1, 0, 0]


def test_composite_budget_includes_consider_cross_process_and_maneuver_terms():
    result = combine_uncertainty_budget(
        np.eye(2),
        consider_sensitivity=np.asarray([[2.0], [0.0]]),
        consider_covariance=np.asarray([[0.5]]),
        state_consider_cross_covariance=np.asarray([[0.1], [0.0]]),
        process_covariance=np.eye(2) * 0.2,
        maneuver_covariance=np.diag([0.3, 0.4]),
        parameter_names=("density_scale",),
    )
    expected = np.diag([1.0, 1.0]) + np.diag([2.0, 0.0]) + np.asarray([[0.4, 0.0], [0.0, 0.0]])
    expected += np.eye(2) * 0.2 + np.diag([0.3, 0.4])
    np.testing.assert_allclose(result["total_covariance"], expected)
    assert result["consider_cross_covariance_included"]


def test_composite_budget_accepts_valid_negative_consider_cross_correlation():
    # The propagated cross term can be negative even when the full
    # state/consider covariance is valid.  Only the joint covariance and final
    # budget need to be PSD; the cross contribution is not a covariance by
    # itself.
    result = combine_uncertainty_budget(
        np.asarray([[1.0]]),
        consider_sensitivity=np.asarray([[1.0]]),
        consider_covariance=np.asarray([[1.0]]),
        state_consider_cross_covariance=np.asarray([[-0.9]]),
        parameter_names=("density_scale",),
    )
    np.testing.assert_allclose(result["contributions"]["consider"], [[-0.8]])
    np.testing.assert_allclose(result["total_covariance"], [[0.2]])


def test_empirical_acceleration_recovers_known_vector_with_correlated_observations():
    rng = np.random.default_rng(42)
    truth = np.asarray([2.0e-7, -3.0e-7, 4.0e-7])
    sensitivity = np.broadcast_to(np.eye(3), (120, 3, 3)).copy()
    covariance = np.asarray([[4.0e-14, 1.0e-14, 0.0], [1.0e-14, 5.0e-14, 0.0], [0.0, 0.0, 3.0e-14]])
    noise = rng.multivariate_normal(np.zeros(3), covariance, size=120)
    residuals = truth + noise
    estimate = estimate_empirical_acceleration(
        residuals,
        sensitivity,
        covariance,
        arc_ids=tuple(f"arc-{i // 20}" for i in range(120)),
    )
    np.testing.assert_allclose(estimate.acceleration_km_s2, truth, atol=2.0e-8)
    assert estimate.rank == 3
    assert estimate.condition_number == pytest.approx(1.872677996, rel=1e-6)
    assert estimate.residual_rms == pytest.approx(1.0, rel=0.15)
    assert estimate.to_dict()["status"] == "estimated"


def test_empirical_acceleration_requires_identifiable_sensitivity_and_unique_arcs():
    with pytest.raises(ValueError, match="rank deficient"):
        estimate_empirical_acceleration(
            np.ones((4, 2)),
            np.ones((4, 2, 2)),
            np.eye(2),
            parameter_names=("a", "b"),
            arc_ids=("a", "b", "c", "d"),
        )
    with pytest.raises(ValueError, match="parameter_names"):
        estimate_empirical_acceleration(
            np.ones((4, 2)),
            np.ones((4, 2, 1)),
            np.eye(2),
            parameter_names=("",),
            arc_ids=("a", "b", "c", "d"),
        )
    with pytest.raises(ValueError, match="prior"):
        estimate_empirical_acceleration(
            np.ones((4, 2)),
            np.ones((4, 2, 1)),
            np.eye(2),
            prior_mean=[0.0],
            parameter_names=("a",),
            arc_ids=("a", "b", "c", "d"),
        )


def test_empirical_acceleration_uses_onp_rtn_sensitivity_and_declared_sign():
    nominal = _onp_dynamics()
    acceleration = np.asarray([1.0e-7, -2.0e-7, 3.0e-7])
    truth = nominal.with_rtn_acceleration(acceleration)
    initial = _onp_state()
    epochs = np.arange(0.0, 301.0, 30.0)
    observed = np.asarray([truth.propagate_mean(initial, 0.0, float(epoch)) for epoch in epochs])
    covariance = np.diag([1.0e-12] * 3 + [1.0e-16] * 3)

    result = estimate_empirical_acceleration_from_onp(
        nominal,
        initial,
        epochs,
        observed,
        covariance,
        arc_ids=("mro-pass-1",),
    )

    # The public contract is observed-minus-nominal with a positive model
    # sensitivity.  A sign reversal would return the negative force.
    np.testing.assert_allclose(result.acceleration_km_s2, acceleration, rtol=0.0, atol=5.0e-11)
    assert result.arc_ids == ("mro-pass-1",)
    assert result.residual_rms < 0.1


def test_empirical_acceleration_transforms_covariance_with_measurement_matrix():
    class StubDynamics:
        def predict_rtn_response(self, state, time_s, dt_s):
            del state, time_s, dt_s
            sensitivity = np.vstack([np.eye(3), np.zeros((3, 3))])
            return np.zeros(6), np.eye(6), sensitivity, np.zeros((3, 6, 6))

    epochs = np.arange(4.0)
    observed = np.broadcast_to(np.asarray([1.0, 2.0, 3.0, 0.0, 0.0, 0.0]), (4, 6)).copy()
    measurement = np.diag([2.0, 3.0, 4.0]) @ np.eye(6)[:3]
    covariance = np.diag([0.5, 0.6, 0.7, 1.0, 1.0, 1.0])
    result = estimate_empirical_acceleration_from_onp(
        StubDynamics(),
        np.zeros(6),
        epochs,
        observed,
        covariance,
        measurement_matrix=measurement,
        arc_ids=tuple(f"arc-{index}" for index in range(len(epochs))),
    )
    np.testing.assert_allclose(result.acceleration_km_s2, [1.0, 2.0, 3.0])
    np.testing.assert_allclose(np.diag(result.covariance_km2_s4), np.asarray([0.5, 0.6, 0.7]) / 4.0)

    # A p x p covariance is already in measurement coordinates, including
    # the established 3x3/3x6 position-map form.
    measurement_covariance = covariance[:3, :3]
    measured = estimate_empirical_acceleration_from_onp(
        StubDynamics(),
        np.zeros(6),
        epochs,
        observed,
        measurement_covariance,
        measurement_matrix=measurement,
        arc_ids=tuple(f"measured-{index}" for index in range(len(epochs))),
    )
    np.testing.assert_allclose(
        np.diag(measured.covariance_km2_s4), np.diag(measurement_covariance) / np.square([2.0, 3.0, 4.0]) / 4.0
    )

    # A square six-state map retains the historical measurement-space
    # interpretation of a 6x6 covariance rather than transforming it again.
    square_map = np.diag([2.0, 3.0, 4.0, 1.0, 1.0, 1.0])
    square = estimate_empirical_acceleration_from_onp(
        StubDynamics(),
        np.zeros(6),
        epochs,
        observed,
        covariance,
        measurement_matrix=square_map,
        arc_ids=tuple(f"square-{index}" for index in range(len(epochs))),
    )
    np.testing.assert_allclose(
        np.diag(square.covariance_km2_s4)[:3], np.asarray([0.5, 0.6, 0.7]) / np.square([2.0, 3.0, 4.0]) / 4.0
    )
    invalid_state_covariance = covariance.copy()
    invalid_state_covariance[-1, -1] = -1.0
    with pytest.raises(ValueError, match="six-state covariance"):
        estimate_empirical_acceleration_from_onp(
            StubDynamics(),
            np.zeros(6),
            epochs,
            observed,
            invalid_state_covariance,
            measurement_matrix=measurement,
            arc_ids=tuple(f"invalid-{index}" for index in range(len(epochs))),
        )


def test_onp_history_replays_physical_transitions_and_exposes_mismatch():
    dynamics = _onp_dynamics(spectral_density=(1.0e-8, 1.0e-8, 1.0e-8))
    initial = _onp_state()
    epochs = np.arange(0.0, 61.0, 10.0)
    history = onp_transition_history(dynamics, initial, epochs)
    direct_state, direct_transition, direct_process = dynamics.predict(initial, 0.0, 60.0)
    composed_transition = np.eye(6)
    for transition in history.transitions:
        composed_transition = transition @ composed_transition
    np.testing.assert_allclose(history.states[-1], direct_state, rtol=0.0, atol=1.0e-11)
    np.testing.assert_allclose(composed_transition, direct_transition, rtol=0.0, atol=2.0e-10)
    assert history.process_covariances.shape == (len(epochs) - 1, 6, 6)
    assert np.all(np.diagonal(history.process_covariances, axis1=1, axis2=2)[:, 3:] > 0.0)

    initial_covariance = np.diag([1.0e-8] * 3 + [1.0e-10] * 3)
    matched = propagate_multi_arc_covariance(
        initial_covariance,
        history.transitions,
        history.process_covariances,
        arc_ids=("arc-a", "arc-a", "arc-a", "arc-b", "arc-b", "arc-b", "arc-b"),
    )
    # Deliberately replacing the ONP STM with identity is the mismatched
    # dynamics case; it must not be treated as equivalent continuity.
    mismatched = propagate_multi_arc_covariance(
        initial_covariance,
        np.broadcast_to(np.eye(6), history.transitions.shape),
        history.process_covariances,
        arc_ids=("arc-a", "arc-a", "arc-a", "arc-b", "arc-b", "arc-b", "arc-b"),
    )
    assert not np.allclose(matched.covariances[-1], mismatched.covariances[-1], rtol=1.0e-6, atol=0.0)


def test_onp_process_noise_calibration_is_disjoint_and_confirms_physical_arcs():
    rng = np.random.default_rng(4)
    dynamics = _onp_dynamics(spectral_density=(1.0e-8, 1.0e-8, 1.0e-8))
    epochs = np.arange(0.0, 61.0, 10.0)
    baseline = np.diag([1.0e-8] * 3 + [1.0e-10] * 3)
    true_scale = 3.0
    initial = _onp_state()

    def specification(arc_id, offset):
        state = initial + np.asarray([offset, 0.0, 0.0, 0.0, 0.0, 0.0])
        history = onp_transition_history(dynamics, state, epochs)
        baselines = np.broadcast_to(baseline, history.process_covariances.shape).copy()
        total = baselines + true_scale * history.process_covariances
        residuals = np.asarray([rng.multivariate_normal(np.zeros(6), covariance) for covariance in total])
        return {
            "arc_id": arc_id,
            "dynamics": dynamics,
            "initial_state": state,
            "epochs_s": epochs,
            "residuals": residuals,
            "baseline_covariances": baselines,
        }

    model = ProcessNoiseModel(
        ("x_km", "y_km", "z_km", "vx_km_s", "vy_km_s", "vz_km_s"),
        (
            PhysicalNoiseComponent(
                "onp_process",
                "empirical_acceleration",
                ("vx_km_s", "vy_km_s", "vz_km_s"),
                1.0e-8,
            ),
        ),
    )
    result = calibrate_onp_process_noise(
        model,
        [specification(f"train-{index}", float(index) * 0.1) for index in range(8)],
        [specification(f"confirm-{index}", 100.0 + float(index) * 0.1) for index in range(3)],
    )

    assert result.status == "calibrated_with_confirmation"
    assert result.scales["onp_process"] == pytest.approx(true_scale, rel=0.2)
    assert result.confirmation["improved_over_nominal"]
    with pytest.raises(ValueError, match="overlaps"):
        result.model_for_evaluation("train-0")
    assert result.model_for_evaluation("fresh-arc").components[0].spectral_density == pytest.approx(
        1.0e-8 * result.scales["onp_process"]
    )


def test_empirical_acceleration_svd_handles_mixed_parameter_scales():
    design = np.broadcast_to(np.diag([1.0e-3, 1.0, 1.0e3]), (12, 3, 3)).copy()
    truth = np.asarray([1.0e-6, 2.0e-6, 3.0e-6])
    residuals = np.einsum("bij,j->bi", design, truth)
    result = estimate_empirical_acceleration(
        residuals,
        design,
        np.eye(3),
        parameter_names=("r", "t", "n"),
        arc_ids=tuple(f"arc-{index}" for index in range(12)),
    )
    np.testing.assert_allclose(result.acceleration_km_s2, truth, rtol=1.0e-10, atol=1.0e-12)
    assert result.rank == 3
    assert result.condition_number == pytest.approx(1.0e12, rel=1.0e-8)


def test_intersatellite_range_rate_full_jacobian_and_correlations():
    from sim.estimation import project_intersatellite_observation as project

    states = np.array([1.0, 2.0, 3.0, -0.3, 0.2, 0.4, 4.0, 6.0, 3.0, 0.1, -0.4, 0.2])
    root = np.arange(12 * 8, dtype=float).reshape(12, 8) / 1000
    joint = root @ root.T
    noise = np.array([[0.002, 0.0001], [0.0001, 0.00003]])
    result = project(states[:6], states[6:], joint, measurement_covariance=noise)
    np.testing.assert_allclose(result.values, [5.0, -0.24])
    for i, step in enumerate(np.eye(12) * 1.0e-5):
        plus = project((states + step)[:6], (states + step)[6:], joint)
        minus = project((states - step)[:6], (states - step)[6:], joint)
        np.testing.assert_allclose(result.jacobian[:, i], (plus.values - minus.values) / 2.0e-5, atol=1.0e-9)
    h = result.jacobian @ root
    np.testing.assert_allclose(result.covariance, h @ h.T + noise)
    assert not result.covariance.flags.writeable


def test_intersatellite_common_modes_cancel_and_invalid_inputs_fail():
    from sim.estimation import project_intersatellite_observation as project

    shared = np.tile(np.eye(6), (2, 2))
    a, b = np.zeros(6), np.ones(6)
    np.testing.assert_array_equal(project(a, b, shared).covariance, np.zeros((2, 2)))
    assert np.all(np.diag(project(a, b, np.eye(12)).covariance) > 0)
    with pytest.raises(ValueError, match="separation"):
        project(a, a, shared)
    with pytest.raises(ValueError, match="state_b"):
        project(a, np.full(6, np.nan), shared)
    shared[0, 6] = 2.0
    with pytest.raises(ValueError, match="joint state covariance"):
        project(a, b, shared)
    with pytest.raises(ValueError, match="measurement covariance"):
        project(a, b, np.eye(12), measurement_covariance=np.array([[1, 2], [0, 1]]))


def test_joint_tracking_update_matches_full_correlated_kalman_solution():
    prior = np.asarray([[4.0, 1.0], [1.0, 2.0]])
    measurement = np.asarray([[2.0, 0.3], [0.3, 1.0]])
    design = np.asarray([[1.0, 2.0], [0.0, 1.0]])
    innovation = np.asarray([3.0, 1.0])
    result = solve_joint_tracking_update(innovation, design, prior, measurement)

    innovation_covariance = design @ prior @ design.T + measurement
    expected_gain = prior @ design.T @ np.linalg.inv(innovation_covariance)
    expected_covariance = prior - expected_gain @ design @ prior
    np.testing.assert_allclose(result.correction, expected_gain @ innovation, rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(result.gain, expected_gain, rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(result.covariance, expected_covariance, rtol=1.0e-12, atol=1.0e-12)
    assert isinstance(result, JointTrackingUpdate)
    assert result.retained.tolist() == [True, True]
    assert result.directions.shape == (2, 2)
    np.testing.assert_allclose(
        result.directions.T @ np.linalg.inv(prior) @ result.directions,
        np.eye(2),
        atol=1.0e-12,
    )
    assert not result.correction.flags.writeable
    assert not result.covariance.flags.writeable


def test_joint_tracking_update_retains_prior_nullspace_and_rejects_weak_modes():
    prior = np.asarray([[2.0, 0.4, 0.1], [0.4, 1.5, 0.2], [0.1, 0.2, 3.0]])
    measurement = np.asarray([[1.0, 0.2], [0.2, 1.5]])
    design = np.asarray([[1.0, 2.0, 0.0], [2.0, 4.0, 0.0]])
    innovation = np.asarray([1.0, 2.0])
    result = solve_joint_tracking_update(innovation, design, prior, measurement)

    assert result.singular_values.shape == (3,)
    assert result.retained.tolist().count(False) == 2
    np.testing.assert_allclose(
        result.directions[:, 1:].T @ np.linalg.inv(prior) @ result.directions[:, 1:],
        np.eye(2),
        atol=1.0e-12,
    )
    nullspace = result.directions[:, 1:]
    np.testing.assert_allclose(
        nullspace.T @ np.linalg.inv(prior) @ result.covariance @ np.linalg.inv(prior) @ nullspace,
        np.eye(2),
        atol=1.0e-10,
    )

    weak = solve_joint_tracking_update(
        np.asarray([1.0, 1.0]),
        np.diag([10.0, 0.1]),
        np.eye(2),
        np.eye(2),
        minimum_information=1.0,
    )
    assert weak.retained.tolist() == [True, False]
    np.testing.assert_allclose(weak.correction, [10.0 / 101.0, 0.0])
    np.testing.assert_allclose(weak.covariance, np.diag([1.0 / 101.0, 1.0]))


def test_joint_tracking_update_handles_mixed_native_scales_and_validates_contract():
    prior = np.diag([1.0e12, 1.0e-12])
    measurement = np.diag([1.0e4, 1.0e-6])
    design = np.diag([1.0e-3, 1.0e3])
    result = solve_joint_tracking_update(np.asarray([1.0e3, 1.0e-3]), design, prior, measurement)
    assert np.all(np.isfinite(result.correction))
    assert np.all(np.isfinite(result.covariance))
    np.testing.assert_allclose(np.diag(result.covariance), [1.0e12 / 101.0, 5.0e-13], rtol=1.0e-12)

    with pytest.raises(ValueError, match="innovation"):
        solve_joint_tracking_update(np.ones((2, 1)), design, prior, measurement)
    with pytest.raises(ValueError, match="positive definite"):
        solve_joint_tracking_update(np.ones(2), design, prior, np.diag([1.0, 0.0]))
    asymmetric_measurement = np.asarray([[1.0, 0.2], [0.1, 1.0]])
    with pytest.raises(ValueError, match="symmetric"):
        solve_joint_tracking_update(np.ones(2), design, prior, asymmetric_measurement)
    with pytest.raises(ValueError, match="minimum_information"):
        solve_joint_tracking_update(np.ones(2), design, prior, measurement, minimum_information=-1.0)


def test_joint_tracking_rejects_asymmetry_in_small_velocity_block():
    prior = np.diag([1e8, 1e-14, 1e-14])
    prior[1, 2] = 1e-15
    with pytest.raises(ValueError, match="symmetric"):
        solve_joint_tracking_update([0.0], [[1, 1, 1]], prior, [[1]])


@pytest.mark.parametrize("dimension,count", [(1, 1), (6, 5), (13, 4)])
@pytest.mark.parametrize("cross", [False, True])
def test_native_multi_arc_all_blocks(dimension, count, cross):
    rng = np.random.default_rng(423)
    phi = np.eye(dimension) + rng.normal(0, 0.04, (count - 1, dimension, dimension))
    factors = rng.normal(0, 0.02, (count, dimension, dimension))
    noise = factors @ factors.transpose(0, 2, 1)
    initial = np.eye(dimension) + noise[0]
    options = dict(
        arc_ids=["A" if i < 2 else "B" for i in range(count)],
        event_covariances=noise,
        boundary_process_covariances={1: 99 * initial, 2: noise[1]} if count > 2 else {},
        include_cross_covariances=cross,
    )
    args = initial, phi, noise[1:]
    reference = propagate_multi_arc_covariance(*args, **options, numeric_backend="python")
    native = propagate_multi_arc_covariance(*args, **options, numeric_backend="rust")
    assert native.arc_ranges == reference.arc_ranges
    for field in ("covariances", "transitions_from_initial", "event_covariances", "cross_covariances"):
        expected = getattr(reference, field)
        if expected is None:
            assert getattr(native, field) is None
        else:
            np.testing.assert_allclose(getattr(native, field), expected, atol=1e-12, rtol=0)
    if cross:
        joint = native.cross_covariances.transpose(0, 2, 1, 3).reshape(count * dimension, -1)
        assert np.linalg.eigvalsh(joint).min() >= -1e-12


def test_multi_arc_strict_native_binding(monkeypatch):
    import sim.rust_estimation_backend as binding

    monkeypatch.setattr(binding, "_extension", lambda: object())
    args = np.eye(2), np.empty((0, 2, 2))
    with pytest.raises(RuntimeError, match="estimation_multi_arc_bytes"):
        propagate_multi_arc_covariance(*args, numeric_backend="rust")
    with pytest.raises(ValueError, match="numeric_backend"):
        propagate_multi_arc_covariance(*args, numeric_backend="invalid")
    assert propagate_multi_arc_covariance(*args, numeric_backend="python").epoch_count == 1


@pytest.mark.parametrize("across", [True, False])
def test_native_covariance_smoothing_matches_reference_with_coupled_axes(across):
    count = 6
    n = 5
    rng = np.random.default_rng(137)
    filtered = np.stack([np.diag(rng.uniform(.1, 1., n)) for _ in range(count)])
    transitions = rng.normal(size=(count - 1, n, n))
    predicted = np.empty_like(filtered)
    predicted[0] = filtered[0]
    predicted[1:] = transitions @ filtered[:-1] @ transitions.transpose(0, 2, 1) + np.eye(n)
    kwargs = dict(arc_ids=list("aaabbb"), smooth_across_arc_boundaries=across)
    args = filtered, predicted, transitions
    result = smooth_covariance_chain(*args, **kwargs)
    reference = smooth_covariance_chain(*args, numeric_backend="python", **kwargs)
    np.testing.assert_allclose(result, reference, atol=1e-14, rtol=1e-12)
    assert np.min(np.linalg.eigvalsh(result)) > 0.
