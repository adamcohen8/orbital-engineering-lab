"""Analytic contract checks for the shared X1 tracking estimator."""

from __future__ import annotations

import numpy as np
import pytest

from sim.estimation.cartesian_od import ODLayout
from sim.estimation.tracking_estimator import (
    ArcDefinition,
    DynamicsStep,
    FrameContract,
    FrameMap,
    JointODProblem,
    JointStateLayout,
    MeasurementPrediction,
    MultiArcLayout,
    ObservationCovarianceBlock,
    ObservationRecord,
    batch_estimate,
    filter_estimate,
    multi_arc_batch_estimate,
    multi_arc_filter_estimate,
    transform_covariance,
    transform_joint_estimate,
    transform_transition,
)


def _frame(origin: str = "earth") -> FrameContract:
    return FrameContract(
        origin=origin,
        axes="inertial",
        epoch="2026-01-01T00:00:00Z",
        time_scale="TAI seconds from epoch",
        units=("km", "km", "km", "km/s", "km/s", "km/s"),
        component_order=("x", "y", "z", "vx", "vy", "vz"),
        provenance="analytic fixture",
    )


class _ConstantVelocity:
    def transition(self, state, from_epoch_s, to_epoch_s, **_kwargs):
        dt = float(to_epoch_s) - float(from_epoch_s)
        phi = np.eye(6)
        phi[:3, 3:] = np.eye(3) * dt
        return DynamicsStep(phi @ np.asarray(state, dtype=float), phi)


class _PositionPlusClock:
    def __init__(self, layout: JointStateLayout):
        self.layout = layout

    def predict(self, state, _epoch_s, observation, **_kwargs):
        sl = self.layout.state_block(observation.object_id)
        h = np.zeros((1, self.layout.dimension))
        h[0, sl.start] = 1.0
        h[0, self.layout.shared_block("clock").start] = 1.0
        return MeasurementPrediction(np.array([state[sl.start] + state[-1]]), h)


def _problem() -> JointODProblem:
    layout = JointStateLayout(("a", "b"), ("clock",))
    truth = np.array([100.0, 2.0, 3.0, 0.5, 0.0, 0.0, 150.0, 4.0, 5.0, -0.25, 0.0, 0.0, 7.0])
    rows = []
    model = _PositionPlusClock(layout)
    dynamics = {"a": _ConstantVelocity(), "b": _ConstantVelocity()}
    for epoch in (1.0, 2.0, 3.0):
        for object_id in layout.spacecraft:
            probe = truth.copy()
            sl = layout.state_block(object_id)
            probe[sl] = dynamics[object_id].transition(probe[sl], 0.0, epoch).state
            predicted = model.predict(probe, epoch, ObservationRecord(epoch, [0.0], [[1.0]], object_id=object_id)).value
            rows.append(
                ObservationRecord(
                    epoch, predicted, [[1.0e-4]], object_id=object_id, measurement_id=f"{object_id}-{epoch}"
                )
            )
    prior = truth + np.array([1.0, -0.2, 0.3, 0.01, 0.01, -0.02, -1.5, 0.1, 0.2, -0.01, 0.01, -0.01, 0.5])
    return JointODProblem(0.0, prior, np.eye(layout.dimension), tuple(rows), layout, dynamics, model, _frame())


def test_od_layout_and_joint_layout_keep_sparse_blocks_and_shared_partials():
    layout = JointStateLayout(("one", "two"), ("clock",))
    assert isinstance(ODLayout(layout.spacecraft, layout.shared), ODLayout)
    first = _ConstantVelocity().transition(np.ones(6), 0.0, 1.0)
    second = _ConstantVelocity().transition(np.ones(6), 0.0, 1.0)
    transition = layout.transition({"one": first, "two": second})
    assert transition.shape == (13, 13)
    assert transition.nnz == 13 + 6


def test_batch_ekf_ukf_and_smoother_share_joint_state_and_retain_clock_correlation():
    problem = _problem()
    batch = batch_estimate(problem, max_nfev=20)
    assert batch.state.shape == (13,)
    assert batch.covariance.shape == (13, 13)
    assert np.linalg.norm(batch.covariance_block("a", "clock")) > 0.0

    ekf = filter_estimate(problem, estimator="ekf")
    ukf = filter_estimate(problem, estimator="ukf")
    assert len(ekf.records) == 7
    assert len(ukf.records) == 7
    np.testing.assert_allclose(ekf.filtered_state, ukf.filtered_state, atol=1.0e-3)
    assert ekf.smoothed_covariance.shape == (13, 13)
    assert np.trace(ekf.smoothed_covariance) <= np.trace(ekf.filtered_covariance) + 1.0e-8


def test_correlated_same_epoch_observation_block_is_whitened_jointly():
    base = _problem()
    covariance = np.array([[1.0e-4, 0.5e-4], [0.5e-4, 1.0e-4]])
    problem = JointODProblem(
        base.initial_epoch_s,
        base.initial_state,
        base.initial_covariance,
        base.observations,
        base.layout,
        base.dynamics,
        base.measurement_model,
        base.frame,
        observation_covariance_blocks=(ObservationCovarianceBlock((0, 1), covariance, "common receiver"),),
    )
    batch = batch_estimate(problem, max_nfev=10)
    filtered = filter_estimate(problem, estimator="ekf")
    ukf = filter_estimate(problem, estimator="ukf")
    assert batch.batch_result is not None
    # The first two rows are one joint update.  A cross-epoch block is rejected
    # explicitly below instead of being silently split into independent rows.
    assert filtered.records[1].innovation.size == 2
    assert ukf.records[1].innovation.size == 2
    assert filtered.records[1].measurement_id.count("-") >= 1
    bad = ObservationCovarianceBlock((0, 2), covariance)
    with pytest.raises(ValueError, match="common epoch"):
        filter_estimate(
            JointODProblem(
                base.initial_epoch_s,
                base.initial_state,
                base.initial_covariance,
                base.observations,
                base.layout,
                base.dynamics,
                base.measurement_model,
                base.frame,
                observation_covariance_blocks=(bad,),
            )
        )


def test_full_covariance_frame_transform_and_transition_include_untouched_cross_terms():
    problem = _problem()
    estimate = batch_estimate(problem, max_nfev=10)
    target = _frame("earth-moon-barycenter")
    linear = np.eye(6)
    linear[0, 3] = 0.25
    frame_map = FrameMap.from_linear(problem.frame, target, linear, [10.0, 0, 0, 0, 0, 0])
    transformed = transform_joint_estimate(estimate, frame_map, epoch_s=2.0, cartesian_objects=("a",))
    assert transformed.frame.origin == target.origin
    expected = np.eye(13)
    expected[:6, :6] = linear
    np.testing.assert_allclose(transformed.covariance, expected @ estimate.covariance @ expected.T)
    assert not np.allclose(transformed.covariance_block("a", "clock"), estimate.covariance_block("a", "clock"))

    p = np.eye(2)
    j = np.array([[2.0, 0.0]])
    p_out, c_out = transform_covariance(p, j, np.array([[0.2], [0.4]]))
    np.testing.assert_allclose(p_out, [[4.0]])
    np.testing.assert_allclose(c_out, [[0.4]])
    phi = np.array([[1.0, 0.1], [0.0, 1.0]])
    np.testing.assert_allclose(transform_transition(phi, np.eye(2), np.diag([2.0, 3.0])), np.diag([2.0, 3.0]) @ phi)


def test_multi_arc_batch_preserves_cross_arc_posterior_and_supports_process_jump():
    layout = JointStateLayout(("a",))
    truth = np.array([20.0, 1.0, 2.0, 0.2, 0.0, 0.0])
    arc_one = ArcDefinition("arc-1", 0.0, 2.0, truth + 1.0, np.eye(6), _ConstantVelocity())
    arc_two = ArcDefinition("arc-2", 2.0, 4.0, truth + 2.0, np.eye(6), _ConstantVelocity())

    def measurement(state, _epoch, _observation, **_kwargs):
        h = np.zeros((1, 6))
        h[0, 0] = 1.0
        return MeasurementPrediction([state[0]], h)

    observations = (
        ObservationRecord(1.0, [truth[0] + truth[3]], [[1.0e-3]], arc_id="arc-1"),
        ObservationRecord(3.0, [truth[0] + 3.0 * truth[3]], [[1.0e-3]], arc_id="arc-2"),
    )
    result = multi_arc_batch_estimate(
        (arc_one, arc_two),
        observations,
        measurement,
        frame=_frame(),
        layout=layout,
        continuity_covariance=np.eye(6),
        max_nfev=20,
    )
    assert isinstance(result.layout, MultiArcLayout)
    assert result.state.shape == (12,)
    assert np.linalg.norm(result.covariance[result.layout.block("arc-1"), result.layout.block("arc-2")]) > 0.0

    filtered = multi_arc_filter_estimate(
        (arc_one, arc_two),
        observations,
        measurement,
        frame=_frame(),
        layout=layout,
        estimator="ukf",
    )
    assert filtered.joint_state.shape == (12,)
    assert filtered.joint_covariance.shape == (12, 12)
    assert filtered.diagnostics["continuity"] == "not_estimated"
    np.testing.assert_allclose(filtered.joint_covariance[:6, 6:], 0.0)


def test_negative_controls_reject_wrong_frame_and_bad_observation_order():
    problem = _problem()
    wrong = FrameMap.from_linear(_frame("mars"), _frame("sun"), np.eye(6))
    with pytest.raises(ValueError, match="frame/origin/epoch"):
        transform_joint_estimate(batch_estimate(problem, max_nfev=2), wrong)
    first = problem.observations[0]
    with pytest.raises(ValueError, match="chronological"):
        JointODProblem(
            problem.initial_epoch_s,
            problem.initial_state,
            problem.initial_covariance,
            (problem.observations[2], first),
            problem.layout,
            problem.dynamics,
            problem.measurement_model,
            problem.frame,
        )


class _PositionComponents:
    def __init__(self, indices: tuple[int, ...]):
        self.indices = indices

    def predict(self, state, _epoch_s, _observation, **_kwargs):
        h = np.zeros((len(self.indices), len(state)))
        for row, index in enumerate(self.indices):
            h[row, index] = 1.0
        return MeasurementPrediction(np.asarray(state)[list(self.indices)], h)


def _native_frame(model, *, component_count: int = 6) -> FrameContract:
    units = ("km",) * (component_count // 2) + ("km/s",) * (component_count - component_count // 2)
    names = tuple(f"q{index}" for index in range(component_count))
    return FrameContract(
        origin=model.origin,
        axes=model.axes,
        epoch=model.epoch,
        time_scale=model.time_scale,
        units=units,
        component_order=names,
        provenance=model.provenance,
    )


def test_native_mars_planetary_onp_adapter_flows_through_shared_filter():
    from sim.estimation.mars_od import mars_od_model

    model = mars_od_model(duration_s=60.0, step_s=10.0, integrator="rkf78")
    truth = np.array([5000.0, 0.0, 100.0, 0.0, 2.85, 0.05])
    epoch = 20.0
    value = model.propagate(truth, 0.0, epoch)[:2]
    layout = JointStateLayout(("mars-probe",))
    row = ObservationRecord(epoch, value, np.eye(2) * 1.0e-4, object_id="mars-probe", measurement_id="mars-native")
    problem = JointODProblem(
        0.0,
        truth + np.array([0.1, -0.1, 0.05, 1.0e-4, -1.0e-4, 1.0e-4]),
        np.diag([1.0] * 3 + [1.0e-4] * 3),
        (row,),
        layout,
        {"mars-probe": model},
        _PositionComponents((0, 1)),
        _native_frame(model),
    )
    result = filter_estimate(problem, estimator="ekf")
    assert result.records[-1].predicted_state is not None
    assert np.isfinite(result.filtered_state).all()
    assert result.records[-1].transition_from_previous.shape == (6, 6)


def test_native_sun_planetary_onp_adapter_flows_through_shared_filter():
    from sim.config.scenario_yaml import scenario_config_from_dict
    from sim.estimation.od_dynamics import PlanetaryONP

    raw = {
        "scenario_name": "tracking_estimator_sun_native",
        "objects": {
            "probe": {
                "kind": "satellite",
                "specs": {"mass_kg": 100.0, "cd": 0.0, "drag_area_m2": 0.0, "cr": 0.0, "srp_area_m2": 0.0},
                "initial_state": {
                    "reference_axes": "J2000",
                    "position_inertial_km": [150_000_000.0, 0.0, 0.0],
                    "velocity_inertial_km_s": [0.0, 29.733, 0.0],
                },
            }
        },
        "simulator": {
            "central_body": "sun",
            "initial_jd_utc": 2457065.5,
            "duration_s": 60.0,
            "dt_s": 10.0,
            "planetary": {"gravity": {"model": "point_mass"}},
            "dynamics": {"orbit": {"integrator": "rkf78"}},
        },
        "outputs": {"stats": {"print_summary": False}},
    }
    model = PlanetaryONP(scenario_config_from_dict(raw), "probe")
    truth = np.array([150_000_000.0, 0.0, 0.0, 0.0, 29.733, 0.0])
    epoch = 20.0
    value = model.propagate(truth, 0.0, epoch)[:2]
    layout = JointStateLayout(("sun-probe",))
    row = ObservationRecord(epoch, value, np.eye(2) * 1.0e-4, object_id="sun-probe", measurement_id="sun-native")
    problem = JointODProblem(
        0.0,
        truth + np.array([10.0, -5.0, 3.0, 1.0e-4, -2.0e-4, 1.0e-4]),
        np.diag([1.0e4] * 3 + [1.0e-4] * 3),
        (row,),
        layout,
        {"sun-probe": model},
        _PositionComponents((0, 1)),
        _native_frame(model),
    )
    result = filter_estimate(problem, estimator="ekf")
    assert np.isfinite(result.filtered_state).all()
    assert result.records[-1].transition_from_previous.shape == (6, 6)


def test_native_cr3bp_joint_adapter_flows_through_shared_filter():
    from sim.dynamics.orbit.cr3bp import cr3bp_halo_seed_state_km_s
    from sim.estimation.cislunar_od import CislunarCR3BP

    model = CislunarCR3BP(120.0, integrator="rk4", numeric_backend="python")
    truth = np.hstack(
        (
            cr3bp_halo_seed_state_km_s(family="l1_large"),
            cr3bp_halo_seed_state_km_s(family="nrho"),
        )
    )
    epoch = 20.0
    value = model.propagate(truth, 0.0, epoch)[[0, 6]]
    layout = JointStateLayout(("a", "b"))
    row = ObservationRecord(epoch, value, np.eye(2) * 1.0e-4, measurement_id="cr3bp-native")
    problem = JointODProblem(
        0.0,
        truth + np.linspace(-0.1, 0.1, 12),
        np.eye(12),
        (row,),
        layout,
        model,
        _PositionComponents((0, 6)),
        FrameContract(
            origin="earth-moon-barycenter",
            axes="cr3bp-rotating",
            epoch="model t=0",
            time_scale="ideal model seconds",
            units=("km", "km", "km", "km/s", "km/s", "km/s") * 2,
            component_order=tuple(f"q{index}" for index in range(12)),
            provenance="native CislunarCR3BP",
        ),
    )
    result = filter_estimate(problem, estimator="ekf")
    assert np.isfinite(result.filtered_state).all()
    assert result.records[-1].transition_from_previous.shape == (12, 12)
