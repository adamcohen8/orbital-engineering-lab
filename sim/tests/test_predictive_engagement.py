from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from sim.control.orbit import predictive_engagement as policy
from sim.control.orbit.predictive_engagement import (
    select_evasion_action,
    select_intercept_action,
)
from sim.flight_software import RpoReferenceFlightSoftwareStack
from sim.gnc.orbit_v2 import TranslationControlConfig, TranslationMode
from sim.tests.fsw_v2_helpers import boot_event
from sim.tests.fsw_v2_orbit_helpers import navigation_batch, rpo_config, telemetry_fields

PREDICTION = {
    "mean_motion_rad_s": 0.001078,
    "horizon_s": 600.0,
    "step_s": 10.0,
    "pulse_duration_s": 20.0,
    "capture_radius_m": 100.0,
    "capture_margin_m": 20.0,
    "acceleration_fractions": (0.5, 1.0),
}


def test_interceptor_coasts_when_passive_motion_already_captures() -> None:
    decision = select_intercept_action(
        np.array((200.0, 0.0, 0.0, -0.5, 0.0, 0.0)),
        max_acceleration_m_s2=0.01,
        **PREDICTION,
    )

    assert decision.acceleration_ric_m_s2 == (0.0, 0.0, 0.0)
    assert decision.predicted_capture_time_s is not None
    assert decision.phase in {"passive_intercept_coast", "intercept_coast"}


def test_interceptor_burns_when_coast_does_not_close_the_range() -> None:
    decision = select_intercept_action(
        np.array((0.0, -1_000.0, 0.0, 0.0, 0.0, 0.0)),
        max_acceleration_m_s2=0.01,
        **PREDICTION,
    )

    assert np.linalg.norm(decision.acceleration_ric_m_s2) > 0.0
    assert "burn" in decision.phase


def test_evasion_is_deterministic_and_accounts_for_bounded_pursuit_response() -> None:
    state = np.array((0.0, 1_000.0, 0.0, 0.0, 0.0, 0.0))
    first = select_evasion_action(
        state,
        max_acceleration_m_s2=0.006,
        opponent_max_acceleration_m_s2=0.01,
        **PREDICTION,
    )
    second = select_evasion_action(
        state,
        max_acceleration_m_s2=0.006,
        opponent_max_acceleration_m_s2=0.01,
        **PREDICTION,
    )

    assert first == second
    assert np.linalg.norm(first.acceleration_ric_m_s2) > 0.0
    assert first.phase == "predictive_evasion_burn"


def test_predictive_controller_checkpoint_state_round_trips() -> None:
    config = rpo_config(TranslationMode.INTERCEPT_COAST)
    stack = RpoReferenceFlightSoftwareStack(config)
    stack.boot(boot_event())
    stack.step(navigation_batch(1, range_m=1_000.0))
    snapshot = stack.snapshot()
    controller_state = json.loads(snapshot.state_bytes)["stack_state"]["controller"]
    assert controller_state["predictive_action_until_ns"] is not None
    assert np.linalg.norm(controller_state["predictive_action_ric_m_s2"]) > 0.0

    restored = RpoReferenceFlightSoftwareStack(config)
    restored.boot(boot_event())
    restored.restore(snapshot)

    assert restored.snapshot().state_bytes == snapshot.state_bytes


def test_predictive_pulse_coasts_until_the_configured_replan_time() -> None:
    base = rpo_config(TranslationMode.INTERCEPT_COAST)
    control = replace(
        base.control,
        prediction_horizon_s=10.0,
        prediction_step_s=1.0,
        prediction_decision_interval_s=4.0,
        prediction_pulse_duration_s=2.0,
    )
    stack = RpoReferenceFlightSoftwareStack(replace(base, control=control))
    stack.boot(boot_event())

    first = stack.step(navigation_batch(1, range_m=1_000.0))
    for tick in range(2, 21):
        stack.step(navigation_batch(tick, range_m=1_000.0))
    pulse_end = stack.step(navigation_batch(21, range_m=1_000.0))
    for tick in range(22, 41):
        stack.step(navigation_batch(tick, range_m=1_000.0))
    replanned = stack.step(navigation_batch(41, range_m=1_000.0))

    assert "burn" in str(telemetry_fields(first)["control_phase"])
    assert telemetry_fields(pulse_end)["control_phase"] == "intercept_replan_coast"
    assert "burn" in str(telemetry_fields(replanned)["control_phase"])


def test_prediction_timing_rejects_pulse_longer_than_decision_interval() -> None:
    with pytest.raises(ValueError, match="pulse_duration_s"):
        TranslationControlConfig(
            TranslationMode.INTERCEPT_COAST,
            100.0,
            0.01,
            prediction_decision_interval_s=30.0,
            prediction_pulse_duration_s=60.0,
        )


def test_prediction_work_budget_rejects_unbounded_search() -> None:
    with pytest.raises(ValueError, match="propagation steps"):
        select_intercept_action(
            np.array((1_000.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
            mean_motion_rad_s=0.001,
            max_acceleration_m_s2=0.01,
            horizon_s=1.0e9,
            step_s=1.0,
            pulse_duration_s=10.0,
            capture_radius_m=100.0,
        )


@pytest.mark.parametrize("pulse, radius", [(60.0, 100.0), (45.5, 925.0), (45.5, 550.0)])
def test_evasion_batch_matches_every_scalar_prediction_bit_for_bit(pulse, radius):
    state = np.array((901.0, 132.0, -29.0, -1.3, 0.09, 0.16))
    targets = policy._candidate_actions(state, 0.006, (0.5, 1.0))
    pursuers = policy._candidate_actions(-state, 0.02, (0.5, 1.0))
    params = dict(
        mean_motion_rad_s=0.001078,
        horizon_s=603.125,
        step_s=30.0,
        pulse_duration_s=pulse,
        capture_radius_m=radius,
    )
    expected = [policy._predict(state, a - b, **params) for a in targets for b in pursuers]
    actual = policy._action_predictions(state, targets, pursuers, **params)
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected, strict=True):
        assert got.closest_range_m.hex() == want.closest_range_m.hex()
        assert got.closest_time_s.hex() == want.closest_time_s.hex()
        if want.capture_time_s is None:
            assert got.capture_time_s is None
        else:
            assert got.capture_time_s.hex() == want.capture_time_s.hex()


def test_intercept_action_grid_keeps_strided_state_and_identical_first_capture():
    state = np.repeat([120.0, -2.0, 1.0, -1.0, 0.0, 0.0], 2)[::2]
    actions = policy._candidate_actions(state, 0.006, (0.5, 1.0))
    opponent = np.array([0.0, 0.001, -0.002])
    params = dict(
        mean_motion_rad_s=0.001078,
        horizon_s=45.0,
        step_s=10.0,
        pulse_duration_s=17.0,
        capture_radius_m=100.0,
    )
    expected = [policy._predict(state, action - opponent, **params) for action in actions]
    assert policy._action_predictions(state, actions, (opponent,), **params) == expected


@pytest.mark.parametrize("field", ["step_s", "pulse_duration_s", "horizon_s"])
def test_narrow_prediction_clocks_keep_scalar_route(monkeypatch, field):
    # A float16 clock adding one second stalls at 2048. Stub both paths
    # so an accidental routing change fails without running that loop.
    calls = []

    def scalar(*args, **kwargs):
        calls.append(kwargs[field])
        return policy._Prediction(200.0, 0.0, None)

    def unexpected_batch(*args, **kwargs):
        pytest.fail("Narrow clock reached batch propagation")

    monkeypatch.setattr(policy, "_predict", scalar)
    monkeypatch.setattr(policy, "_predict_batch", unexpected_batch)
    params = dict(PREDICTION, step_s=1.0, pulse_duration_s=1.0, horizon_s=3000.0)
    params[field] = np.float16(params[field])
    state = np.array((901.0, 132.0, -29.0, -1.3, 0.09, 0.16))
    select_intercept_action(state, max_acceleration_m_s2=0.006, **params)
    assert len(calls) == 25
    assert all(value is params[field] for value in calls)


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("step,pulse", [(np.float16(1), 1.0), (1.0, np.float16(1.5))])
def test_narrow_clocks_advance_past_half_precision_limit(monkeypatch, backend, step, pulse):
    select = select_intercept_action
    if backend == "rust":
        pytest.importorskip("oel_rust_game")
        from sim.flight_software.rust_game_control import _prediction_schedule, native_predictive_action

        select = native_predictive_action

    matrices = policy._discrete_matrices
    widths = []

    def bounded_matrices(n, dt):
        if len(widths) >= 3001:
            pytest.fail("prediction clock stopped advancing")
        widths.append(dt)
        return matrices(n, dt)

    monkeypatch.setattr(policy, "_discrete_matrices", bounded_matrices)
    state = np.array((901.0, 132.0, -29.0, -1.3, 0.09, 0.16))
    params = dict(PREDICTION, horizon_s=3000.0, max_acceleration_m_s2=0.0)

    def run(step, pulse):
        # Equal NumPy and Python scalars can share a schedule cache entry.
        if backend == "rust":
            _prediction_schedule.cache_clear()
        widths.clear()
        result = select(state, **dict(params, step_s=step, pulse_duration_s=pulse))
        assert len(widths) == (3000 if pulse == 1.0 else 3001)
        assert sum(widths) == 3000.0
        if pulse == 1.5:
            assert widths[1] == widths[-1] == 0.5
        return result

    try:
        assert run(step, pulse) == run(float(step), float(pulse))
    finally:
        if backend == "rust":
            _prediction_schedule.cache_clear()


def test_narrow_step_uses_full_precision_at_prediction_budget():
    params = dict(PREDICTION, horizon_s=9999.0, step_s=np.float16(1.0), max_acceleration_m_s2=0.0)
    policy._validate_policy_inputs(**params)
    TranslationControlConfig(
        TranslationMode.INTERCEPT_COAST, 100.0, 0.01,
        prediction_horizon_s=params["horizon_s"], prediction_step_s=params["step_s"],
    )
    with pytest.raises(ValueError, match="propagation steps"):
        policy._validate_policy_inputs(**dict(params, horizon_s=10000.0))


@pytest.mark.parametrize("clock", [int, float, np.float64])
def test_batch_preserves_clock_types_and_capture_boundary(clock):
    state = np.array((120.0, -2.0, 1.0, -1.0, 0.0, 0.0))
    actions = np.zeros((8, 3))
    params = dict(
        mean_motion_rad_s=0.001078,
        horizon_s=clock(45),
        step_s=clock(10),
        pulse_duration_s=clock(17),
        capture_radius_m=100.0,
    )
    threshold = policy._predict(state, actions[0], **params).closest_range_m
    for radius in (np.nextafter(threshold, 0.0), threshold, np.nextafter(threshold, np.inf)):
        params["capture_radius_m"] = radius
        expected = policy._predict(state, actions[0], **params)
        assert (expected.capture_time_s is None) == (radius < threshold)
        for got in policy._predict_batch(state, actions, **params):
            assert got == expected
            assert type(got.closest_time_s) is type(expected.closest_time_s)
            assert type(got.capture_time_s) is type(expected.capture_time_s)
