"""Focused O3 checks for formation acquisition, maintenance and attribution."""

from __future__ import annotations

import numpy as np
import pytest

from sim.dynamics.orbit.relative_linear import RelativeLinearDynamics
from sim.estimation.augmented_dynamics import canonical_digest
from sim.estimation.formation_interventions import (
    SCHEMA_REQUEST,
    SUPPORTED_CANDIDATES,
    _feedback,
    _jsonable,
    attribute_event,
    compare_intervention_hypotheses,
    evaluate_formation_interventions,
    geometry_metrics,
    simulate_feedback,
)
from sim.orbint.formation_interventions import dispatch

N = 1.1e-3
SEED = np.array([0.2, 0.5, 0.1, 0.0, 0.0, 0.0])
TARGET = np.zeros(6)
TIMES_DISCOVERY = np.array([0.0, 100.0, 200.0])
TIMES_CONFIRMATION = np.arange(300.0, 1_301.0, 100.0)
SMALL_COV = np.eye(6) * 1.0e-6


def _arc(times, states):
    return {"times_s": times, "states": np.asarray(states), "covariance": SMALL_COV}


def _discovery():
    return _arc(TIMES_DISCOVERY, np.vstack((np.zeros(6), np.zeros(6), SEED)))


def _confirmation(states):
    return _arc(TIMES_CONFIRMATION, states)


def _passive_states():
    dynamics = RelativeLinearDynamics.hcw(N, numeric_backend="python")
    return np.asarray([dynamics.state_transition_matrix(t - 200.0) @ SEED for t in TIMES_CONFIRMATION])


def _controlled_states():
    return _feedback(
        SEED,
        TIMES_CONFIRMATION,
        N,
        TARGET,
        max_accel_km_s2=1.0e-5,
        navigation_bias=np.zeros(6),
        origin_s=200.0,
    )


def test_geometry_metrics_keep_zero_amplitude_reference_explicit():
    result = geometry_metrics([[0, 0, 0, 0, 0, 0], [3, 4, 0, 0, 0, 0]])
    assert result["position_error_km"] == [0.0, 5.0]
    assert result["velocity_error_km_s"] == [0.0, 0.0]
    assert result["reference_state_ric"] == [0.0] * 6


def test_passive_lookalike_does_not_earn_active_control_finding():
    result = compare_intervention_hypotheses(
        _discovery(),
        _confirmation(_passive_states()),
        mean_motion_rad_s=N,
        target_state_ric=TARGET,
        candidates=("natural_motion", "acquisition", "maintenance"),
        settings={"acquisition": {"max_accel_km_s2": 1.0e-5}, "maintenance": {"max_accel_km_s2": 1.0e-5}},
    )
    assert result["outcome"] == "supported_within_model_set"
    assert result["ranking"][0] == "natural_motion"
    assert result["acquisition"]["status"] == "unsupported"
    assert result["maintenance"]["status"] == "insufficient_evidence"
    assert result["intent_established"] is False


def test_single_improvement_leaves_acquisition_and_maintenance_ambiguous():
    result = compare_intervention_hypotheses(
        _discovery(),
        _confirmation(_controlled_states()),
        mean_motion_rad_s=N,
        target_state_ric=TARGET,
        candidates=("natural_motion", "acquisition", "maintenance"),
        settings={"acquisition": {"max_accel_km_s2": 1.0e-5}, "maintenance": {"max_accel_km_s2": 1.0e-5}},
    )
    assert result["outcome"] == "ambiguous"
    assert result["ranking"][:2] == ["acquisition", "maintenance"]
    assert result["acquisition"]["status"] == "compatible"
    assert "does not establish acquisition" in result["acquisition"]["claim"]


def test_repeated_corrections_are_separate_maintenance_evidence():
    states = np.zeros((TIMES_CONFIRMATION.size, 6))
    states[:, 0] = 0.8
    states[3, 0] = 0.3
    states[5, 0] = 0.15
    result = compare_intervention_hypotheses(
        _discovery(),
        _confirmation(states),
        mean_motion_rad_s=N,
        target_state_ric=TARGET,
        candidates=("natural_motion", "unrelated_correction"),
        settings={
            "events": [
                {"time_s": 600.0, "participant": "deputy", "delta_v_ric": [0.0, 1.0e-4, 0.0]},
                {"time_s": 800.0, "participant": "deputy", "delta_v_ric": [0.0, 1.0e-4, 0.0]},
            ],
            "geometry_tolerance_km": 0.5,
        },
    )
    assert result["maintenance"]["correction_count"] == 2
    assert result["maintenance"]["material_event_count"] == 2
    assert result["maintenance"]["status"] == "ambiguous"
    assert result["maintenance"]["repeatable_correction"] is False


def test_maintenance_requires_predictive_win_in_addition_to_nonzero_events():
    states = _feedback(
        SEED,
        TIMES_CONFIRMATION,
        N,
        TARGET,
        max_accel_km_s2=1.0e-5,
        navigation_bias=np.zeros(6),
        origin_s=200.0,
    )
    result = compare_intervention_hypotheses(
        _discovery(),
        _confirmation(states),
        mean_motion_rad_s=N,
        target_state_ric=TARGET,
        candidates=("natural_motion", "maintenance"),
        settings={
            "maintenance": {
                "max_accel_km_s2": 1.0e-5,
                "events": [
                    {"time_s": 400.0, "participant": "deputy", "delta_v_ric": [0.0, 1.0e-4, 0.0]},
                    {"time_s": 600.0, "participant": "deputy", "delta_v_ric": [0.0, 1.0e-4, 0.0]},
                ],
            }
        },
    )
    assert result["ranking"][0] == "maintenance"
    assert result["maintenance"]["status"] == "supported"
    assert result["maintenance"]["repeatable_correction"] is True


def test_single_spacecraft_attribution_has_correct_relative_sign():
    result = attribute_event(
        SEED,
        SEED + np.array([0.0, 0.0, 0.0, 0.0, 1.0e-4, 0.0]),
        event={"delta_v_ric": [0.0, 1.0e-4, 0.0]},
        mean_motion_rad_s=N,
        covariance_matrix=np.eye(6) * 1.0e-10,
    )
    assert result["outcome"] == "attributed_within_model_set"
    assert result["best_tested"] == "deputy"
    assert result["margin_nats"] > 0
    assert {row["id"] for row in result["scores"]} == {"chief", "deputy", "both", "unknown"}


def test_equal_burn_control_is_explicitly_unattributed():
    result = attribute_event(
        SEED,
        SEED,
        event={"delta_v_ric": [0.0, 1.0e-4, 0.0]},
        mean_motion_rad_s=N,
        covariance_matrix=np.eye(6) * 1.0e-8,
    )
    assert result["outcome"] == "relative_only"
    assert result["margin_nats"] == 0.0


def test_portable_request_binds_pair_identity_and_schema():
    request = {
        "schema": SCHEMA_REQUEST,
        "epoch_utc": "2026-01-01T00:00:00Z",
        "objects": ["chief", "deputy"],
        "discovery": _discovery(),
        "confirmation": _confirmation(_passive_states()),
        "settings": {
            "mean_motion_rad_s": N,
            "target_state_ric": TARGET.tolist(),
            "candidates": list(SUPPORTED_CANDIDATES),
        },
    }
    result = evaluate_formation_interventions(request)
    assert result["schema"] == "oel.orbint.formation_intervention_report.v1"
    assert result["objects"] == ["chief", "deputy"]
    request["objects"] = ["chief", "chief"]
    with pytest.raises(ValueError, match="distinct chief and deputy"):
        evaluate_formation_interventions(request)


def test_installed_route_requires_content_pin():
    request = {
        "schema": SCHEMA_REQUEST,
        "epoch_utc": "2026-01-01T00:00:00Z",
        "objects": ["chief", "deputy"],
        "discovery": _discovery(),
        "confirmation": _confirmation(_passive_states()),
        "settings": {
            "mean_motion_rad_s": N,
            "target_state_ric": TARGET.tolist(),
            "candidates": ["natural_motion", "acquisition"],
        },
    }
    pin = canonical_digest(_jsonable(request))
    result = dispatch("evaluate_formation_interventions", {"request": request, "expected_sha256": pin})
    assert result["request_sha256"] == pin
    with pytest.raises(ValueError, match="Changed formation intervention request"):
        dispatch("evaluate_formation_interventions", {"request": request, "expected_sha256": "0" * 64})


@pytest.mark.parametrize("sign, participant", [(1, "deputy"), (-1, "chief")])
def test_event_precedes_coast_to_later_measurement(sign, participant):
    event = {"delta_v_ric": [0.0, 1e-4, 0.0]}
    after = SEED.copy()
    after[4] += sign * 1e-4
    later = RelativeLinearDynamics.hcw(N, numeric_backend="python").propagate(after, 20.0)
    args = dict(event=event, mean_motion_rad_s=N, covariance_matrix=np.diag([1e-6] * 3 + [1e-12] * 3))
    result = attribute_event(SEED, later, elapsed_s=20.0, **args)
    assert result["best_tested"] == participant
    assert result["scores"][0]["joint_nis"] < 1e-12
    assert result["scores"][0]["adequate"]
    mistimed = attribute_event(SEED, later, elapsed_s=0.0, **args)
    assert mistimed["margin_nats"] > 2
    assert mistimed["outcome"] == "no_supported_hypothesis"
    assert mistimed["best_tested"] is None
    assert not any(row["adequate"] for row in mistimed["scores"])


def test_relative_only_change_and_null_do_not_identify_a_participant():
    args = dict(mean_motion_rad_s=N, covariance_matrix=np.eye(6) * 1e-12)
    after = SEED.copy()
    after[4] += 1e-4
    result = attribute_event(SEED, after, event={"relative_delta_v_ric": [0.0, 1e-4, 0.0]}, **args)
    assert result["outcome"] == "relative_only"
    assert result["best_tested"] is None
    result = attribute_event(
        SEED, SEED, event={"chief_delta_v_ric": [0, 1e-4, 0], "deputy_delta_v_ric": [0, 2e-4, 0]}, **args
    )
    assert result["scores"][0]["id"] == "unknown"
    assert result["outcome"] == "relative_only"
    assert result["best_tested"] is None


@pytest.mark.parametrize("settings", [{"elapsed_s": -1}, {"min_upper_tail": 1}, {"min_margin_nats": 0}])
def test_event_rejects_invalid_timing_or_gates(settings):
    with pytest.raises(ValueError):
        attribute_event(SEED, SEED, event={"delta_v_ric": [0, 1e-4, 0]}, mean_motion_rad_s=N, **settings)


def test_event_adequacy_is_configurable_and_preserves_margin():
    post = SEED + np.array([0.004, 0.0, 0.0, 0.0, 1e-4, 0.0])
    args = dict(event={"delta_v_ric": [0, 1e-4, 0]}, mean_motion_rad_s=N, covariance_matrix=np.eye(6) * 1e-6)
    args["covariance_matrix"][3:, 3:] *= 1e-6
    accepted = attribute_event(SEED, post, **args)
    rejected = attribute_event(SEED, post, min_upper_tail=0.05, **args)
    assert accepted["best_tested"] == "deputy"
    assert rejected["outcome"] == "no_supported_hypothesis"
    assert accepted["margin_nats"] == rejected["margin_nats"]
    assert 0.01 < accepted["scores"][0]["upper_tail"] < 0.05
    with pytest.raises(ValueError, match="one impulse convention"):
        attribute_event(SEED, post, event={"delta_v_ric": [0, 1e-4, 0], "relative_delta_v_ric": [0, 1e-4, 0]},
                        mean_motion_rad_s=N)


def _maintenance_case(event_times, *, times=TIMES_CONFIRMATION, minimum=1e-9, magnitude=1e-4, max_gap=None):
    states = _feedback(SEED, times, N, TARGET, max_accel_km_s2=1e-5, origin_s=200.0)
    events = [{"time_s": t, "delta_v_ric": [0, magnitude, 0]} for t in event_times]
    return compare_intervention_hypotheses(
        _discovery(),
        _arc(times, states),
        mean_motion_rad_s=N,
        candidates=("natural_motion", "maintenance"),
        settings={
            "maintenance": {
                "events": events,
                "max_accel_km_s2": 1e-5,
                "min_event_delta_v_km_s": minimum,
                "max_event_gap_s": max_gap,
            }
        },
    )["maintenance"]


@pytest.mark.parametrize("events", [(600, 610), (590, 610), (600, 1300), (600, 1301), (600, 1350)])
def test_maintenance_cannot_reuse_one_interval_or_look_past_last_observation(events):
    evidence = _maintenance_case(events)
    assert evidence["material_event_count"] == 2
    assert evidence["matched_event_count"] < 2
    assert evidence["status"] == "insufficient_evidence"
    assert not evidence["repeatable_correction"]


def test_maintenance_needs_observations_on_both_sides_without_a_gap():
    times = np.array([300, 400, 500, 900, 1000, 1100, 1200, 1300], dtype=float)
    evidence = _maintenance_case([890, 1100], times=times)
    assert evidence["matched_event_count"] == 1
    assert evidence["status"] == "insufficient_evidence"
    assert evidence["event_matches"][0]["status"] == "gap"
    assert evidence["event_matches"][1]["bracket_s"] == [1000.0, 1200.0]


def test_zero_impulses_cannot_become_evidence_by_lowering_the_threshold():
    evidence = _maintenance_case([400, 600], minimum=0.0, magnitude=0.0)
    assert evidence["material_event_count"] == 0
    assert evidence["status"] == "insufficient_evidence"
    with pytest.raises(ValueError, match="min_event_delta"):
        _maintenance_case([400, 600], minimum=-1.0)


def test_achieved_geometry_tracks_the_same_moving_reference_as_feedback():
    result = compare_intervention_hypotheses(
        _discovery(),
        _confirmation(_passive_states()),
        mean_motion_rad_s=N,
        target_state_ric=SEED,
        candidates=("natural_motion", "acquisition"),
        settings={"geometry_tolerance_km": 1e-6},
    )
    assert result["achieved"]["status"] == "within_tolerance"
    assert result["geometry"]["position_rms_km"] < 1e-10
    assert result["maintenance"]["metrics"] == result["geometry"]
    assert result["acquisition"]["status"] != "supported"


def test_declared_gap_limit_can_withhold_apparent_repeat_without_changing_forecast():
    regular = _maintenance_case([400, 600], max_gap=100)
    assert regular["repeatable_correction"]
    assert [row["bracket_s"] for row in regular["event_matches"]] == [[300.0, 500.0], [500.0, 700.0]]
    strict = _maintenance_case([400, 600], max_gap=99)
    assert strict["matched_event_count"] == 0
    assert [row["status"] for row in strict["event_matches"]] == ["gap", "gap"]
    with pytest.raises(ValueError, match="max_event_gap_s"):
        _maintenance_case([400, 600], max_gap=0)


def test_control_schedule_survives_missing_and_off_grid_observations():
    # A complete feedback history with 100 s updates, then partial observations.
    full = _controlled_states()
    times = np.array([250.0, 300.0, 700.0, 825.0, 1300.0])
    report = compare_intervention_hypotheses(
        _discovery(),
        _arc(times, np.zeros((len(times), 6))),
        mean_motion_rad_s=N,
        candidates=("natural_motion", "acquisition"),
        settings={"acquisition": {"max_accel_km_s2": 1.0e-5, "control_times_s": TIMES_CONFIRMATION[:-1]}},
    )
    row = next(r for r in report["scores"] if r["id"] == "acquisition")
    predicted = np.array(row["predictions"])
    np.testing.assert_allclose(predicted[[1, 2, 4]], full[[0, 4, 10]], rtol=0, atol=1e-13)
    for i in [0, 3]:
        prefix = np.append(TIMES_CONFIRMATION[TIMES_CONFIRMATION < times[i]], times[i])
        expected = _feedback(SEED, prefix, N, TARGET, max_accel_km_s2=1e-5, origin_s=200.0)
        np.testing.assert_allclose(predicted[i], expected[-1], rtol=0, atol=1e-13)
    assert row["control_times_s"] == TIMES_CONFIRMATION[:-1].tolist()


@pytest.mark.parametrize("schedule", [[200], [1300], [500, 500], [600, 500], [np.nan], [[400]], [True], ["500"]])
def test_invalid_control_update_times_rejected(schedule):
    with pytest.raises(ValueError, match="control_times_s"):
        compare_intervention_hypotheses(
            _discovery(), _confirmation(_passive_states()), mean_motion_rad_s=N,
            candidates=("natural_motion", "maintenance"), settings={"maintenance": {"control_times_s": schedule}},
        )


def test_empty_command_schedule_holds_first_command_and_switch_anchors_updates():
    times = [350, 375, 500, 700]
    held = simulate_feedback(SEED, times, N, max_accel_km_s2=1e-5, control_times_s=[])
    np.testing.assert_array_equal(held[0], SEED)
    single = simulate_feedback(SEED, [350, 700], N, max_accel_km_s2=1e-5)
    np.testing.assert_array_equal(held[-1], single[-1])
    settings = {"switch_time_s": 350, "control_times_s": [450], "max_accel_km_s2": 1e-5}
    result = compare_intervention_hypotheses(
        _discovery(), _confirmation(_passive_states()), mean_motion_rad_s=N,
        candidates=("natural_motion", "reconfiguration"), settings={"reconfiguration": settings},
    )
    model = next(r for r in result["scores"] if r["id"] == "reconfiguration")
    switch_state = RelativeLinearDynamics.hcw(N, numeric_backend="python").state_transition_matrix(150) @ SEED
    expected = simulate_feedback(switch_state, [350, 450, 1300], N, max_accel_km_s2=1e-5)
    np.testing.assert_allclose(model["predictions"][-1], expected[-1], atol=1e-13, rtol=0)
    settings["control_times_s"] = [325]
    with pytest.raises(ValueError, match="control_times_s"):
        compare_intervention_hypotheses(
            _discovery(), _confirmation(_passive_states()), mean_motion_rad_s=N,
            candidates=("natural_motion", "reconfiguration"), settings={"reconfiguration": settings},
        )
