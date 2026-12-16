"""Regression checks for discrete maneuver handling."""

import numpy as np
import pytest

from sim.config.scenario_yaml import scenario_config_from_dict
from sim.estimation.arc_maneuvers import (
    ManeuverEvent,
    ManeuverSchedule,
    detect_unscheduled_maneuvers,
    event_state_jacobian,
    fit_maneuver_parameters,
    fit_maneuver_schedule,
    maneuver_covariance_at,
    propagate_maneuver_sensitivities,
    propagate_with_maneuvers,
    recover_maneuver,
)
from sim.estimation.od_dynamics import PlanetaryONP
from sim.tests.test_planetary_onp import scenario


def _propagate(state, duration, start):
    result = np.asarray(state, dtype=float).copy()
    result[:3] += result[3:] * duration
    return result


def test_scheduled_impulse_is_applied_once_in_chronological_order():
    schedule = ManeuverSchedule(
        (
            ManeuverEvent(2.0, [0.0, 1.0e-3, 0.0], identifier="first"),
            ManeuverEvent(5.0, [0.0, 0.0, -2.0e-3], identifier="second"),
        )
    )
    state = propagate_with_maneuvers([0.0, 0.0, 0.0, 1.0, 2.0, 3.0], 0.0, 10.0, schedule, _propagate)
    expected = np.array([10.0, 20.008, 29.99, 1.0, 2.001, 2.998])
    np.testing.assert_allclose(state, expected, atol=1.0e-12)
    assert schedule.parameter_names == (
        "first.delta_v_x",
        "first.delta_v_y",
        "first.delta_v_z",
        "second.delta_v_x",
        "second.delta_v_y",
        "second.delta_v_z",
    )


def test_event_jacobian_and_covariance_include_timing_execution_error():
    event = ManeuverEvent(2.0, [0.0, 1.0e-3, 0.0], np.eye(3) * 1.0e-10, time_sigma_s=0.5, identifier="burn")

    def derivative(_time, state):
        return np.r_[state[3:], [0.0, 0.0, -1.0e-6]]

    jacobian = event_state_jacobian(event, [0, 0, 0, 1, 2, 3], [0, 0, 0, 1, 2.001, 3], derivative=derivative)
    assert jacobian.shape == (6, 4)
    np.testing.assert_allclose(jacobian[:3, :3], 0.0)
    np.testing.assert_allclose(jacobian[3:, :3], np.eye(3))
    np.testing.assert_allclose(jacobian[:, 3], [0.0, -1.0e-3, 0.0, 0.0, 0.0, 0.0])
    covariance = maneuver_covariance_at(jacobian, schedule_covariance(event), np.diag([1.0, 1.0, 1.0, 1.0, 1.0, 2.0]))
    assert covariance.shape == (6, 6)
    assert covariance[5, 5] == pytest.approx(4.0e-10)


def schedule_covariance(event):
    return ManeuverSchedule((event,)).covariance()


def test_unscheduled_detection_and_recovery_are_auditable():
    times = np.arange(5.0)
    residuals = np.zeros((5, 6))
    residuals[3, 3:] = [0.0, 0.0, 0.02]
    covariances = np.tile(np.eye(6)[None, :, :] * 1.0e-6, (5, 1, 1))
    candidates = detect_unscheduled_maneuvers(times, residuals, covariances, threshold_sigma=3.0)
    assert len(candidates) == 1
    event = recover_maneuver(times, residuals, covariances, candidates[0])
    assert event.identifier == "recovered_3"
    assert event.time_s == 3.0
    np.testing.assert_allclose(event.delta_v_km_s, [0.0, 0.0, 0.02])
    assert event.covariance_km2_s2[2, 2] == pytest.approx(2.0e-6)


def test_maneuver_fit_uses_shared_arc_calibration():
    names = ("burn.delta_v_x", "burn.delta_v_y")
    prior = np.diag([0.1**2, 0.1**2])
    design = np.eye(2)
    fit = fit_maneuver_parameters(names, [0.0, 0.0], [0.0, 0.0], prior, [0.01, -0.02], [0.0, 0.0], design, sigma=0.001)
    np.testing.assert_allclose(fit.values, [0.01, -0.02], atol=3.0e-6)
    assert fit.covariance.shape == (2, 2)


@pytest.mark.parametrize(
    "event",
    [ManeuverEvent(1.0, [0.0, 0.0, 0.0], identifier="x")],
)
def test_schedule_rejects_invalid_ordering(event):
    with pytest.raises(ValueError):
        ManeuverSchedule((event, ManeuverEvent(1.0, [0.0, 0.0, 0.0], identifier="y")))


def test_schedule_values_are_readonly_and_ids_are_unique_after_stripping():
    event = ManeuverEvent(1.0, [1.0e-4, 0.0, 0.0], identifier="  burn  ")
    assert event.identifier == "burn"
    values = ManeuverSchedule((event,)).values()
    assert not values.flags.writeable
    with pytest.raises(ValueError):
        values[0] = 0.0
    with pytest.raises(ValueError, match="unique"):
        ManeuverSchedule((event, ManeuverEvent(2.0, [0.0, 0.0, 0.0], identifier="burn")))


def test_detection_uses_neighbor_cross_covariance_and_recovery_preserves_it():
    times = np.arange(4.0)
    residuals = np.zeros((4, 6))
    residuals[2, 3:] = [0.0, 0.0, 0.02]
    full = np.eye(24) * 1.0e-6
    # Correlation between adjacent epochs changes the jump uncertainty.  The
    # block is PSD and should be consumed by both whitening and recovery.
    full[12:18, 6:12] = full[6:12, 12:18] = np.eye(6) * 0.8e-6
    candidates = detect_unscheduled_maneuvers(times, residuals, full, threshold_sigma=3.0)
    assert len(candidates) == 1
    event = recover_maneuver(times, residuals, full, candidates[0])
    assert event.covariance_km2_s2[2, 2] == pytest.approx(0.4e-6)


def test_fixed_event_covariance_does_not_invent_variance():
    schedule = ManeuverSchedule((ManeuverEvent(1.0, [0.0, 0.0, 0.0]),))
    np.testing.assert_array_equal(schedule.covariance(), np.zeros((3, 3)))


def test_native_planetary_onp_event_map_and_post_event_fit():
    """A real Mars ONP trajectory supplies a complete upstream/downstream map."""

    cfg = scenario_config_from_dict(scenario("mars", duration=220.0))
    model = PlanetaryONP(cfg, "probe")
    initial = np.array([4000.0, 100.0, 200.0, -0.1, 3.0, 0.2])
    times = np.array([20.0, 60.0, 110.0, 140.0, 180.0])

    def native(state, duration_s, epoch_s):
        return model.propagate(state, epoch_s, epoch_s + duration_s)

    nominal_schedule = ManeuverSchedule((ManeuverEvent(100.0, [0.0, 0.0, 0.0], time_sigma_s=2.0, identifier="burn"),))
    truth_schedule = ManeuverSchedule(
        (ManeuverEvent(100.0, [8.0e-5, -1.2e-4, 5.0e-5], time_sigma_s=2.0, identifier="burn"),)
    )
    nominal = propagate_maneuver_sensitivities(initial, 0.0, times, nominal_schedule, native)
    truth = propagate_maneuver_sensitivities(initial, 0.0, times, truth_schedule, native)
    assert nominal.states.shape == (len(times), 6)
    assert nominal.sensitivities.shape == (len(times), 6, 4)
    assert nominal.initial_sensitivities.shape == (len(times), 6, 6)

    # Use only post-event positions for the solve.  This exercises the actual
    # ONP state before the burn, the discrete jump, and the downstream arc.
    keep = times >= 100.0
    fit = fit_maneuver_schedule(
        nominal_schedule,
        truth.states[keep, :3].ravel(),
        nominal.states[keep, :3].ravel(),
        nominal.sensitivities[keep, :3, :].reshape(-1, 4),
        sigma=1.0e-7,
        prior_covariance=np.diag([1.0e-4**2] * 3 + [2.0**2]),
    )
    np.testing.assert_allclose(fit.values[:3], truth_schedule.values()[:3], rtol=2.0e-3, atol=2.0e-8)

    # Independent timing derivative: perturb the event epoch and rerun the
    # complete split propagation, rather than reusing the sensitivity utility.
    time_index = 3
    step = 1.0e-3
    plus = propagate_with_maneuvers(
        initial,
        0.0,
        times[-1],
        truth_schedule.at(truth_schedule.values() + np.eye(4)[time_index] * step),
        native,
    )
    minus = propagate_with_maneuvers(
        initial,
        0.0,
        times[-1],
        truth_schedule.at(truth_schedule.values() - np.eye(4)[time_index] * step),
        native,
    )
    finite_difference = (plus - minus) / (2.0 * step)
    np.testing.assert_allclose(truth.sensitivities[-1, :, time_index], finite_difference, rtol=2.0e-4, atol=2.0e-9)


def test_zero_variance_component_and_timing_discontinuity_are_not_hidden():
    from sim.estimation.arc_maneuvers import propagate_maneuver_sensitivities

    covariance = np.tile(np.diag([1, 1, 1, 1e-20, 1e-20, 0]), (2, 1, 1))
    jump = np.zeros((2, 6))
    jump[1, 3] = 1e-7
    assert detect_unscheduled_maneuvers([0, 1], jump, covariance)
    jump[1, 5] = 1e-8
    with pytest.raises(ValueError, match="zero covariance"):
        detect_unscheduled_maneuvers([0, 1], jump, covariance)
    event = ManeuverEvent(1, [0, 0.001, 0], time_sigma_s=0.1)
    with pytest.raises(ValueError, match="straddles"):
        propagate_maneuver_sensitivities(np.zeros(6), 0, [1, 2], ManeuverSchedule((event,)), lambda x, dt, t: x)


def test_sensitivity_propagation_rejects_nonfinite_start_epoch():
    with pytest.raises(ValueError, match="start_time_s must be finite"):
        propagate_maneuver_sensitivities(
            np.zeros(6),
            np.nan,
            [0.0],
            ManeuverSchedule(),
            lambda x, dt, t: x,
        )


def test_mars_timing_recovery_uses_nonzero_nominal_maneuver():
    from dataclasses import replace

    from sim.estimation.arc_maneuvers import fit_maneuver_schedule, propagate_maneuver_sensitivities

    model = PlanetaryONP(scenario_config_from_dict(scenario("mars", duration=220.0)), "probe")
    x = [4000.0, 100.0, 200.0, -0.1, 3.0, 0.2]
    nominal = ManeuverEvent(75.0, [0.0001, -0.0002, 0.00008], np.eye(3) * 1e-8, time_sigma_s=2.0)

    def run(event):
        return propagate_maneuver_sensitivities(
            x,
            0.0,
            [40.0, 90.0, 125.0, 170.0, 210.0],
            ManeuverSchedule((event,)),
            lambda x, dt, t: model.propagate(x, t, t + dt),
        )

    p = run(nominal)
    b = run(replace(nominal, time_s=75.4))
    fit = fit_maneuver_schedule(
        ManeuverSchedule((nominal,)),
        b.states[:, :3].ravel(),
        p.states[:, :3].ravel(),
        p.sensitivities[:, :3].reshape(-1, 4),
        sigma=1e-7,
    )
    assert fit.values[3] == pytest.approx(75.4, abs=0.001)
