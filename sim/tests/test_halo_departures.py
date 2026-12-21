"""Focused controls for near-family and open-arc cislunar diagnostics."""

import numpy as np
import pytest

from sim.estimation.halo_departures import (
    compare_open_arc,
    dispatch,
    fit_near_family,
    fit_open_arc,
    recurrence_diagnostics,
    transverse_departures,
)
from sim.estimation.periodic_orbits import correct_member, trajectory


def _circular_arc():
    times = np.arange(0.0, 2401.0, 300.0)
    omega = 0.002
    radius = 9000.0
    reference = np.column_stack(
        (
            radius * np.cos(omega * times),
            radius * np.sin(omega * times),
            np.full(times.shape, 500.0),
            -radius * omega * np.sin(omega * times),
            radius * omega * np.cos(omega * times),
            np.zeros(times.shape),
        )
    )
    departure = np.zeros_like(reference)
    departure[:, 0] = 15.0
    departure[:, 2] = 4.0
    departure[:, 5] = 1.0e-3
    return times, reference, reference + departure


def test_transverse_projection_separates_phase_from_fixed_departure():
    times, reference, observed = _circular_arc()
    report = transverse_departures(times, reference, observed)
    assert report["samples"] == len(times)
    assert report["intent_established"] is False
    assert report["transverse_position_rms_km"] > 1.0
    assert report["phase_shift_rms_s"] < 1.0e4
    assert len(report["rtn_position_error_km"]) == len(times)


def test_near_family_fit_keeps_bounds_and_returns_predictive_residuals():
    times, reference, observed = _circular_arc()
    result = fit_near_family(
        times,
        reference,
        observed,
        max_position_departure_km=100.0,
        max_velocity_departure_km_s=0.01,
    )
    assert result["status"] == "fitted"
    assert result["rank"] == 5
    assert result["parameters"]["radial_position_km"] <= 100.0
    assert np.asarray(result["predictions"]).shape == observed.shape
    assert result["intent_established"] is False


def test_recurrence_uses_one_declared_period_and_rejects_short_arc():
    times = np.arange(0.0, 10.0, 1.0)
    states = np.column_stack(
        (np.cos(times), np.sin(times), np.ones(len(times)), -np.sin(times), np.cos(times), np.zeros(len(times)))
    )
    complete = recurrence_diagnostics(times, states, 2.0, position_tolerance_km=0.01, velocity_tolerance_km_s=0.01)
    assert complete["return_count"] == 8
    assert complete["recurring"] is False
    short = recurrence_diagnostics(times[:3], states[:3], 4.0)
    assert short["status"] == "insufficient_evidence"
    assert short["return_count"] == 0


def test_halo_open_arc_control_uses_existing_cr3bp_propagator():
    member = correct_member("L1_N")
    sample = trajectory(member)
    fit_times = np.array([0.0, 120.0, 240.0, 360.0])
    observations = sample(fit_times)
    result = fit_open_arc(fit_times, observations)
    assert result["model"] == "free_cartesian_cr3bp"
    np.testing.assert_allclose(result["predictions"], observations, atol=1.0e-4)
    assert result["rank"] >= 5


def test_open_arc_comparison_requires_future_holdout_and_reports_margin():
    times = np.arange(10.0, 40.0, 5.0)
    observed = np.column_stack(
        (times, times * 0.1, times * 0.0, np.ones(len(times)), np.full(len(times), 0.1), np.zeros(len(times)))
    )
    candidates = {"periodic": observed.copy(), "open": observed.copy()}
    candidates["open"][:, 0] += 1.0
    result = compare_open_arc(times, observed, forecast_origin_s=0.0, candidates=candidates)
    assert result["best_tested"] == "periodic"
    assert result["margin_nats"] > 0.0
    with pytest.raises(ValueError, match="strictly after"):
        compare_open_arc(times, observed, forecast_origin_s=20.0, candidates=candidates)


def test_route_dispatch_matches_python_owner():
    times, reference, observed = _circular_arc()
    result = dispatch(
        "transverse_departures",
        {"times_s": times, "reference_states": reference, "observed_states": observed},
    )
    assert result["schema"] == "oel.orbint.halo_departure.v1"
    with pytest.raises(ValueError, match="Unknown"):
        dispatch("not_a_route", {})
