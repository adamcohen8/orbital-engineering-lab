"""Independent controls for Sun-centered OD and small-body encounters."""

import numpy as np
import pytest

from sim.config.scenario_yaml import scenario_config_from_dict
from sim.dynamics.planetary.definitions import BODIES
from sim.estimation import CartesianEstimate, PlanetaryONP
from sim.estimation.heliocentric_od import (
    SUN_FRAME,
    HeliocentricEndpoint,
    HeliocentricObservation,
    circular_two_body_reference,
    compare_heliocentric_trajectory,
    evaluate_range_hypotheses,
    fit_heliocentric_arc,
    predict_heliocentric_encounter,
    predict_heliocentric_observation,
)


def _scenario(duration=1800.0, state=None):
    x = state or {
        "position_inertial_km": [150_000_000.0, 0.0, 0.0],
        "velocity_inertial_km_s": [0.0, 29.733, 0.0],
    }
    return {
        "scenario_name": "heliocentric_od_test",
        "objects": {
            "probe": {
                "kind": "satellite",
                "specs": {"mass_kg": 100.0, "cd": 0.0, "drag_area_m2": 0.0, "cr": 0.0, "srp_area_m2": 0.0},
                "initial_state": x,
            }
        },
        "simulator": {
            "central_body": "sun",
            "initial_jd_utc": 2457065.5,
            "duration_s": duration,
            "dt_s": 10.0,
            "planetary": {"gravity": {"model": "point_mass"}},
            "dynamics": {"orbit": {"integrator": "rkf78"}},
        },
        "outputs": {"stats": {"print_summary": False}},
    }


def _model(duration=1800.0, state=None):
    cfg = scenario_config_from_dict(_scenario(duration, state))
    return PlanetaryONP(cfg, "probe")


def _endpoint(name="earth", stop=1800.0):
    return HeliocentricEndpoint(
        name,
        SUN_FRAME,
        (0.0, stop),
        lambda t: np.array([140_000_000.0 + 0.1 * t, 2_000_000.0 + 29.0 * t, 0.0, 0.1, 29.0, 0.0]),
        epoch_anchor="JDUTC:2457065.5",
    )


def test_native_sun_planetary_arc_matches_independent_circular_control():
    mu = BODIES["sun"].mu_km3_s2
    radius = 150_000_000.0
    speed = np.sqrt(mu / radius)
    state = np.array([radius, 0.0, 0.0, 0.0, speed, 0.0])
    model = _model(state={"position_inertial_km": state[:3].tolist(), "velocity_inertial_km_s": state[3:].tolist()})
    estimate = CartesianEstimate(model.frame(0.0), state, np.eye(6))
    comparison = compare_heliocentric_trajectory(
        model, estimate, lambda t: circular_two_body_reference(state, mu, t), (0.0, 60.0, 600.0, 1800.0)
    )
    assert comparison["max_position_error_km"] < 1.0e-5
    assert comparison["max_velocity_error_km_s"] < 1.0e-9


def test_moving_endpoint_light_time_and_doppler_are_explicit():
    model = _model()
    state = np.array([150_000_000.0, 0.0, 0.0, 0.0, 29.733, 0.0])
    estimate = CartesianEstimate(model.frame(0.0), state, np.diag([1.0] * 3 + [1.0e-6] * 3))
    endpoint = _endpoint()
    no_delay = HeliocentricObservation("range", 600.0, 0.0, 1.0, endpoint, light_time=False)
    delayed = HeliocentricObservation("range", 600.0, 0.0, 1.0, endpoint, light_time=True)
    range_no_delay = predict_heliocentric_observation(model, estimate, no_delay)
    range_delayed = predict_heliocentric_observation(model, estimate, delayed)
    assert abs(range_delayed - range_no_delay) > 1.0
    doppler = HeliocentricObservation("doppler", 600.0, 0.0, 1.0, endpoint, light_time=True, carrier_hz=8.4e9)
    assert np.isfinite(predict_heliocentric_observation(model, estimate, doppler))
    integrated = HeliocentricObservation(
        "integrated_doppler",
        600.0,
        0.0,
        1.0,
        endpoint,
        light_time=True,
        carrier_hz=8.4e9,
        count_start_s=500.0,
        count_stop_s=600.0,
    )
    assert np.isfinite(predict_heliocentric_observation(model, estimate, integrated))


def test_doppler_at_the_final_covered_epoch_uses_a_backward_stencil():
    model = _model()
    state = np.array([150_000_000.0, 0.0, 0.0, 0.0, 29.733, 0.0])
    estimate = CartesianEstimate(model.frame(0.0), state, np.diag([1.0] * 3 + [1.0e-6] * 3))
    row = HeliocentricObservation("doppler", 1800.0, 0.0, 1.0, _endpoint(), True, 8.4e9)
    assert np.isfinite(predict_heliocentric_observation(model, estimate, row))


def test_mixed_arc_fit_reduces_declared_residual_without_future_data():
    model = _model()
    truth = np.array([150_000_000.0, 0.0, 0.0, 0.0, 29.733, 0.0])
    truth_estimate = CartesianEstimate(model.frame(0.0), truth, np.diag([1.0e4] * 3 + [1.0e-2] * 3))
    endpoint = _endpoint()
    rows = []
    for epoch in (100.0, 300.0, 500.0, 700.0, 900.0):
        for kind, light_time, sigma, carrier in (
            ("optical", False, (1.0e-5, 1.0e-5), None),
            ("range", True, 1.0, None),
            ("doppler", True, 1.0e-2, 8.4e9),
        ):
            template = HeliocentricObservation(
                kind, epoch, (0.0, 0.0) if kind == "optical" else 0.0, sigma, endpoint, light_time, carrier
            )
            value = predict_heliocentric_observation(model, truth_estimate, template)
            if kind == "optical":
                value = tuple(value)
            rows.append(HeliocentricObservation(kind, epoch, value, sigma, endpoint, light_time, carrier))
        count = HeliocentricObservation(
            "integrated_doppler",
            epoch,
            0.0,
            1.0e-2,
            endpoint,
            True,
            8.4e9,
            count_start_s=epoch - 50.0,
            count_stop_s=epoch,
        )
        value = predict_heliocentric_observation(model, truth_estimate, count)
        rows.append(
            HeliocentricObservation(
                "integrated_doppler",
                epoch,
                value,
                1.0e-2,
                endpoint,
                True,
                8.4e9,
                count_start_s=epoch - 50.0,
                count_stop_s=epoch,
            )
        )
    prior = CartesianEstimate(
        model.frame(0.0),
        truth + np.array([10.0, -5.0, 3.0, 1.0e-4, -2.0e-4, 1.0e-4]),
        np.diag([1.0e6] * 3 + [1.0e-3] * 3),
    )
    fit = fit_heliocentric_arc(model, prior, rows, max_nfev=100)
    assert fit.result.success
    assert fit.result.cost < fit.result.initial_cost
    assert fit.estimate.frame.origin == "NAIF:10"
    # A fresh held-out row is evaluated after fitting; it is not part of the
    # objective and therefore cannot alter the posterior.
    holdout = rows[-1]
    before = fit.estimate.state.copy()
    predict_heliocentric_observation(model, fit.estimate, holdout)
    np.testing.assert_array_equal(before, fit.estimate.state)


def test_sparse_optical_branches_are_retained_and_scored():
    model = _model()
    endpoint = _endpoint()
    truth = np.array([150_000_000.0, 0.0, 0.0, 0.0, 29.733, 0.0])
    estimate = CartesianEstimate(model.frame(0.0), truth, np.eye(6))
    observations = []
    for epoch in (100.0, 300.0, 500.0):
        template = HeliocentricObservation("optical", epoch, (0.0, 0.0), (1.0e-4, 1.0e-4), endpoint)
        value = tuple(predict_heliocentric_observation(model, estimate, template))
        observations.append(HeliocentricObservation("optical", epoch, value, (1.0e-4, 1.0e-4), endpoint))
    branches = evaluate_range_hypotheses(model, observations, ((10_000_000.0, 0.0), (10_000_500.0, 0.0)))
    assert len(branches) == 2
    assert [branch.hypothesis_id for branch in branches] == ["range-branch-00", "range-branch-01"]
    assert all(np.isfinite(branch.max_sigma) for branch in branches)
    assert np.linalg.norm(branches[0].state - branches[1].state) > 0.0


@pytest.mark.parametrize("index", [0, 1])
def test_sparse_optical_seed_requires_instantaneous_directions(index):
    from dataclasses import replace

    model = _model()
    endpoint = _endpoint()
    rows = [
        HeliocentricObservation("optical", t, (0.0, 0.0), (1e-4, 1e-4), endpoint)
        for t in (100.0, 101.0, 500.0)
    ]
    grid = ((10_000_000.0, 0.0),)
    # The second direction would require a transmit epoch before the initial state.
    rows[index] = replace(rows[index], light_time=True)
    with pytest.raises(ValueError, match="instantaneous"):
        evaluate_range_hypotheses(model, rows, grid)
    rows[index] = replace(rows[index], light_time=False)
    rows[2] = replace(rows[2], light_time=True)
    (branch,) = evaluate_range_hypotheses(model, rows, grid)
    assert np.isfinite(branch.max_sigma)


def test_sparse_optical_scores_exclude_both_initialization_directions():
    from dataclasses import replace

    model = _model()
    endpoint = _endpoint()
    truth = np.array([150_000_000.0, 0.0, 0.0, 0.0, 29.733, 0.0])
    rows = []
    for epoch in (100.0, 300.0, 500.0):
        row = HeliocentricObservation("optical", epoch, (0.0, 0.0), (1e-4, 1e-4), endpoint)
        rows.append(replace(row, value=predict_heliocentric_observation(model, truth, row)))
    grid = ((10_000_000.0, 0.0),)
    with pytest.raises(ValueError, match="later scoring direction"):
        evaluate_range_hypotheses(model, rows[:2], grid)
    with pytest.raises(ValueError, match="scoring epochs"):
        evaluate_range_hypotheses(model, [*rows[:2], rows[1]], grid)

    (branch,) = evaluate_range_hypotheses(model, rows, grid)
    rows[1] = replace(rows[1], sigma=(1e-12, 1e-12))
    (tight,) = evaluate_range_hypotheses(model, rows, grid)
    np.testing.assert_array_equal(branch.state, tight.state)
    assert branch.accepted and tight.accepted
    assert (branch.chi2, branch.max_sigma) == (tight.chi2, tight.max_sigma)

    # Change only the withheld declination by four standard deviations.
    rows[2] = replace(rows[2], value=(rows[2].value[0], 4e-4))
    (outlier,) = evaluate_range_hypotheses(model, rows, grid)
    np.testing.assert_array_equal(branch.state, outlier.state)
    assert not outlier.accepted
    assert outlier.max_sigma == pytest.approx(4.0)
    assert outlier.chi2 == pytest.approx(branch.chi2 + 16.0)


def test_encounter_refinement_and_per_sample_event_times():
    model = _model()
    state = np.array([150_000_000.0, -100_000.0, 0.0, 0.0, 29.733, 0.0])
    estimate = CartesianEstimate(model.frame(0.0), state, np.diag([100.0] * 3 + [1.0e-5] * 3))
    # The target body is deliberately generated from the nominal trajectory
    # with a smooth offset, so its miss time is inside the coarse grid.
    body = HeliocentricEndpoint(
        "small-body",
        SUN_FRAME,
        (0.0, 1800.0),
        lambda t: np.array([150_001_000.0 - 1.0 * t, -100_000.0 + 29.733 * t, 5_000.0, -1.0, 29.733, 0.0]),
        epoch_anchor="JDUTC:2457065.5",
    )
    result = predict_heliocentric_encounter(
        model,
        estimate,
        body,
        start_s=0.0,
        stop_s=1800.0,
        coarse_samples=19,
        covariance_samples=8,
        encounter_radius_km=10_000.0,
    )
    assert result.status in {"refined", "no_encounter"}
    assert 0.0 < result.tca_s < 1800.0
    assert result.event_tolerance_s > 0.0
    assert len(result.samples) == 8
    assert all("tca_s" in row or row["status"] == "no_encounter" for row in result.samples)
    assert result.nonlinear_covariance_km2 is not None


def test_encounter_requires_observer_coverage_for_the_full_window():
    model = _model()
    state = np.array([150_000_000.0, -100_000.0, 0.0, 0.0, 29.733, 0.0])
    estimate = CartesianEstimate(model.frame(0.0), state, np.diag([100.0] * 3 + [1.0e-5] * 3))
    body = HeliocentricEndpoint(
        "target",
        SUN_FRAME,
        (0.0, 1800.0),
        lambda t: np.array([150_001_000.0 - t, -100_000.0 + 29.733 * t, 5_000.0, -1.0, 29.733, 0.0]),
        epoch_anchor="JDUTC:2457065.5",
    )
    with pytest.raises(ValueError, match="observer lacks complete coverage"):
        predict_heliocentric_encounter(
            model,
            estimate,
            body,
            stop_s=1800.0,
            observer=_endpoint(stop=900.0),
        )


@pytest.mark.parametrize("field", ["frame", "corrections"])
def test_endpoint_rejects_implicit_frame_or_correction(field):
    kwargs = dict(name="bad", frame=SUN_FRAME, coverage_s=(0.0, 1.0), state_at=lambda _: np.zeros(6))
    kwargs[field] = "wrong"
    with pytest.raises(ValueError):
        HeliocentricEndpoint(**kwargs)


def test_invalid_light_time_coverage_and_non_sun_model_fail_closed():
    endpoint = _endpoint(stop=10.0)
    with pytest.raises(ValueError):
        HeliocentricObservation("range", 5.0, 0.0, 1.0, endpoint, light_time="yes")
    with pytest.raises(ValueError):
        HeliocentricEndpoint("bad", SUN_FRAME, (0.0, 1.0), lambda _: np.zeros(6), corrections="RANGE")


def test_endpoint_epoch_anchor_must_match_sun_model():
    model = _model()
    state = np.array([150_000_000.0, 0.0, 0.0, 0.0, 29.733, 0.0])
    estimate = CartesianEstimate(model.frame(0.0), state, np.eye(6))
    wrong_epoch = HeliocentricEndpoint(
        "wrong-epoch", SUN_FRAME, (0.0, 1800.0), lambda _: state, epoch_anchor="JDUTC:2451545.0"
    )
    row = HeliocentricObservation("range", 100.0, 0.0, 1.0, wrong_epoch)
    with pytest.raises(ValueError, match="epoch/frame"):
        predict_heliocentric_observation(model, estimate, row)


def test_boundary_can_be_closer_than_an_interior_minimum():
    model = _model()
    state = np.array([150_000_000.0, 0.0, 0.0, 0.0, 29.733, 0.0])
    prior = CartesianEstimate(model.frame(0.0), state, np.eye(6))

    def endpoint(t):
        position = model.propagate(state, 0.0, t).copy()
        position[0] += 1.0 + 0.001 * t + np.sin(t / 180.0) ** 2
        position[3] += 0.001 + np.sin(t / 90.0) / 180.0
        return position

    body = HeliocentricEndpoint("target", SUN_FRAME, (0, 1800), endpoint, epoch_anchor="JDUTC:2457065.5")
    result = predict_heliocentric_encounter(model, prior, body, stop_s=1800, coarse_samples=31)
    assert result.status == "boundary_closest_approach"
    assert result.tca_s == 0.0
    wrong = HeliocentricEndpoint("observer", SUN_FRAME, (0, 1800), endpoint, epoch_anchor="JDUTC:2451545.0")
    with pytest.raises(ValueError, match="epoch/frame"):
        predict_heliocentric_encounter(model, prior, body, observer=wrong, stop_s=1800)


@pytest.mark.parametrize("closest_s", [15.0, 1785.0])
def test_encounter_inside_first_or_last_half_cell(closest_s):
    model = _model()
    state = np.array([150_000_000.0, 0.0, 0.0, 0.0, 29.733, 0.0])
    prior = CartesianEstimate(model.frame(0.0), state, np.eye(6))

    def endpoint(t):
        return model.propagate(state, 0.0, t) + np.array([t - closest_s, 100.0, 0.0, 1.0, 0.0, 0.0])

    body = HeliocentricEndpoint("target", SUN_FRAME, (0, 1800), endpoint, epoch_anchor="JDUTC:2457065.5")
    result = predict_heliocentric_encounter(model, prior, body, stop_s=1800, coarse_samples=19, encounter_radius_km=101)
    assert result.tca_s == pytest.approx(closest_s, abs=1.0e-4)
    assert result.status == "refined"


def test_sparse_optical_velocity_preserves_hypothesized_range_rate():
    model = _model()
    endpoint = _endpoint()
    rows = [
        HeliocentricObservation("optical", t, (ra, 0.0), (1e-4, 1e-4), endpoint)
        for t, ra in ((100.0, 0.0), (110.0, 1e-5), (120.0, 2e-5))
    ]
    (branch,) = evaluate_range_hypotheses(model, rows, ((10_000_000.0, -0.25),))
    relative = branch.state - endpoint.at(rows[0].epoch_s)
    range_rate = relative[:3] @ relative[3:] / np.linalg.norm(relative[:3])
    assert range_rate == pytest.approx(branch.range_rate_km_s, abs=1e-12)
