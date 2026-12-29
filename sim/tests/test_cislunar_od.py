"""Focused cislunar tracking controls for the ideal Earth--Moon CR3BP."""

import numpy as np
import pytest

from sim.dynamics.orbit.cr3bp import cr3bp_halo_seed_state_km_s, propagate_cr3bp_state
from sim.estimation.cislunar_od import (
    CislunarCR3BP,
    CislunarObservation,
    CislunarSensor,
    analyze_cislunar_observability,
    apply_cislunar_link_controls,
    filter_cislunar_joint_od,
    fit_cislunar_joint_od,
    generate_cislunar_observations,
    joint_state_parameter_names,
    predict_cislunar_observation,
    run_cislunar_pair_study,
)


def _fixture(*, clocks=False):
    model = CislunarCR3BP(3600.0, adaptive_atol=1.0e-9, adaptive_rtol=1.0e-9)
    state = np.hstack(
        [
            cr3bp_halo_seed_state_km_s(family="l1_large"),
            cr3bp_halo_seed_state_km_s(family="nrho"),
        ]
    )
    if clocks:
        state = np.hstack((state, [1.0e-6, 2.0e-10, -1.0e-6, -1.0e-10]))
    sensors = (
        CislunarSensor("inter_range", sigma=0.02, name="crosslink_range"),
        CislunarSensor("inter_range_rate", sigma=2.0e-5, name="crosslink_doppler"),
        CislunarSensor(
            "station_range",
            target="a",
            sigma=0.1,
            station_body="earth",
            station_latitude_rad=0.3,
            station_longitude_rad=1.1,
            minimum_elevation_deg=-10.0,
            name="earth_station",
        ),
        CislunarSensor(
            "station_bearing",
            target="b",
            sigma=(2.0e-5, 2.0e-5),
            station_body="moon",
            station_latitude_rad=-0.2,
            station_longitude_rad=0.4,
            minimum_elevation_deg=-10.0,
            name="lunar_optical",
        ),
    )
    return model, state, sensors


def test_cr3bp_joint_transition_matches_independent_state_propagation():
    model, state, _ = _fixture()
    propagated, transition = model.transition(state, 0.0, 120.0)
    expected = np.hstack(
        (
            propagate_cr3bp_state(
                state[:6],
                120.0,
                0.0,
                integrator="dopri5",
                adaptive_atol=1.0e-9,
                adaptive_rtol=1.0e-9,
                numeric_backend="python",
            ),
            propagate_cr3bp_state(
                state[6:12],
                120.0,
                0.0,
                integrator="dopri5",
                adaptive_atol=1.0e-9,
                adaptive_rtol=1.0e-9,
                numeric_backend="python",
            ),
        )
    )
    np.testing.assert_allclose(propagated, expected, rtol=0.0, atol=2.0e-8)
    direction = np.array([0.2, -0.1, 0.3, 2.0e-5, -1.0e-5, 1.0e-5] * 2)
    plus = model.propagate(state + direction * np.array([1.0e-3] * 6 + [1.0e-3] * 6), 0.0, 120.0)
    minus = model.propagate(state - direction * np.array([1.0e-3] * 6 + [1.0e-3] * 6), 0.0, 120.0)
    np.testing.assert_allclose(transition[:12, :12] @ direction, (plus - minus)[:12] / 2.0e-3, rtol=2.0e-5, atol=2.0e-5)


@pytest.mark.parametrize(
    "clocks, names, tail, expected",
    [
        (False, ("range",), [1.0], 337001.0),
        (True, ("range",), [0.0, 0.0, 1.0e-6, 0.0, 1.0], 337001.299792458),
        (False, ("a", "b", "c", "range"), [2.0, 3.0, 4.0, 1.0], 337001.0),
    ],
)
def test_generated_range_uses_truth_clock_and_bias_layout(clocks, names, tail, expected):
    model = CislunarCR3BP(3600.0)
    truth = np.zeros(12 + len(tail))
    truth[[0, 6]] = [30000.0, 367000.0]
    truth[12:] = tail
    sensor = CislunarSensor("inter_range", sigma=0.1, bias_name="range")
    packet = generate_cislunar_observations(
        model, truth, [0.0], [sensor], add_noise=False, estimate_clocks=clocks, bias_names=names
    )
    (row,) = packet.observations
    assert row.bias_name == "range"
    assert row.value[0] == pytest.approx(expected, abs=1.0e-9)


@pytest.mark.parametrize(
    "size, names, error",
    [
        (12, ("range",), "truth_state has 12 elements"),
        (14, ("range",), "truth_state has 14 elements"),
        (14, ("range", "range"), "bias_names must be unique"),
        (13, ("other",), "unestimated bias 'range'"),
    ],
)
def test_generated_range_rejects_invalid_bias_layout_before_sampling(size, names, error):
    model = CislunarCR3BP(3600.0)
    sensor = CislunarSensor("inter_range", bias_name="range")
    with pytest.raises(ValueError, match=error):
        generate_cislunar_observations(model, np.zeros(size), [], [sensor], bias_names=names)


@pytest.mark.parametrize("kind", ["inter_bearing", "station_bearing", "body_bearing", "state_position"])
def test_generated_observations_reject_unsupported_additive_bias(kind):
    model = CislunarCR3BP(3600.0)
    sensor = CislunarSensor(kind, bias_name="offset")
    with pytest.raises(ValueError, match="does not support an additive sensor bias"):
        generate_cislunar_observations(model, np.zeros(13), [], [sensor], bias_names=("offset",))


def test_clocks_outages_visibility_and_measurement_units_are_retained():
    model, truth, sensors = _fixture(clocks=True)
    observations = generate_cislunar_observations(
        model,
        truth,
        [0.0, 300.0, 600.0],
        sensors,
        add_noise=False,
        outage_intervals=[(250.0, 350.0)],
    )
    assert observations.requested_count == 12
    assert observations.omitted_count == 4
    assert any("outage" in reason for reason in observations.omission_reasons)
    cross = observations.by_kind("inter_range")[0]
    state_at_epoch = model.state_at(truth, cross.time_s)
    predicted = predict_cislunar_observation(model, state_at_epoch, cross, estimate_clocks=True)
    np.testing.assert_allclose(predicted, cross.value, atol=1.0e-10)
    assert observations.by_kind("station_bearing")
    assert observations.by_kind("station_bearing")[0].value.size == 2


@pytest.mark.parametrize("body", ["earth", "moon"])
def test_station_negative_elevation_mask_does_not_allow_a_path_through_the_primary(body):
    model, truth, _ = _fixture()
    sensor = CislunarSensor("station_range", station_body=body, minimum_elevation_deg=-10.0)
    station = model.station_state(sensor)[:3]
    # Both endpoints are on or outside the body, but this chord dips inside.
    truth[6:9] = station + [-100.0, 2000.0, 0.0]
    packet = generate_cislunar_observations(model, truth, [0.0], [sensor], add_noise=False)
    assert packet.omitted_count == 1
    assert "primary_occultation" in packet.omission_reasons[0]
    # A tangent only touches the surface at the station.
    truth[6:9] = station + [0.0, 2000.0, 0.0]
    assert model.visibility(truth, sensor, 0.0) == (True, "visible")


def test_joint_batch_preserves_crosslink_only_ambiguity_and_reports_rank():
    model, truth, _ = _fixture()
    sensors = (CislunarSensor("inter_range", sigma=0.1, name="crosslink"),)
    observations = generate_cislunar_observations(model, truth, [0.0, 240.0, 480.0, 720.0], sensors, add_noise=False)
    covariance = np.diag(np.full(12, 10.0**2))
    candidate = truth.copy()
    candidate[:3] += [5.0, -2.0, 1.0]
    result = fit_cislunar_joint_od(model, candidate, covariance, observations, estimate_clocks=False, max_nfev=4)
    assert result.state.shape == (12,)
    assert result.residuals.size == len(observations.observations)
    assert result.data_rank < 12
    assert result.ambiguity_status == "prior_dominated_or_ambiguous"
    assert result.batch.diagnostics["failure_classification"] == "non_observability"


@pytest.mark.parametrize("clocks, count", [(False, 2), (False, 4), (True, 2)])
def test_ekf_bias_derivative_and_update_follow_the_named_layout(clocks, count):
    from sim.estimation.cislunar_od import _measurement_jacobian

    model = CislunarCR3BP(3600.0)
    offset = 16 if clocks else 12
    state = np.zeros(offset + count)
    state[[0, 6]] = [30000.0, 367000.0]
    covariance = np.diag([1.0e-6] * offset + [1.0] * count)
    row = CislunarObservation(0.0, "inter_range", 337001.0, 0.02, clocked=False, bias_name="range")
    names = ("range", "other", "third", "fourth")[:count]
    results = []
    for order in (names, names[::-1]):
        _, jacobian = _measurement_jacobian(model, state, row, order, clocks)
        assert jacobian[0, offset + order.index("range")] == pytest.approx(1.0, abs=5.0e-8)
        record = filter_cislunar_joint_od(
            model, state, covariance, [row], estimator="ekf", estimate_clocks=clocks, bias_names=order
        ).records[0]
        indices = list(range(offset)) + [offset + order.index(name) for name in names]
        results.append((record.filtered_state[indices], record.filtered_covariance[np.ix_(indices, indices)]))
    np.testing.assert_array_equal(results[0][0], results[1][0])
    np.testing.assert_array_equal(results[0][1], results[1][1])


def test_filter_and_smoother_support_both_joint_estimators():
    model, truth, sensors = _fixture()
    observations = generate_cislunar_observations(model, truth, [0.0, 300.0, 600.0], sensors[:2], add_noise=False)
    covariance = np.diag(np.full(12, 2.0**2))
    prior = truth.copy()
    prior[:12] += 0.1
    for estimator in ("ekf", "ukf"):
        history = filter_cislunar_joint_od(model, prior, covariance, observations, estimator=estimator)
        assert history.estimator == estimator
        assert len(history.records) == len(observations.observations)
        assert history.smoothed_states[0].shape == (12,)
        assert np.all(np.isfinite(history.smoothed_covariances[-1]))


def test_filter_rejects_arrival_order_that_would_leak_a_late_measurement():
    model, truth, _ = _fixture()
    rows = (
        CislunarObservation(
            time_s=0.0,
            kind="state_position",
            value=truth[:3],
            sigma=1.0,
            target="a",
            clocked=False,
            arrival_time_s=20.0,
        ),
        CislunarObservation(
            time_s=10.0,
            kind="state_position",
            value=model.state_at(truth, 10.0)[:3],
            sigma=1.0,
            target="a",
            clocked=False,
            arrival_time_s=10.0,
        ),
    )
    with pytest.raises(ValueError, match="out-of-sequence|causal"):
        filter_cislunar_joint_od(
            model,
            truth,
            np.eye(12),
            rows,
            estimator="ekf",
            estimate_clocks=False,
        )


def test_link_controls_preserve_late_arrivals_and_add_delay_only_to_crosslinks():
    model, truth, _ = _fixture()
    rows = (
        CislunarObservation(0.0, "state_position", truth[:3], 1.0, target="a", arrival_time_s=20.0),
        CislunarObservation(10.0, "inter_range", 10000.0, 0.02, arrival_time_s=12.0),
    )
    packet = apply_cislunar_link_controls(rows)
    assert [row.arrival_time_s for row in packet.observations] == [20.0, 12.0]
    delayed = apply_cislunar_link_controls(packet, link_delay_s=3.0)
    assert [row.arrival_time_s for row in delayed.observations] == [20.0, 15.0]
    with pytest.raises(ValueError, match="out-of-sequence"):
        filter_cislunar_joint_od(model, truth, np.eye(12), delayed)


def test_observability_helper_does_not_turn_nullspace_into_certainty():
    names = joint_state_parameter_names(estimate_clocks=False)
    report = analyze_cislunar_observability(np.eye(4, 12), names, weak_count=2)
    assert report["data_rank"] == 4
    assert not report["data_full_rank"]
    assert len(report["weak_directions"]) == 2
    for weak in report["weak_directions"]:
        np.testing.assert_allclose(np.eye(4, 12) @ weak["direction"], 0.0, atol=1e-14)


def test_cislunar_weak_directions_are_mapped_back_to_native_coordinates():
    jacobian = np.ones((2, 2))
    report = analyze_cislunar_observability(jacobian, ("a", "b"), scales=[1.0, 2.0], weak_count=1)
    direction = report["weak_directions"][0]["direction"]
    assert np.linalg.norm(direction) == pytest.approx(1.0)
    np.testing.assert_allclose(jacobian @ direction, 0.0, atol=1e-14)


def test_pair_study_keeps_shared_prior_and_holdout_controls_explicit():
    model, truth, sensors = _fixture(clocks=True)
    train = generate_cislunar_observations(model, truth, [0.0, 300.0, 600.0], sensors[:3], add_noise=False)
    holdout = generate_cislunar_observations(model, truth, [900.0, 1200.0], sensors[:3], seed=11, add_noise=True)
    prior = truth.copy()
    prior[:12] += 0.2
    covariance = np.diag(np.r_[np.full(6, 50.0**2), np.full(6, 50.0**2), 1.0e-5**2, 1.0e-8**2, 1.0e-5**2, 1.0e-8**2])
    study = run_cislunar_pair_study(
        model,
        prior,
        covariance,
        train,
        holdout_observations=holdout,
        truth_state=truth,
        drop_indices=(0,),
        link_delay_s=2.0,
        distributed_iterations=1,
        max_nfev=2,
    )
    assert study.controls["shared_prior_used"]
    assert study.controls["truth_used_for_scoring_only"]
    assert study.controls["fresh_geometry_noise_holdout"]
    assert study.controls["link_drop_count"] == 1
    assert study.controls["link_delay_s"] == 2.0
    assert study.distributed_a.disposition in {"conditioned_on_shared_prior", "locally_observable_conditioned_solution"}


@pytest.mark.parametrize("body", ["earth", "moon"])
def test_fixed_rotating_station_range_rate_matches_range_derivative(body):
    model, truth, _ = _fixture()
    options = dict(station_body=body, station_longitude_rad=0.4, target="b", clocked=False)

    def predict(kind, seconds):
        sensor = CislunarSensor(kind, **options)
        state = model.state_at(truth, seconds)
        return predict_cislunar_observation(model, state, sensor, time_s=seconds)[0]

    difference = (predict("station_range", 11.0) - predict("station_range", 9.0)) / 2.0
    assert predict("station_range_rate", 10.0) == pytest.approx(difference, abs=1e-9, rel=0.0)
