"""Focused cislunar tracking controls for the ideal Earth--Moon CR3BP."""

import numpy as np
import pytest

from sim.dynamics.orbit.cr3bp import cr3bp_halo_seed_state_km_s, propagate_cr3bp_state
from sim.estimation.cislunar_od import (
    CislunarCR3BP,
    CislunarObservation,
    CislunarSensor,
    analyze_cislunar_observability,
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


def test_observability_helper_does_not_turn_nullspace_into_certainty():
    names = joint_state_parameter_names(estimate_clocks=False)
    report = analyze_cislunar_observability(np.eye(4, 12), names, weak_count=2)
    assert report["data_rank"] == 4
    assert not report["data_full_rank"]
    assert len(report["weak_directions"]) == 2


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
