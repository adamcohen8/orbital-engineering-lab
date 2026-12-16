"""Focused covariance-degradation and recovery checks."""

from __future__ import annotations

import numpy as np
import pytest

from sim.estimation.covariance_degradation import (
    CovarianceDegradationCase,
    CovarianceDegradationError,
    run_covariance_degradation,
    run_degradation_campaign,
)
from sim.estimation.sequential_od import (
    SequentialODConfig,
    SequentialProcessNoise,
    predict_sequential_state_covariance,
)


def _run(case: CovarianceDegradationCase):
    return run_covariance_degradation(
        case,
        initial_state_eci_km_s=[7000.0, 0.0, 50.0, 0.0, 7.52, 0.4],
        initial_covariance=np.diag([0.01, 0.01, 0.01, 1.0e-5, 1.0e-5, 1.0e-5]),
        times_s=np.arange(0.0, 601.0, 60.0),
        holdout_times_s=[660.0, 720.0, 780.0],
        seed=17,
    )


def test_native_filter_smoother_and_independent_holdout_are_retained():
    result = _run(CovarianceDegradationCase("nominal"))
    report = result.report["filter_report"]
    assert report["dynamics"]["implementation"] == "sim.dynamics.orbit.propagator.OrbitPropagator"
    assert report["quality_gates"]["covariance_symmetric_psd"] is True
    assert report["filtered_truth_metrics"]["available"] is True
    assert report["smoothed_truth_metrics"]["available"] is True
    assert len(result.forecast["rows"]) == 3
    assert result.forecast["filtered"]["partition"]["no_future_data_in_estimate"] is True
    assert result.forecast["smoothed"]["partition"]["no_future_data_in_estimate"] is True
    assert all(
        "filtered_actual_position_error_m" in row and "filtered_predicted_3sigma_m" in row
        for row in result.forecast["rows"]
    )


def test_holdout_forecast_replays_the_public_transition_and_process_noise_owner():
    result = _run(CovarianceDegradationCase("replay"))
    records = result.report["filter_report"]["records"]
    terminal = records[-1]
    replay = predict_sequential_state_covariance(
        terminal["filtered_state"],
        terminal["filtered_covariance"],
        initial_time_s=terminal["time_s"],
        prediction_times_s=[row["time_s"] for row in result.forecast["rows"]],
        config=SequentialODConfig(
            estimator="ekf",
            process_noise=SequentialProcessNoise(spectral_density=(1.0e-14,) * 3),
            numeric_backend="python",
        ),
    )
    replay_states = np.asarray([row["state_eci_km_km_s"] for row in replay])
    replay_covariances = np.asarray([row["covariance_eci_km_km_s"] for row in replay])
    forecast_states = np.asarray([row["filtered_state"] for row in result.forecast["rows"]])
    forecast_covariances = np.asarray([row["filtered_covariance"] for row in result.forecast["rows"]])
    assert np.allclose(replay_states, forecast_states)
    assert np.allclose(replay_covariances, forecast_covariances)


def test_outage_station_clock_and_force_mismatch_are_explicit():
    result = _run(
        CovarianceDegradationCase(
            "degraded",
            outage_intervals=((240.0, 480.0),),
            station_failure_intervals={"station-a": ((300.0, 420.0),)},
            clock_failure_start_s=360.0,
            clock_bias_s=0.2,
            clock_drift_s_per_s=1.0e-4,
            force_truth_model="j2",
            force_estimator_model="two_body",
        )
    )
    degradation = result.report["filter_report"]["degradation"]
    summary = result.report["filter_report"]["availability_summary"]
    assert degradation["outage_intervals"] == [[240.0, 480.0]]
    assert degradation["force_truth_model"] == "j2"
    assert degradation["force_estimator_model"] == "two_body"
    assert summary["outage_count"] > 0
    assert summary["station_failure_count"] > 0
    assert summary["clock_affected_count"] > 0
    assert any(not record["measurement_available"] for record in result.report["filter_report"]["records"])
    for record in result.report["filter_report"]["records"]:
        if record["measurement_available"]:
            continue
        assert record["measurement_accepted"] is False
        assert record["measurement_update_mode"] == "predict_only_zero_information"
        assert record["measurement_information_rank"] == 0
        assert np.allclose(record["innovation"], 0.0)
        assert np.array_equal(record["filtered_state"], record["predicted_state"])
        # The zero gain is exact; Joseph-form symmetrization can differ only
        # by floating-point roundoff when it reconstructs P + 0.
        assert np.allclose(record["filtered_covariance"], record["predicted_covariance"], rtol=1.0e-12, atol=1.0e-18)


def test_maneuver_execution_covariance_and_state_cross_terms_flow_through_augmented_owner():
    case = CovarianceDegradationCase(
        "maneuver",
        maneuver_time_s=300.0,
        maneuver_delta_v_km_s=(0.0, 8.0e-4, 0.0),
        maneuver_execution_covariance_km2_s2=((1.0e-8, 0.0, 0.0), (0.0, 1.0e-8, 0.0), (0.0, 0.0, 1.0e-8)),
        maneuver_state_cross_covariance=(
            (1.0e-6, 0.0, 0.0),
            (0.0, 1.0e-6, 0.0),
            (0.0, 0.0, 1.0e-6),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
        ),
    )
    result = _run(case)
    contract = result.report["filter_report"]["state_contract"]
    assert contract["representation"] == "cartesian_with_augmented_parameters"
    assert len(contract["names"]) == 9
    assert result.report["filter_report"]["degradation"]["maneuver_state_cross_covariance"][0][0] == pytest.approx(
        1.0e-6
    )
    assert result.report["filter_report"]["covariance_checks"]["all_symmetric_psd"] is True


def test_never_recovered_and_campaign_rows_remain_visible():
    result = _run(CovarianceDegradationCase("never", position_limit_m=0.01, covariance_3sigma_limit_m=0.01))
    assert result.breach_and_recovery["filtered"]["recovery_status"] == "never_recovered"
    campaign = run_degradation_campaign(
        [
            CovarianceDegradationCase("nominal"),
            CovarianceDegradationCase("never", position_limit_m=0.01, covariance_3sigma_limit_m=0.01),
        ],
        **{
            "initial_state_eci_km_s": [7000.0, 0.0, 50.0, 0.0, 7.52, 0.4],
            "initial_covariance": np.diag([0.01, 0.01, 0.01, 1.0e-5, 1.0e-5, 1.0e-5]),
            "times_s": np.arange(0.0, 601.0, 60.0),
            "holdout_times_s": [660.0],
            "seed": 17,
        },
    )
    assert len(campaign["summary"]) == 2
    assert campaign["summary"][1]["filtered_recovery"] == "never_recovered"


def test_first_breach_and_later_consecutive_recovery_are_reported():
    result = _run(
        CovarianceDegradationCase(
            "recovering",
            position_limit_m=2.0,
            covariance_3sigma_limit_m=6.0,
            recovery_consecutive_samples=2,
        )
    )
    recovery = result.breach_and_recovery["filtered"]
    assert recovery["first_tested_breach_s"] == 0.0
    assert recovery["first_recovery_s"] is not None
    assert recovery["recovery_status"] == "recovered"
    assert recovery["tested_sample_count"] == 14


def test_invalid_maneuver_cross_covariance_is_rejected():
    case = CovarianceDegradationCase(
        "bad",
        maneuver_time_s=30.0,
        maneuver_execution_covariance_km2_s2=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        maneuver_state_cross_covariance=((1.0, 0.0, 0.0),) * 6,
    )
    with pytest.raises(CovarianceDegradationError):
        _run(case)


def test_impulse_variance_injected_once_and_process_noise_preserved():
    from dataclasses import replace

    case = CovarianceDegradationCase("known", maneuver_time_s=300.0, outage_intervals=((240.0, 480.0),))
    noisy = replace(case, case_id="uncertain", maneuver_execution_covariance_km2_s2=np.eye(3) * 1.0e-8)
    known_report = _run(case).report["filter_report"]
    report = _run(noisy).report["filter_report"]

    def covariance_at_event(data):
        return np.array(next(x for x in data["records"] if x["time_s"] == 300.0)["predicted_covariance"])

    delta = (covariance_at_event(report) - covariance_at_event(known_report))[3:6, 3:6]
    np.testing.assert_allclose(delta, np.eye(3) * 1.0e-8, rtol=1e-8, atol=1e-16)
    assert report["dynamics"]["augmented_model"]["acceleration_spectral_density"] == [1.0e-14] * 3
