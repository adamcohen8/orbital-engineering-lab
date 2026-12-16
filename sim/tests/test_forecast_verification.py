"""Auditor-side forecast partition, local-frame and covariance controls."""

from __future__ import annotations

import numpy as np
import pytest

from sim.estimation.forecast_qualification import ForecastProtocol
from sim.estimation.forecast_verification import (
    as_qualification_records,
    assess_empirical_forecasts,
    qualify_with_protocol,
    reconstruct_forecast_report,
    score_forecast,
    verify_forecast_partition,
)


def _states(count=6):
    times = 10.0 * np.arange(1, count + 1)
    reference = np.column_stack(
        [
            7000.0 + 0.01 * times,
            7.5 * times / 1000.0,
            np.full(count, 0.4),
            np.full(count, 0.01),
            np.full(count, 7.5),
            np.zeros(count),
        ]
    )
    predicted = reference.copy()
    predicted[:, 0] += 1.0e-3  # 1 m radial error in the native km state.
    predicted[:, 4] += 2.0e-6  # 2 mm/s along-track velocity error.
    return times, predicted, reference


def test_partition_rejects_future_and_overlapping_rows():
    ok = verify_forecast_partition(
        fit_times_s=[0.0, 10.0],
        forecast_times_s=[20.0, 30.0],
        forecast_origin_s=10.0,
        fit_sample_ids=["fit-0", "fit-1"],
        forecast_sample_ids=["future-0", "future-1"],
    )
    assert ok["passed"] and ok["no_future_data_in_estimate"]
    with pytest.raises(ValueError, match="forecast partition failed"):
        score_forecast(
            times_s=[20.0, 30.0],
            predicted_states_km_km_s=np.zeros((2, 6)),
            reference_states_km_km_s=np.zeros((2, 6)),
            forecast_origin_s=10.0,
            horizons_s=[10.0],
            sample_ids=["fit-1", "future-1"],
            fit_times_s=[0.0, 10.0],
            fit_sample_ids=["fit-1"],
        )


def test_score_reports_endpoint_interval_and_rtn_metrics():
    times, predicted, reference = _states()
    covariance = np.tile(np.eye(6)[None, :, :] * 1.0e-4, (len(times), 1, 1))
    report = score_forecast(
        times_s=times,
        predicted_states_km_km_s=predicted,
        reference_states_km_km_s=reference,
        forecast_origin_s=0.0,
        horizons_s=[20.0, 60.0],
        predicted_covariances=covariance,
        fit_times_s=[0.0],
        fit_sample_ids=["fit"],
    )
    assert report["partition"]["passed"]
    assert [row["interval_sample_count"] for row in report["horizons"]] == [2, 6]
    assert report["horizons"][0]["endpoint_position_error_m"] == pytest.approx(1.0)
    assert report["horizons"][0]["endpoint_rtn_error_m"][0] == pytest.approx(1.0)
    assert report["horizons"][1]["interval_position_rms_m"] == pytest.approx(1.0)
    assert report["horizons"][0]["endpoint_position_nis"] > 0.0
    assert report["reference_uncertainty"] == "not_supplied"


def test_reconstruction_is_estimator_free_and_packet_bound():
    times, predicted, reference = _states(3)
    packet = {
        "times_s": times.tolist(),
        "predicted_states_km_km_s": predicted.tolist(),
        "reference_states_km_km_s": reference.tolist(),
        "forecast_origin_s": 0.0,
        "horizons_s": [10.0, 30.0],
        "fit_times_s": [0.0],
        "fit_sample_ids": ["fit"],
    }
    report = reconstruct_forecast_report(packet)
    assert report["reconstructed_without_estimator"]
    assert len(report["packet_sha256"]) == 64
    assert report["horizons"][1]["interval_sample_count"] == 3


def test_bridge_delegates_protocol_verdict_to_qualification_owner():
    times, predicted, reference = _states(2)
    packet = {
        "times_s": times.tolist(),
        "predicted_states_km_km_s": predicted.tolist(),
        "reference_states_km_km_s": reference.tolist(),
        "predicted_covariances": np.tile(np.eye(6)[None, :, :] * 1.0e-4, (2, 1, 1)).tolist(),
        "forecast_origin_s": 0.0,
        "horizons_s": times.tolist(),
    }
    records = as_qualification_records(packet)
    assert all(row["arc_id"] == "forecast-arc" for row in records)
    protocol = ForecastProtocol(
        regime="synthetic-control",
        arc_duration_s=100.0,
        sensor_mix=("gnss",),
        force_products=("two-body",),
        noise_sources=("declared",),
        prior="known state",
        issue_time_policy="cutoff",
        horizons_s=(10.0, 20.0),
        sampling_unit="one forecast arc",
        minimum_independent_members=2,
        modes=("predicted",),
    )
    qualified = qualify_with_protocol(packet, protocol)
    assert qualified["reconstructed_from_saved_records"]
    assert qualified["protocol_sha256"] == protocol.digest
    assert qualified["record_count"] == 2


def test_empirical_gate_keeps_one_arc_descriptive():
    covariance = np.eye(6).tolist()
    result = assess_empirical_forecasts(
        [{"trial_id": "swarm-a-20140101", "error": [0.0] * 6, "estimate_covariance": covariance}],
        development_ids=["swarm-a-development"],
    )
    assert result["status"] == "unavailable_insufficient_independent_members"
    assert not result["qualification_performed"]
    assert result["position_rms_m"] == 0.0


def test_empirical_gate_rejects_development_overlap():
    with pytest.raises(ValueError, match="overlap"):
        assess_empirical_forecasts(
            [{"trial_id": "arc-1", "error": [0.0] * 6, "estimate_covariance": np.eye(6).tolist()}],
            development_ids=["arc-1"],
        )


@pytest.mark.parametrize(
    "member",
    [
        {"trial_id": "arc-1", "error": [np.nan] * 6, "estimate_covariance": np.eye(6).tolist()},
        {"trial_id": "arc-1", "error": [0.0] * 6, "estimate_covariance": np.diag([-1.0] * 6).tolist()},
    ],
)
def test_empirical_gate_rejects_invalid_covariance_packet_before_member_floor(member):
    with pytest.raises(ValueError):
        assess_empirical_forecasts([member])


def test_partition_does_not_call_an_unidentified_fit_disjoint():
    result = verify_forecast_partition(
        fit_times_s=[0.0, 10.0],
        forecast_times_s=[20.0],
        forecast_origin_s=10.0,
        forecast_sample_ids=["future"],
        fit_sample_ids=[],
    )
    assert not result["passed"]
    assert not result["fit_sample_ids_complete"]


def test_cutoff_only_scores_are_descriptive_without_inventing_fit_identifiers():
    times, predicted, reference = _states(1)
    packet = dict(
        times_s=times,
        predicted_states_km_km_s=predicted,
        reference_states_km_km_s=reference,
        forecast_origin_s=0.0,
        horizons_s=times,
        sample_ids=["fit-origin:0"],
    )
    report = score_forecast(**packet)
    assert report["horizons"]
    assert not report["partition"]["passed"]
    assert not report["partition"]["fit_sample_ids_complete"]
    assert not report["partition"]["no_future_data_in_estimate"]
    with pytest.raises(ValueError, match="explicit fit"):
        qualify_with_protocol(packet, {}, evidence_class="independent_state_reference")


def test_empirical_gate_requires_g_floor_and_reference_dependence():
    with pytest.raises(ValueError, match=">= 100"):
        assess_empirical_forecasts([], minimum_independent_members=2)
    members = [
        {
            "trial_id": f"arc-{index}",
            "error": [0.0] * 6,
            "estimate_covariance": np.eye(6).tolist(),
            "reference_covariance": np.eye(6).tolist(),
        }
        for index in range(100)
    ]
    result = assess_empirical_forecasts(members)
    assert result["status"] == "unavailable_reference_dependence"
    assert not result["qualification_performed"]


def test_cross_covariance_orientation_and_formal_uncertainty():
    times, predicted, reference = _states(1)
    p = np.eye(6)[None] * 1e-6
    c = np.zeros_like(p)
    c[0, 0, 1] = 0.5e-6
    case = dict(
        times_s=times,
        predicted_states_km_km_s=predicted,
        reference_states_km_km_s=reference,
        forecast_origin_s=0,
        horizons_s=times,
        predicted_covariances=p,
        reference_covariances=p,
    )
    unknown = score_forecast(**case)
    assert unknown["state_nees"] is None
    assert unknown["horizons"][0]["endpoint_formal_rtn_sigma_m"] == pytest.approx([1, 1, 1])
    case["estimate_reference_cross_covariances"] = c
    report = score_forecast(**case)
    diff = predicted[0] - reference[0]
    expected = diff @ np.linalg.solve(2 * p[0] - c[0] - c[0].T, diff)
    assert report["state_nees"] == pytest.approx([expected])
    assert as_qualification_records(case)[0]["estimate_reference_cross_covariance"] == c[0].tolist()
    with pytest.raises(ValueError, match="disjoint"):
        as_qualification_records(dict(case, horizons_s=[11]))
    with pytest.raises(ValueError, match="reuse"):
        score_forecast(**dict(case, horizons_s=[10, 10 + 5e-7]))
    with pytest.raises(ValueError, match="joint"):
        score_forecast(**dict(case, estimate_reference_cross_covariances=c * 3))
    with pytest.raises(ValueError, match="nonsingular"):
        score_forecast(**dict(case, estimate_reference_cross_covariances=p))


def test_repeated_arc_and_leakage():
    members = [dict(trial_id=i, arc_id="same", horizon_s=10.0) for i in range(2)]
    with pytest.raises(ValueError, match="distinct"):
        assess_empirical_forecasts(members)
    members[1]["arc_id"] = "another"
    with pytest.raises(ValueError, match="development"):
        assess_empirical_forecasts(members, development_ids=["same"])
    members[0]["horizon_s"] = 11.0
    with pytest.raises(ValueError, match="fixed"):
        assess_empirical_forecasts(members)


def test_joint_prediction_and_sequential_whitening(tmp_path, capsys):
    import json

    from sim.estimation.forecast_verification import joint_innovation_covariance, score_correlated_innovations
    from sim.review.od import main

    # y1=x1, y2=2x1, y3=x2, x1=2x0+w1, x2=-x1+w2
    noise = np.eye(3) + 0.25 * np.ones((3, 3))
    joint = joint_innovation_covariance([[3]], [[[2]], [[-1]]], [[[1]], [[4]]], [[[1], [2]], [[1]]], noise)
    design = np.array([[2, 1, 0], [4, 2, 0], [-2, -1, 1]])
    np.testing.assert_allclose(joint, design @ np.diag([3, 1, 4]) @ design.T + noise)
    data = dict(innovations=[1.0, 2.0, -1.0], joint_covariance=joint.tolist(), sample_ids=["a", "b", "c"], arc_id="one")
    score = score_correlated_innovations(**data)
    assert score["arc_count"] == 1
    assert score["joint_nis"] == pytest.approx(np.dot(data["innovations"], np.linalg.solve(joint, data["innovations"])))
    assert score["joint_nis"] < np.dot(score["marginal_z"], score["marginal_z"])
    for invalid in (dict(sample_ids=["a"] * 3), dict(joint_covariance=np.ones((3, 3))), dict(innovations=[np.inf] * 3)):
        with pytest.raises(ValueError):
            score_correlated_innovations(**(data | invalid))
    path = tmp_path / "arc.json"
    path.write_text(json.dumps(data))
    assert main(["score-innovations", str(path)]) == 0
    replay = json.loads(capsys.readouterr().out)
    assert replay["input_sha256"] == score["input_sha256"]
    path.write_text(json.dumps(data | {"joint_nis": 0}))
    with pytest.raises(SystemExit):
        main(["score-innovations", str(path)])


def test_initial_prediction_partials_count_propagation_once():
    from sim.estimation import joint_innovation_covariance, joint_innovation_covariance_from_initial_partials

    def transition(dt):
        return np.array([[1.0, dt], [0.0, 1.0]])

    p = np.array([[4.0, 0.2], [0.2, 0.25]])
    noise = np.array([[0.1, 0.02], [0.02, 0.2]])
    local = np.array([[1.0, 0.0]])
    # The observations depend on the position 2 s and 5 s after the fit.
    direct = joint_innovation_covariance_from_initial_partials(p, [[1, 2], [1, 5]], noise)
    stacked = joint_innovation_covariance(
        p, [transition(2), transition(3)], np.zeros((2, 2, 2)), [local, local], noise
    )
    np.testing.assert_allclose(direct, stacked)
    assert direct[1, 1] == pytest.approx(4 + 10 * 0.2 + 25 * 0.25 + 0.2)
    assert direct[0, 1] == pytest.approx(4 + 7 * 0.2 + 10 * 0.25 + 0.02)
    with pytest.raises(ValueError):
        joint_innovation_covariance_from_initial_partials(p, [[1, 2, 3]], [[1]])
    with pytest.raises(ValueError):
        joint_innovation_covariance_from_initial_partials(p, [[1, np.nan]], [[1]])
    with pytest.raises(ValueError):
        joint_innovation_covariance_from_initial_partials(p, [[1, 1]], [[-1]])


def test_prediction_covariance_with_cancelling_columns_and_fixed_coordinates():
    from sim.estimation import joint_innovation_covariance_from_initial_partials

    # The nominal first two columns cancel to many more digits than the
    # residual uncertainty. A direct matrix triple product loses symmetry.
    prior = np.array([[1.0, 1.0], [1.0, 1.0 + 2**-40]])
    h = np.array([[1e7 + 1.0, -1e7], [1e7, -1e7 - 2.0]])
    result = joint_innovation_covariance_from_initial_partials(prior, h, np.eye(2))
    expected = np.outer([1, -2], [1, -2]) + np.outer(h[:, 1], h[:, 1]) * 2**-40 + np.eye(2)
    np.testing.assert_allclose(result, expected, rtol=1e-12)
    fixed = joint_innovation_covariance_from_initial_partials(
        np.diag([0.0, 1e-24, 1e12]), [[1e20, 1e12, 1e-6]], [[1.0]]
    )
    np.testing.assert_allclose(fixed, [[3.0]])


def test_joint_tracking_forecast_matches_direct_gaussian_conditioning():
    from sim.estimation import JointTrackingForecast, forecast_joint_tracking

    rng = np.random.default_rng(1402)
    # Two tracking links and a relative measurement share a clock error.
    h = np.array([[1, 0], [0, 2], [-1, 1]], dtype=float)
    g = rng.normal(size=(4, 2))
    prior = np.array([[3.0, 0.71], [0.71, 1.0]])
    clock = np.array([0.6, 1.1, 0, 0.7, 1.2, 0.0, 1.3])
    noise = np.diag(np.arange(1, 8) / 12) + np.outer(clock, clock)
    y = rng.normal(size=3)
    result = forecast_joint_tracking(y, h, g, prior, noise)
    assert isinstance(result, JointTrackingForecast)
    stacked = np.vstack([h, g])
    full = stacked @ prior @ stacked.T + noise
    regression = np.linalg.solve(full[:3, :3], full[:3, 3:]).T
    np.testing.assert_allclose(result.correction, regression @ y, atol=1e-13)
    np.testing.assert_allclose(result.covariance, full[3:, 3:] - regression @ full[:3, 3:], atol=1e-13)
    np.testing.assert_allclose(result.correction, g @ result.update.correction + result.noise_correction)
    assert np.linalg.norm(result.noise_correction) > 0.01
    for array in (result.correction, result.covariance, result.noise_correction):
        assert not array.flags.writeable


def test_joint_tracking_weak_direction_keeps_prior_and_clock_prediction():
    from sim.estimation import forecast_joint_tracking

    # Conditioning the common noise term must also act on omitted state modes.
    result = forecast_joint_tracking([4.0], [[0.1]], [[2.0]], [[1.0]], [[1, 0.5], [0.5, 1]], minimum_information=1.0)
    assert not result.update.retained.any()
    np.testing.assert_allclose(result.correction, [2.0])
    np.testing.assert_allclose(result.covariance, [[(2 - 0.05) ** 2 + 0.75]])
    independent = forecast_joint_tracking([4.0], [[0.1]], [[2.0]], [[1.0]], np.eye(2))
    np.testing.assert_array_equal(independent.noise_correction, [0.0])
    np.testing.assert_allclose(independent.covariance, [[1 + 4 / 1.01]])


@pytest.mark.parametrize(
    "g, noise",
    [
        ([[1, 2]], np.eye(2)),
        ([[np.nan]], np.eye(2)),
        ([[1]], np.ones((2, 2))),
        ([[1]], [[1, 1], [0, 1]]),
        ([[1]], np.eye(3)),
    ],
)
def test_joint_forecast_rejects_bad_noise_and_shapes(g, noise):
    from sim.estimation import forecast_joint_tracking

    with pytest.raises(ValueError):
        forecast_joint_tracking([1.0], [[1.0]], g, [[1.0]], noise)


def test_two_spacecraft_tracking_update_reduces_relative_uncertainty_with_shared_prior():
    from sim.estimation import forecast_joint_tracking, project_intersatellite_observation

    # A clock affects both links. Only the relative state enters the crosslink.
    prior = np.kron(np.array([[2.0, 1.5], [1.5, 2.0]]), np.diag([1e-4] * 3 + [1e-10] * 3))
    a = np.array([1800, 0, 0, 0, 1.6, 0])
    b = np.array([1790, 100, 0, -0.1, 1.59, 0])
    link = project_intersatellite_observation(a, b, prior)
    radio = np.eye(12)[[3, 9]]
    design = np.vstack([radio, link.jacobian[1]])
    noise = np.diag([1e-10, 1e-10, 1e-12, 1e-8, 1e-12])
    clock = np.array([1e-5, 1e-5, 0, 0, 0])
    noise += np.outer(clock, clock)
    forecast = forecast_joint_tracking([0, 0, 1e-5], design, link.jacobian, prior, noise)
    update = forecast.update
    assert np.count_nonzero(update.retained) == 3
    assert np.linalg.norm(update.covariance[:6, 6:]) > 0
    assert forecast.covariance[1, 1] < 0.02 * link.covariance[1, 1]
    # Independently propagate both error sources through the gain (Joseph form).
    independent = np.eye(12) - update.gain @ design
    expected = independent @ prior @ independent.T + update.gain @ noise[:3, :3] @ update.gain.T
    np.testing.assert_allclose(update.covariance, expected, atol=2e-19, rtol=1e-10)
    np.testing.assert_allclose(update.correction, update.gain[:, 2] * 1e-5, atol=1e-16)
