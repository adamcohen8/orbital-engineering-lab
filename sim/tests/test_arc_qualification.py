"""Focused tests for the pre-frozen population qualification owner."""

from __future__ import annotations

import numpy as np
import pytest

from sim.estimation.arc_qualification import (
    ArcMetricGate,
    ArcQualificationProtocol,
    freeze_scored_arc_forecasts,
    lock_arc_forecasts,
    qualify_arc_forecasts,
    replay_scored_arc_qualification,
    score_locked_arc_forecasts,
)


def _protocol(**overrides):
    values = dict(
        regime="leo",
        horizon_s=3600.0,
        minimum_independent_issues=100,
        require_evidence_identity=False,
        metric_gates=(
            ArcMetricGate("position_rms_m", upper=5_000.0),
            ArcMetricGate("velocity_rms_mps", upper=5_000.0),
            ArcMetricGate("mean_nees", lower=0.01, upper=20.0),
            ArcMetricGate("coverage", lower=0.5),
        ),
        bootstrap_replicates=200,
    )
    values.update(overrides)
    return ArcQualificationProtocol(**values)


def _records(count=100, *, error_scale=0.001, **extra):
    rng = np.random.default_rng(16060)
    rows = []
    for index in range(count):
        error = rng.normal(0.0, error_scale, 6)
        row = {
            "issue_id": f"issue-{index:03d}",
            "regime": "leo",
            "horizon_s": 3600.0,
            "predicted_state": error.tolist(),
            "reference_state": np.zeros(6).tolist(),
            "predicted_covariance": (1.0e-6 * np.eye(6)).tolist(),
            "reference_id": f"truth-{index:03d}",
        }
        row.update(extra)
        rows.append(row)
    return rows


def test_independent_issue_population_passes_and_reports_uncertainty():
    report = qualify_arc_forecasts(_records(), _protocol())
    group = report["groups"][0]
    assert report["verdict"] == "passed"
    assert group["independent_issue_count"] == 100
    assert group["uncertainty"]["method"] == "issue-level_percentile_bootstrap"
    assert group["metric_gates"]["passed"]


def test_rows_below_floor_fail_even_when_metrics_are_good():
    report = qualify_arc_forecasts(_records(99), _protocol())
    group = report["groups"][0]
    assert report["verdict"] == "failed"
    assert group["independent_issue_count"] == 99
    assert group["metrics"] == {}
    assert not group["independent_issue_floor_passed"]


def test_repeated_correlation_group_is_not_counted_as_independent():
    rows = _records()
    for row in rows[:2]:
        row["correlation_group_id"] = "same-pass"
    report = qualify_arc_forecasts(rows, _protocol())
    group = report["groups"][0]
    assert report["verdict"] == "failed"
    assert group["integrity"]["repeated_correlation_groups"] == ["same-pass"]


def test_reference_ancestry_and_evidence_identity_are_guarded():
    rows = _records()
    rows[1]["reference_id"] = rows[0]["reference_id"]
    protocol = _protocol(require_evidence_identity=True, evidence_identity="frozen-run")
    report = qualify_arc_forecasts(rows, protocol, evidence_identity="frozen-run")
    group = report["groups"][0]
    assert report["verdict"] == "failed"
    assert group["integrity"]["repeated_reference_ids"]


def test_reference_covariance_requires_declared_dependence():
    rows = _records()
    rows[0]["reference_covariance"] = (0.1 * np.eye(6)).tolist()
    protocol = _protocol(require_reference_uncertainty=True)
    report = qualify_arc_forecasts(rows, protocol)
    group = report["groups"][0]
    assert group["status"] == "unavailable"
    assert group["integrity"]["reference_dependence_missing"] == ["issue-000"]


def test_partition_guard_rejects_a_future_fit_sample():
    rows = _records()
    rows[0].update(
        {
            "forecast_origin_s": 100.0,
            "forecast_time_s": 3700.0,
            "fit_times_s": [50.0, 101.0],
            "forecast_sample_ids": ["forecast-000"],
            "fit_sample_ids": ["fit-000"],
        }
    )
    protocol = _protocol(require_partition_integrity=True)
    report = qualify_arc_forecasts(rows, protocol)
    assert report["verdict"] == "unavailable"
    assert report["groups"][0]["integrity"]["forecast_partition_failed"] == ["issue-000"]


def test_packet_freeze_and_replay_bind_protocol_and_record_identity():
    protocol = _protocol(minimum_independent_issues=2, evidence_identity="onp-benchmark")
    rows = _records(2)
    packet = freeze_scored_arc_forecasts(rows, protocol, evidence_identity="onp-benchmark")
    replay = replay_scored_arc_qualification(packet)
    assert replay["reconstructed_from_saved_records"]
    assert replay["records_sha256"] == packet["records_sha256"]
    packet["records"][0]["issue_id"] = "tampered"
    with pytest.raises(ValueError, match="digest"):
        replay_scored_arc_qualification(packet)


def test_metric_gates_are_predeclared_and_missing_gate_is_not_passed():
    protocol = _protocol(metric_gates=())
    report = qualify_arc_forecasts(_records(), protocol)
    group = report["groups"][0]
    assert report["verdict"] == "failed"
    assert not group["metric_gates"]["declared"]


def test_wrong_units_are_rejected_before_scoring():
    rows = _records()
    rows[0]["state_units"] = ("m", "m", "m", "m/s", "m/s", "m/s")
    with pytest.raises(ValueError, match="units"):
        qualify_arc_forecasts(rows, _protocol())


def _forecast_only_records(count=2):
    rows = []
    for index, row in enumerate(_records(count)):
        origin = 10_000.0 + index * 10_000.0
        rows.append(
            {
                "issue_id": row["issue_id"],
                "regime": row["regime"],
                "horizon_s": row["horizon_s"],
                "predicted_state": row["predicted_state"],
                "predicted_covariance": row["predicted_covariance"],
                "forecast_origin_s": origin,
                "forecast_time_s": origin + 3600.0,
                "fit_times_s": [origin - 600.0, origin],
                "fit_sample_ids": [f"fit-{index}-0", f"fit-{index}-1"],
                "forecast_sample_ids": [f"forecast-{index}"],
            }
        )
    return rows


def _reference_records(count=2, *, identity="reference-v1"):
    return [
        {
            "issue_id": f"issue-{index:03d}",
            "regime": "leo",
            "horizon_s": 3600.0,
            "reference_state": np.zeros(6).tolist(),
            "reference_id": f"truth-{index:03d}",
            "reference_evidence_identity": identity,
        }
        for index in range(count)
    ]


def test_pre_release_lock_excludes_references_and_retains_partition():
    protocol = _protocol(minimum_independent_issues=2, evidence_identity="forecast-v1")
    forecast_rows = _forecast_only_records()
    lock = lock_arc_forecasts(forecast_rows, protocol, evidence_identity="forecast-v1")
    assert lock["kind"] == "forecast_lock"
    assert lock["locked_without_reference"]
    assert all(case["partition"] for case in lock["cases"])
    with pytest.raises(ValueError, match="reference"):
        lock_arc_forecasts(
            forecast_rows + [{**forecast_rows[0], "reference_state": [0.0] * 6}],
            protocol,
            evidence_identity="forecast-v1",
        )


def test_posthoc_scored_packet_retains_partition_for_replay():
    protocol = _protocol(minimum_independent_issues=2, evidence_identity="forecast-v1")
    forecasts = _forecast_only_records()
    scored = []
    for forecast, reference in zip(forecasts, _reference_records(), strict=True):
        scored.append({**forecast, **reference})
    packet = freeze_scored_arc_forecasts(scored, protocol, evidence_identity="forecast-v1")
    assert packet["kind"] == "scored_arc_packet"
    assert packet["records"][0]["partition"]["forecast_origin_s"] == 10_000.0
    replay = replay_scored_arc_qualification(packet)
    assert replay["qualification_mode"] == "posthoc_scored_records"


def test_blind_reference_join_requires_exact_keys_and_external_lock_digest():
    protocol = _protocol(minimum_independent_issues=2, evidence_identity="forecast-v1")
    lock = lock_arc_forecasts(_forecast_only_records(), protocol, evidence_identity="forecast-v1")
    references = _reference_records()
    report = score_locked_arc_forecasts(
        lock,
        references,
        expected_lock_digest=lock["lock_sha256"],
        reference_evidence_identity="reference-v1",
        protocol=protocol,
    )
    assert report["qualification_mode"] == "locked_forecast_blind_reference"
    assert report["blind_reference_join"]["exact"]
    with pytest.raises(ValueError, match="digest"):
        score_locked_arc_forecasts(
            lock,
            references,
            expected_lock_digest="0" * 64,
            reference_evidence_identity="reference-v1",
            protocol=protocol,
        )
    with pytest.raises(ValueError, match="exact"):
        score_locked_arc_forecasts(
            lock,
            references[:-1],
            expected_lock_digest=lock["lock_sha256"],
            reference_evidence_identity="reference-v1",
            protocol=protocol,
        )


def test_replaced_lock_case_is_rejected_even_if_packet_digest_is_present():
    protocol = _protocol(minimum_independent_issues=2, evidence_identity="forecast-v1")
    lock = lock_arc_forecasts(_forecast_only_records(), protocol, evidence_identity="forecast-v1")
    lock["cases"][0]["predicted_state"][0] += 1.0
    with pytest.raises(ValueError, match="lock digest"):
        score_locked_arc_forecasts(
            lock,
            _reference_records(),
            expected_lock_digest=lock["lock_sha256"],
            reference_evidence_identity="reference-v1",
            protocol=protocol,
        )


def test_independent_state_reference_requires_covariance_and_dependence():
    protocol = _protocol(
        minimum_independent_issues=2,
        evidence_identity="forecast-v1",
        evidence_class="independent_state_reference",
    )
    lock = lock_arc_forecasts(_forecast_only_records(), protocol, evidence_identity="forecast-v1")
    with pytest.raises(ValueError, match="covariance/dependence"):
        score_locked_arc_forecasts(
            lock,
            _reference_records(),
            expected_lock_digest=lock["lock_sha256"],
            reference_evidence_identity="reference-v1",
            protocol=protocol,
        )
    references = _reference_records()
    for row in references:
        row["reference_covariance"] = (1.0e-7 * np.eye(6)).tolist()
        row["reference_dependence"] = "independent"
    report = score_locked_arc_forecasts(
        lock,
        references,
        expected_lock_digest=lock["lock_sha256"],
        reference_evidence_identity="reference-v1",
        protocol=protocol,
    )
    assert report["blind_reference_join"]["joined_case_count"] == 2


def test_invalid_partition_cannot_pass_descriptive_posthoc_scoring():
    rows = _records()
    rows[0].update(
        {
            "forecast_origin_s": 100.0,
            "forecast_time_s": 3700.0,
            "fit_times_s": [50.0, 101.0],
            "forecast_sample_ids": ["forecast-000"],
            "fit_sample_ids": ["fit-000"],
        }
    )
    report = qualify_arc_forecasts(rows, _protocol(require_partition_integrity=False))
    assert report["verdict"] == "failed"


def test_lock_rejects_identity_aliases_and_empty_array_sample_ids():
    protocol = _protocol(minimum_independent_issues=2, evidence_identity="forecast-v1")

    mismatched = _forecast_only_records()
    mismatched[0]["forecast_evidence_identity"] = "other-forecast"
    with pytest.raises(ValueError, match="identity"):
        lock_arc_forecasts(mismatched, protocol, evidence_identity="forecast-v1")

    nested_reference = _forecast_only_records()
    nested_reference[0]["partition"] = {"reference_state": [0.0] * 6}
    with pytest.raises(ValueError, match="reference"):
        lock_arc_forecasts(nested_reference, protocol, evidence_identity="forecast-v1")

    for field in ("forecast_sample_ids", "fit_sample_ids"):
        rows = _forecast_only_records()
        rows[0][field] = np.asarray([])
        with pytest.raises(ValueError, match="sample IDs"):
            lock_arc_forecasts(rows, protocol, evidence_identity="forecast-v1")


def test_declared_regime_scope_does_not_silently_drop_rows():
    rows = _records(3)
    rows[-1]["regime"] = "mars"
    protocol = _protocol(regime="all", regimes=("leo",), minimum_independent_issues=2)
    with pytest.raises(ValueError, match="outside the frozen protocol regimes"):
        qualify_arc_forecasts(rows, protocol)

    lock_rows = _forecast_only_records()
    lock_rows[-1]["regime"] = "mars"
    with pytest.raises(ValueError, match="outside the frozen protocol regimes"):
        lock_arc_forecasts(lock_rows, protocol, evidence_identity="forecast-v1")


def test_independent_reference_aliases_preserve_uncertainty_in_score_report():
    protocol = _protocol(
        minimum_independent_issues=2,
        evidence_identity="forecast-v1",
        evidence_class="independent_state_reference",
    )
    lock = lock_arc_forecasts(_forecast_only_records(), protocol, evidence_identity="forecast-v1")
    references = _reference_records()
    for row in references:
        row["truth_covariance"] = (1.0e-7 * np.eye(6)).tolist()
        row["independence"] = "independent"
    report = score_locked_arc_forecasts(
        lock,
        references,
        expected_lock_digest=lock["lock_sha256"],
        reference_evidence_identity="reference-v1",
        protocol=protocol,
    )
    group = report["groups"][0]
    assert group["status"] == "passed"
    assert group["metrics"]["covariance"]["reference_uncertainty_included"]


def test_truth_estimate_cross_covariance_alias_is_transposed_before_joint_check():
    estimate_covariance = np.diag([100.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    reference_covariance = np.diag([1.0, 100.0, 1.0, 1.0, 1.0, 1.0])
    estimate_reference_cross = np.zeros((6, 6))
    estimate_reference_cross[0, 1] = 50.0
    estimate_reference_cross[1, 0] = 0.5
    rows = [
        {
            "issue_id": f"issue-{index}",
            "regime": "leo",
            "horizon_s": 3600.0,
            "predicted_state": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "reference_state": [0.0] * 6,
            "predicted_covariance": estimate_covariance.tolist(),
            "truth_covariance": reference_covariance.tolist(),
            # The supplied alias is C_reference,estimate, i.e. the transpose
            # of the canonical C_estimate,reference block above.
            "truth_estimate_cross_covariance": estimate_reference_cross.T.tolist(),
            "reference_id": f"truth-{index}",
        }
        for index in range(2)
    ]
    protocol = _protocol(
        minimum_independent_issues=2,
        evidence_class="independent_state_reference",
        metric_gates=(
            ArcMetricGate("position_rms_m", upper=10_000.0),
            ArcMetricGate("velocity_rms_mps", upper=10_000.0),
            ArcMetricGate("mean_nees", lower=0.0, upper=100.0),
            ArcMetricGate("coverage", lower=0.0),
        ),
    )
    report = qualify_arc_forecasts(rows, protocol)
    assert report["verdict"] == "passed"
