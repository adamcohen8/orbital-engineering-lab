"""Horizon diagnostics retain native residuals while scoring through U2."""

from __future__ import annotations

from copy import deepcopy

import pytest

from sim.orbint.comparison_contract import ISSUE, observation_packet
from sim.orbint.delivery import _seal
from sim.orbint.forecast_diagnostics import aggregate_histories, horizon_diagnostics


def _documents(*, measured=(5.0, 4.0), predictions=((0.0, 5.0), (10.0, 3.0)), periods=(None, None)):
    rows = [
        dict(
            row_id="m0/x",
            measurement_id="m0",
            source_id="s0",
            profile="radio",
            component="x",
            epoch_s=10.0,
            frame="EME2000",
            time_system="UTC",
            units="km",
            mask=True,
            reason=None,
        ),
        dict(
            row_id="m1/y",
            measurement_id="m1",
            source_id="s1",
            profile="radio",
            component="y",
            epoch_s=20.0,
            frame="EME2000",
            time_system="UTC",
            units="km",
            mask=True,
            reason=None,
        ),
    ]
    draws = [
        dict(id="d0", weight=0.5, parameters={"state": 0.0}),
        dict(id="d1", weight=0.5, parameters={"state": 1.0}),
    ]
    covariance = [[1.0, 0.5], [0.5, 4.0]]
    candidates = []
    for candidate_id, offset in (("control", 0.0), ("alternative", 0.5)):
        attempts = []
        for draw, prediction in zip(draws, predictions, strict=True):
            attempts.append(
                dict(
                    id=draw["id"],
                    status="complete",
                    prediction=[prediction[0] + offset, prediction[1] + offset],
                    covariance=deepcopy(covariance),
                    components=[
                        dict(period=periods[0]),
                        dict(period=periods[1]),
                    ],
                )
            )
        candidates.append(dict(id=candidate_id, status="complete", attempts=attempts))
    plan = dict(
        arc_id="diagnostic-arc",
        rows=rows,
        draws=draws,
        control="control",
    )
    issue_data = dict(
        schema=ISSUE,
        plan=plan,
        status="issued",
        candidates=candidates,
        planned=4,
        attempted=4,
        completed=4,
    )
    issue = _seal(issue_data)
    observations = observation_packet(
        plan["arc_id"], rows, {row["row_id"]: value for row, value in zip(rows, measured, strict=True)}
    )
    return issue, observations, rows


def _all_horizon(rows):
    return [
        dict(
            id="pass",
            start_s=0.0,
            end_s=30.0,
            row_ids=[row["row_id"] for row in rows],
        )
    ]


def test_scalar_correlated_draws_use_u2_and_report_native_residuals() -> None:
    issue, observations, rows = _documents()
    reports = horizon_diagnostics(
        issue,
        observations,
        _all_horizon(rows),
        expected_sha256=issue["sha256"],
        observations_sha256=observations["sha256"],
    )
    report = reports[0]
    assert report["status"] == "complete"
    assert report["coverage"]["fraction"] == 1.0
    assert report["candidates"][0]["score"]["schema"] == "oel.orbint.comparison_likelihood.v1"
    assert report["candidates"][0]["score"]["sample_ids"] == ["m0/x", "m1/y"]
    assert report["candidates"][0]["residuals"][0]["residuals"] == [5.0, -5.0]
    assert report["paired_score_differences"]
    assert report["control_id"] == "control"
    assert report["strongest_alternative_id"] in {"control", "alternative"}


def test_mixture_cdf_coverage_differs_from_counting_draw_intervals() -> None:
    issue, observations, rows = _documents(measured=(5.0, 4.0))
    reports = horizon_diagnostics(
        issue,
        observations,
        _all_horizon(rows),
        expected_sha256=issue["sha256"],
        observations_sha256=observations["sha256"],
    )
    first = reports[0]["candidates"][0]["residuals"][0]
    assert first["interval_coverage_method"] == "weighted_gaussian_mixture_cdf"
    assert first["interval_coverage"] == 1.0
    assert first["mixture_interval"]["cdf_at_observed"] == pytest.approx(0.5, abs=1e-5)
    assert first["sharpness"] > 0.0


def test_angle_residual_wrap_is_preserved_in_native_component() -> None:
    issue, observations, rows = _documents(
        measured=(359.0, 4.0), predictions=((1.0, 5.0), (2.0, 3.0)), periods=(360.0, None)
    )
    reports = horizon_diagnostics(
        issue,
        observations,
        _all_horizon(rows),
        expected_sha256=issue["sha256"],
        observations_sha256=observations["sha256"],
    )
    residuals = reports[0]["candidates"][0]["residuals"][0]["residuals"]
    assert residuals == [-2.0, -3.0]
    assert reports[0]["candidates"][0]["score"]["periods"] == [360.0, None]


def test_partial_and_unavailable_horizons_report_coverage_without_scoring() -> None:
    issue, observations, rows = _documents()
    partial_values = {rows[0]["row_id"]: 5.0}
    partial = observation_packet("diagnostic-arc", rows, partial_values)
    reports = horizon_diagnostics(
        issue,
        partial,
        _all_horizon(rows),
        expected_sha256=issue["sha256"],
        observations_sha256=partial["sha256"],
    )
    report = reports[0]
    assert report["status"] == "not_ready"
    assert report["coverage"]["missing_row_ids"] == [rows[1]["row_id"]]
    assert all(candidate["score"] is None for candidate in report["candidates"])

    unavailable = horizon_diagnostics(
        issue,
        observations,
        [dict(id="future-pass", start_s=100.0, end_s=200.0, row_ids=[])],
        expected_sha256=issue["sha256"],
        observations_sha256=observations["sha256"],
    )[0]
    assert unavailable["status"] == "not_available"
    assert unavailable["coverage"]["fraction"] is None
    assert unavailable["coverage"]["reason"] == "no scheduled rows in this horizon"


def test_overlapping_horizons_and_reused_rows_are_rejected() -> None:
    issue, observations, rows = _documents()
    with pytest.raises(ValueError, match="overlap"):
        horizon_diagnostics(
            issue,
            observations,
            [
                dict(id="a", start_s=0.0, end_s=15.0, row_ids=[rows[0]["row_id"]]),
                dict(id="b", start_s=10.0, end_s=30.0, row_ids=[rows[1]["row_id"]]),
            ],
            expected_sha256=issue["sha256"],
            observations_sha256=observations["sha256"],
        )


def test_history_bootstrap_keeps_repeated_forecasts_together() -> None:
    records = [
        dict(history_id="h1", margin_nats=1.0),
        dict(history_id="h1", margin_nats=3.0),
        dict(history_id="h2", margin_nats=5.0),
        dict(history_id="h3", margin_nats=-1.0),
    ]
    result = aggregate_histories(records, seed=19)
    assert result["status"] == "complete"
    assert result["record_count"] == 4
    assert result["history_count"] == 3
    assert result["repeated_history_count"] == 1
    assert result["repeat_counts"] == {"h1": 2, "h2": 1, "h3": 1}
    assert result["mean_margin_nats"] == pytest.approx((2.0 + 5.0 - 1.0) / 3.0)
    assert result["interval_nats"][0] <= result["mean_margin_nats"] <= result["interval_nats"][1]
    assert result["sha256"]
    assert result == aggregate_histories(records, seed=19)


def test_history_bootstrap_marks_one_history_descriptive_only() -> None:
    result = aggregate_histories(
        [dict(history_id="h1", margin_nats=1.0), dict(history_id="h1", margin_nats=3.0)],
        seed=0,
    )
    assert result["status"] == "insufficient_independent_histories"
    assert result["history_count"] == 1
    assert result["interval_nats"] is None


def test_diagnostics_reject_mutated_issue_or_observation_receipt() -> None:
    issue, observations, rows = _documents()
    altered = deepcopy(observations)
    altered["data"]["values"][rows[0]["row_id"]] += 1.0
    with pytest.raises(ValueError, match="digest"):
        horizon_diagnostics(
            issue,
            altered,
            _all_horizon(rows),
            expected_sha256=issue["sha256"],
            observations_sha256=observations["sha256"],
        )
