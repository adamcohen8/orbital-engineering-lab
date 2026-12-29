"""Tests for the engineer-facing OD review packet."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest


def _result() -> dict:
    records = []
    for time_s in (0.0, 10.0, 20.0):
        records.append(
            {
                "time_s": time_s,
                "filtered_state": [7000.0, 0.0, 0.0, 0.0, 7.5, 0.0],
                "filtered_covariance": (np.eye(6) * 1.0e-6).tolist(),
                "predicted_state": [7000.0, 0.0, 0.0, 0.0, 7.5, 0.0],
                "predicted_covariance": (np.eye(6) * (1.0e-6 + time_s * 1.0e-7)).tolist(),
            }
        )
    return {
        "workflow_schema": "oel.pro_tracking_od_evidence.v1",
        "object_id": "demo-sat",
        "records": records,
        "quality_gates": {"converged": True, "observability": True},
        "tracking_audit": {
            "rows": [
                {
                    "time_s": 0.0,
                    "station_id": "GS-1",
                    "pass_id": "pass-1",
                    "decision": "fit",
                    "components": ["range"],
                    "residual": [0.002],
                    "normalized": [0.5],
                },
                {
                    "time_s": 10.0,
                    "station_id": "GS-1",
                    "pass_id": "pass-1",
                    "decision": "rejected",
                    "components": ["range"],
                    "residual": [0.02],
                    "normalized": [3.2],
                },
            ]
        },
        "identifiability": {"data_rank": 6, "dimension": 6, "parameter_claim_gate_passed": True},
    }


def _reference() -> dict:
    state = np.array([[7000.0, 0.0, 0.0, 0.0, 7.5, 0.0], [7000.001, 0.0, 0.0, 0.0, 7.5, 0.0]])
    return {
        "times_s": [10.0, 20.0],
        "predicted_states_km_km_s": state.tolist(),
        "reference_states_km_km_s": (state + np.array([[1.0e-4, 0, 0, 0, 0, 0], [2.0e-4, 0, 0, 0, 0, 0]])).tolist(),
        "predicted_covariances": np.tile(np.eye(6)[None] * 1.0e-6, (2, 1, 1)).tolist(),
        "forecast_origin_s": 0.0,
        "horizons_s": [10.0, 20.0],
        "fit_times_s": [0.0],
        "fit_sample_ids": ["fit-0"],
        "sample_ids": ["forecast-1", "forecast-2"],
    }


def test_engineer_review_separates_formal_growth_and_realized_reference():
    from sim.review.od_engineer import build_engineer_review, verify_engineer_review

    packet = build_engineer_review(
        _result(),
        reference=_reference(),
        requirements=[
            {
                "name": "formal terminal sigma",
                "metric": "predicted.terminal_position_rss_sigma_m",
                "limit": 10.0,
                "direction": "at_most",
                "units": "m",
            }
        ],
    )
    data = verify_engineer_review(packet)
    assert data["quality"]["disposition"] == "accepted"
    assert data["measurement"]["rejected_count"] == 1
    assert data["realized"]["status"] == "available"
    assert data["realized"]["qualification_status"] == "descriptive_forecast_only"
    assert (
        data["covariance_growth"]["predicted"][-1]["position_rss_sigma_m"]
        > data["covariance_growth"]["predicted"][0]["position_rss_sigma_m"]
    )


def test_engineer_review_requires_explicit_reference_for_realized_claims():
    from sim.review.od_engineer import build_engineer_review

    data = build_engineer_review(_result())["data"]
    assert data["quality"]["disposition"] == "review_required"
    assert data["realized"]["status"] == "unavailable"
    assert any("independent" in text for text in data["limitations"])


def test_engineer_review_rejects_bad_covariance_and_invalid_digest():
    from sim.review.od_engineer import build_engineer_review, verify_engineer_review

    bad = _result()
    bad["records"][1]["predicted_covariance"][0][0] = -1.0
    with pytest.raises(ValueError, match="positive semidefinite"):
        build_engineer_review(bad)
    packet = build_engineer_review(_result())
    packet["data"]["object_id"] = "changed"
    with pytest.raises(ValueError, match="digest"):
        verify_engineer_review(packet)


def test_engineer_review_accepts_augmented_state_records():
    from sim.review.od_engineer import build_engineer_review

    result = _result()
    for row in result["records"]:
        state = row.pop("predicted_state") + [0.1]
        covariance = np.zeros((7, 7))
        covariance[:6, :6] = np.asarray(row.pop("predicted_covariance"))
        covariance[6, 6] = 0.25
        row["state"] = state
        row["covariance"] = covariance.tolist()
    packet = build_engineer_review(result)
    assert packet["data"]["covariance_growth"]["filtered"]


def test_engineer_review_cli_writes_portable_render(tmp_path):
    source = tmp_path / "result.json"
    source.write_text(json.dumps(_result()), encoding="utf-8")
    output = tmp_path / "review"
    from sim.review.od import main

    assert main(["engineer-review", str(source), "--output", str(output)]) == 0
    assert (output / "review.json").is_file()
    assert (output / "summary.md").is_file()
    assert (output / "figures.json").is_file()


def test_engineer_review_reads_operation_directory_disposition(tmp_path):
    from sim.review.od_engineer import review_solution

    operation = tmp_path / "operation-000000"
    operation.mkdir()
    (operation / "result.json").write_text(json.dumps(_result()), encoding="utf-8")
    (operation / "disposition.json").write_text(
        json.dumps({"disposition": "degraded", "can_issue": False, "evidence": {"metrics": {}}}),
        encoding="utf-8",
    )
    packet = review_solution(operation)
    assert packet["data"]["quality"]["disposition"] == "degraded"
    assert packet["data"]["quality"]["can_issue"] is False


def test_augmented_state_keeps_parameter_sigma_and_ric_growth():
    from sim.review.od_engineer import build_engineer_review

    result = _result()
    for row in result["records"]:
        row["filtered_state"].append(0.25)
        row["predicted_state"].append(0.25)
        covariance = np.zeros((7, 7))
        covariance[:6, :6] = np.asarray(row["filtered_covariance"])
        covariance[6, 6] = 0.04
        row["filtered_covariance"] = covariance.tolist()
        covariance_predicted = np.zeros((7, 7))
        covariance_predicted[:6, :6] = np.asarray(row["predicted_covariance"])
        covariance_predicted[6, 6] = 0.09
        row["predicted_covariance"] = covariance_predicted.tolist()
    result["identifiability"] = {
        "data_rank": 7,
        "dimension": 7,
        "parameter_order": ["x_km", "y_km", "z_km", "vx_km_s", "vy_km_s", "vz_km_s", "range_bias_km"],
        "parameter_claim_gate_passed": True,
        "terminal_correlation": np.eye(7).tolist(),
    }
    data = build_engineer_review(result)["data"]
    row = data["covariance_growth"]["predicted"][-1]
    assert row["state_dimension"] == 7
    assert row["parameter_sigma"] == [{"index": 6, "name": "range_bias_km", "sigma": 0.3}]
    assert len(row["position_rtn_sigma_m"]) == 3
    assert len(row["velocity_rtn_sigma_m_s"]) == 3
    assert data["parameter_correlations"]["parameter_order"][-1] == "range_bias_km"


def test_reference_binding_is_verified_or_fails_closed():
    from sim.review.od_engineer import _digest, build_engineer_review

    result = _result()
    reference = _reference()
    reference["issued_solution_sha256"] = _digest(result)
    data = build_engineer_review(result, reference=reference)["data"]
    assert data["realized"]["binding"]["status"] == "verified"
    assert data["realized"]["binding"]["verified"] is True

    mismatch = dict(reference, issued_solution_sha256="f" * 64)
    failed = build_engineer_review(result, reference=mismatch)["data"]
    assert failed["realized"]["status"] == "invalid"
    assert failed["realized"]["binding"]["status"] == "mismatch"


def test_tracking_audit_groups_station_pass_channel_prefit_and_postfit():
    from sim.review.od_engineer import build_engineer_review

    result = _result()
    for index, row in enumerate(result["tracking_audit"]["rows"]):
        row.update(
            signal_id="S-band",
            postfit_residual=[0.001 * (index + 1)],
            postfit_normalized=[0.1 * (index + 1)],
        )
    measurement = build_engineer_review(result)["data"]["measurement"]
    assert measurement["postfit_status"] == "available"
    assert measurement["grouped"]["station"]["GS-1"]["prefit"]["count"] == 2
    assert measurement["grouped"]["pass"]["pass-1"]["postfit"]["count"] == 2
    assert measurement["grouped"]["channel"]["S-band"]["postfit"]["normalized_count"] == 2


def test_engineer_review_reads_standalone_precision_solver_report_with_caveat(tmp_path: Path):
    from sim.review.od_engineer import build_engineer_review, verify_engineer_review

    receipt = {
        "method": "slr_geodetic",
        "solver_report": {
            "schema": "oel.geodetic_slr.v1",
            "initial_state_eci_km_km_s": [7000.0, 0.0, 0.0, 0.0, 7.5, 0.0],
            "covariance_m2": [[1.0]],
            "errors_m": [0.2, -0.1],
            "holdout_assimilated": False,
        },
        "observations": [
            {
                "measurement_id": "slr-1",
                "station_id": "STA",
                "pass_id": "pass-1",
                "time_s": 0.0,
                "measurement_type": "two_way_laser_range",
                "partition": "fit",
                "assimilated": True,
                "residual": 0.1,
            }
        ],
        "forecasts": [
            {
                "measurement_id": "slr-2",
                "station_id": "STA",
                "pass_id": "pass-1",
                "time_s": 60.0,
                "measurement_type": "two_way_laser_range",
                "partition": "holdout",
                "assimilated": False,
                "residual": 0.2,
            }
        ],
    }
    data = verify_engineer_review(build_engineer_review(receipt))
    assert data["receipt"]["status"] == "standalone_solver_report"
    assert data["quality"]["disposition"] == "review_required"
    assert data["covariance_growth"]["predicted"] == []
    assert any("standalone solver_report" in text for text in data["limitations"])
    assert data["measurement"]["grouped"]["station"]["STA"]["prefit"]["count"] == 1
    source = tmp_path / "precision-receipt.json"
    source.write_text(json.dumps(receipt), encoding="utf-8")
    output = tmp_path / "precision-review"
    from sim.review.od import main

    assert main(["engineer-review", str(source), "--output", str(output)]) == 0
    cli_data = json.loads((output / "review.json").read_text(encoding="utf-8"))["data"]
    assert cli_data["receipt"]["status"] == "standalone_solver_report"


def test_public_cli_reviews_actual_operation_ledger_result(tmp_path: Path):
    from examples.tracking_od.maneuver_tracking import maneuver_problem

    problem_path = tmp_path / "problem.json"
    policy_path = tmp_path / "policy.json"
    ledger_path = tmp_path / "ledger"
    review_path = tmp_path / "review"
    problem_path.write_text(json.dumps(maneuver_problem(fault="quiet"), allow_nan=False), encoding="utf-8")
    policy_path.write_text(
        json.dumps({"max_age_s": 120.0, "max_position_sigma_m": 100.0, "max_rejected_fraction": 0.6}),
        encoding="utf-8",
    )
    issue = subprocess.run(
        [
            sys.executable,
            "-m",
            "sim.od_operations",
            "issue",
            str(problem_path),
            "--ledger",
            str(ledger_path),
            "--policy",
            str(policy_path),
            "--forecast-times-s",
            "315",
            "330",
            "--issued-at-s",
            "300",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert issue.returncode == 0, issue.stderr
    review = subprocess.run(
        [
            sys.executable,
            "-m",
            "sim.review.od",
            "engineer-review",
            str(ledger_path / "operations" / "operation-000000"),
            "--policy",
            str(policy_path),
            "--output",
            str(review_path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert review.returncode == 0, review.stderr
    packet = json.loads((review_path / "review.json").read_text(encoding="utf-8"))
    data = packet["data"]
    assert data["quality"]["source"] == "operation_ledger"
    assert data["operation"]["operation"] == "operation-000000"
    assert data["forecast_rows"]["source"] == "operational_ephemeris"
    assert len(data["forecast_rows"]["rows"]) == 2
    assert data["metrics"]["forecast"]["terminal_position_rss_sigma_m"] == pytest.approx(
        data["covariance_growth"]["forecast"][-1]["position_rss_sigma_m"]
    )
    assert data["metrics"]["forecast"]["terminal_position_rss_sigma_m"] != pytest.approx(
        data["metrics"]["predicted"]["terminal_position_rss_sigma_m"]
    )
    figures = json.loads((review_path / "figures.json").read_text(encoding="utf-8"))["figures"]
    assert {item["quality"]["automated_status"] for item in figures.values()} == {"passed"}
    from sim.review.od_engineer import review_solution

    stored = json.loads(
        (ledger_path / "operations" / "operation-000000" / "engineer-review.json").read_text(encoding="utf-8")
    )
    assert review_solution(ledger_path / "operations" / "operation-000000")["sha256"] == stored["sha256"]

    operation_dir = ledger_path / "operations" / "operation-000000"
    result = json.loads((operation_dir / "result.json").read_text(encoding="utf-8"))
    manifest = json.loads((operation_dir / "manifest.json").read_text(encoding="utf-8"))
    rows = result["operational_ephemeris"]
    reference_path = tmp_path / "reference.json"
    reference_states = [
        (np.asarray(row["state"], dtype=float) + np.array([1.0e-6, 0.0, 0.0, 0.0, 0.0, 0.0])).tolist()
        for row in rows
    ]
    reference_path.write_text(
        json.dumps(
            {
                "times_s": [row["time_s"] for row in rows],
                "predicted_states_km_km_s": [row["state"] for row in rows],
                "reference_states_km_km_s": reference_states,
                "predicted_covariances": [row["covariance"] for row in rows],
                "forecast_origin_s": 300.0,
                "horizons_s": [15.0, 30.0],
                "fit_times_s": [300.0],
                "fit_sample_ids": ["issue-boundary"],
                "sample_ids": ["forecast-315", "forecast-330"],
                "issued_solution_sha256": manifest["result_sha256"],
            },
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    bound_review_path = tmp_path / "bound-review"
    bound = subprocess.run(
        [
            sys.executable,
            "-m",
            "sim.review.od",
            "engineer-review",
            str(operation_dir),
            "--reference",
            str(reference_path),
            "--output",
            str(bound_review_path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert bound.returncode == 0, bound.stderr
    bound_data = json.loads((bound_review_path / "review.json").read_text(encoding="utf-8"))["data"]
    assert bound_data["realized"]["status"] == "available"
    assert bound_data["realized"]["binding"]["status"] == "verified"


@pytest.mark.parametrize("missing", ["last", "all"])
def test_predicted_requirement_needs_terminal_prediction(missing):
    from sim.review.od_engineer import build_engineer_review

    result = _result()
    for row in result["records"][-1:] if missing == "last" else result["records"]:
        del row["predicted_covariance"]
    data = build_engineer_review(
        result, requirements=[{"name": "prediction", "metric": "predicted.terminal_position_rss_sigma_m", "limit": 10}]
    )["data"]
    assert data["covariance_growth"]["filtered"]
    assert data["metrics"]["predicted"]["terminal_position_rss_sigma_m"] is None
    assert data["quality"]["requirements"][0]["status"] == "unavailable"
    assert data["quality"]["disposition"] == "review_required"


def test_forecast_terminal_uses_final_row_across_layouts_and_missing_data():
    from sim.review.od_engineer import build_engineer_review, describe_engineer_review

    result = _result()
    first, last = result["records"][1:]
    result["operational_ephemeris"] = [
        dict(time_s=10, state=first["predicted_state"], covariance=first["predicted_covariance"]),
        last,
    ]
    packet = build_engineer_review(result)
    assert packet["data"]["metrics"]["forecast"]["terminal_position_rss_sigma_m"] == pytest.approx(3)
    del last["predicted_covariance"]
    packet = build_engineer_review(result, previous_result=result)
    data = packet["data"]
    assert len(data["covariance_growth"]["forecast"]) == 1
    assert data["metrics"]["forecast"]["terminal_position_rss_sigma_m"] is None
    assert data["previous_issue"]["delta"]["terminal_forecast_position_rss_sigma_m"] is None
    assert "Terminal operational forecast position" not in describe_engineer_review(packet)


def test_unbound_reference_can_be_described_but_cannot_pass_accuracy_requirement():
    from sim.review.od_engineer import _digest, build_engineer_review

    result = _result()
    reference = _reference()
    requirements = [{"name": "accuracy", "metric": "realized.last_horizon_position_error_m", "limit": 1}]
    data = build_engineer_review(result, reference=reference, requirements=requirements)["data"]
    assert data["realized"]["horizons"][-1]["endpoint_position_error_m"] == pytest.approx(0.2)
    assert data["quality"]["requirements"][0]["status"] == "unavailable"
    assert data["quality"]["disposition"] == "review_required"
    reference["issued_solution_sha256"] = _digest(result)
    bound = build_engineer_review(result, reference=reference, requirements=requirements)["data"]
    assert bound["quality"]["requirements"][0]["status"] == "pass"


@pytest.mark.parametrize("declared", [None, "d" * 64])
def test_engineer_review_keeps_normalized_binding_separate_from_declared_digest(declared):
    from sim.review.od_engineer import _digest, _normalize_result_payload, build_engineer_review, verify_engineer_review

    result = _result()
    if declared:
        result["result_sha256"] = declared
    normalized = _digest(_normalize_result_payload(result))
    assert normalized != _digest(result)
    reference = dict(_reference(), issued_solution_sha256=normalized)
    packet = build_engineer_review(result, reference=reference, operation_metadata={"operation": "demo"})
    data = verify_engineer_review(packet)
    assert data["realized"]["binding"]["verified"]
    assert data["operation"]["result_sha256"] == data["source_sha256"] == data["solution_sha256"] == (
        declared or normalized
    )
    result["records"][0]["filtered_covariance"][0][0] *= 2.0
    changed = build_engineer_review(result, reference=reference)
    assert changed["data"]["realized"]["binding"]["status"] == "mismatch"


def test_engineer_review_preserves_json_and_numpy_canonicalization():
    from sim.review.od_engineer import _canonical, _digest

    value = {3: (np.array([1.0, -0.0]), np.int32(7), np.float64(1.5), np.bool_(True), "x", None)}
    canonical = _canonical(value)
    assert json.dumps(canonical) == '{"3": [[1.0, -0.0], 7, 1.5, true, "x", null]}'
    for invalid in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="OD review cannot contain non-finite numbers"):
            _digest({"rows": [[1.0, invalid]]})
