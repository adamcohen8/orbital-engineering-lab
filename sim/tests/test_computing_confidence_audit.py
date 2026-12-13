from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.audit_computing_confidence import (
    audit_assessment,
    audit_file,
    exact_lower_bound,
    minimum_trials,
    reconcile_resource_evidence,
)


def _evidence(*, served_w: float = 90.0, temperature_k: float = 334.0, soc: float = 0.25) -> dict:
    return {
        "compute": {"served_fraction": served_w / 100.0},
        "thermal": {"peak_temperature_k": temperature_k},
        "battery": {"minimum_soc": soc},
        "resource_records": {
            "records": {
                "resource_loads": [
                    {
                        "load_id": "compute_payload",
                        "interval_start_s": 0.0,
                        "time_s": 1.0,
                        "requested_w": 100.0,
                        "served_w": served_w,
                    },
                    {
                        "load_id": "compute_payload",
                        "interval_start_s": 1.0,
                        "time_s": 2.0,
                        "requested_w": 100.0,
                        "served_w": served_w,
                    },
                ],
                "spacecraft_resources": [
                    {"time_s": 0.0, "temperature_k": 320.0, "battery_soc": 0.5},
                    {"time_s": 1.0, "temperature_k": temperature_k, "battery_soc": soc},
                ],
            }
        },
    }


def _assessment(cases: list[dict], findings: list[dict], *, lower_bound: float | None = None) -> dict:
    payload = {
        "plan": {
            "target": 0.3,
            "confidence": 0.95,
            "service_end_s": 2.0,
            "requirements": [
                {
                    "requirement_id": "service",
                    "metric": "compute.served_fraction",
                    "operator": "greater_than_or_equal",
                    "limit": 0.8,
                    "units": "fraction",
                },
                {
                    "requirement_id": "thermal",
                    "metric": "thermal.peak_temperature_k",
                    "operator": "less_than_or_equal",
                    "limit": 335.0,
                    "units": "K",
                },
                {
                    "requirement_id": "battery",
                    "metric": "battery.minimum_soc",
                    "operator": "greater_than_or_equal",
                    "limit": 0.2,
                    "units": "fraction",
                },
            ],
            "trials": [{"iteration": index, "seed": index + 1} for index in range(len(cases))],
        },
        "cases": cases,
        "findings": findings,
        "counts": {
            "planned": len(cases),
            "attempted": len(cases),
            "completed": len(cases),
            "eligible": len(cases),
            "passed": len(cases),
            "failed": 0,
            "unknown": 0,
            "errored": 0,
            "unattempted": 0,
        },
        "decision": "demonstrated" if len(cases) >= 3 else "not_demonstrated",
    }
    if lower_bound is None:
        payload["lower_bound"] = exact_lower_bound(len(cases), len(cases), 0.95)
    else:
        payload["lower_bound"] = lower_bound
    return payload


def test_exact_lower_bound_and_sample_planning_reference_values() -> None:
    assert exact_lower_bound(100, 100, 0.95) == pytest.approx(0.970487, abs=2e-6)
    assert exact_lower_bound(0, 10, 0.95) == 0.0
    assert exact_lower_bound(0, 0, 0.95) is None
    assert minimum_trials(0.99, 0.95) == 299
    assert minimum_trials(0.999, 0.95) == 2995
    assert minimum_trials(0.99, 0.95) - 1 == 298


def test_reconcile_resource_evidence_integrates_power_not_cumulative_fields() -> None:
    result = reconcile_resource_evidence(_evidence(), service_end_s=2.0)
    assert result["requested_energy_j"] == pytest.approx(200.0)
    assert result["served_energy_j"] == pytest.approx(180.0)
    assert result["served_fraction"] == pytest.approx(0.9)
    assert result["peak_temperature_k"] == pytest.approx(334.0)
    assert result["minimum_battery_soc"] == pytest.approx(0.25)


def test_audit_recomputes_joint_status_and_bound_without_solver() -> None:
    cases = [{"iteration": index, "execution": "completed", "evidence": _evidence()} for index in range(3)]
    finding_results = [
        {"requirement_id": "service", "status": "passed", "observed": 0.9},
        {"requirement_id": "thermal", "status": "passed", "observed": 334.0},
        {"requirement_id": "battery", "status": "passed", "observed": 0.25},
    ]
    findings = [{"iteration": index, "status": "passed", "results": finding_results} for index in range(3)]
    result = audit_assessment(_assessment(cases, findings))
    assert result["valid"] is True
    assert result["counts"]["passed"] == 3
    assert result["decision"] == "demonstrated"
    assert result["lower_bound"] == pytest.approx(exact_lower_bound(3, 3, 0.95))


def test_audit_detects_tampered_finding_and_bound() -> None:
    cases = [{"iteration": 0, "execution": "completed", "evidence": _evidence()}]
    findings = [{"iteration": 0, "status": "failed", "results": []}]
    result = audit_assessment(_assessment(cases, findings, lower_bound=0.99))
    assert result["valid"] is False
    assert any("recorded status" in issue for issue in result["issues"])
    assert any("lower_bound" in issue for issue in result["issues"])


def test_audit_preserves_unknown_when_resource_history_is_missing() -> None:
    case = {
        "iteration": 0,
        "execution": "completed",
        "evidence": {"metrics": {"compute.served_fraction": {"value": 0.9, "units": "fraction"}}},
    }
    finding = {"iteration": 0, "status": "unknown", "results": []}
    result = audit_assessment(_assessment([case], [finding]), assessment_path=Path("/tmp/assessment.json"))
    assert result["valid"] is False  # the fixture's declared count/decision are intentionally inconsistent
    assert result["cases"][0]["status"] == "unknown"


def test_audit_file_derives_only_the_expected_campaign_evidence_paths(tmp_path: Path) -> None:
    records = _evidence()["resource_records"]
    history = {
        "objects": {
            "spacecraft": [
                {"time_s": 0.0, "temperature_k": 320.0, "battery_soc": 0.5},
                {"time_s": 1.0, "temperature_k": 334.0, "battery_soc": 0.25},
            ]
        }
    }
    run_dir = tmp_path / "runs" / "mc_run_0000"
    run_dir.mkdir(parents=True)
    (run_dir / "spacecraft_resource_records.json").write_text(json.dumps(records), encoding="utf-8")
    (run_dir / "spacecraft_resources.json").write_text(json.dumps(history), encoding="utf-8")
    (run_dir / "effective_config.json").write_text(
        json.dumps({"objects": {"spacecraft": {"specs": {"power": {"battery_capacity_wh": 12000.0}}}}}),
        encoding="utf-8",
    )
    case = {
        "iteration": 0,
        "execution": "completed",
        "evidence": {
            "thermal": {"peak_temperature_k": 334.0},
            "battery": {"minimum_soc": 0.25},
            "compute": {"served_fraction": 0.9},
        },
    }
    finding_results = [
        {"requirement_id": "service", "status": "passed", "observed": 0.9},
        {"requirement_id": "thermal", "status": "passed", "observed": 334.0},
        {"requirement_id": "battery", "status": "passed", "observed": 0.25},
    ]
    assessment = _assessment([case], [{"iteration": 0, "status": "passed", "results": finding_results}])
    assessment_path = tmp_path / "assessment.json"
    assessment_path.write_text(json.dumps(assessment), encoding="utf-8")
    result = audit_file(assessment_path)
    assert result["valid"] is True
    assert result["cases"][0]["reconciled"]["served_fraction"] == pytest.approx(0.9)


def test_audit_file_does_not_follow_a_path_embedded_in_case_evidence(tmp_path: Path) -> None:
    case = {
        "iteration": 0,
        "execution": "completed",
        "evidence": {
            "resource_records_path": str(tmp_path / "arbitrary.json"),
            "thermal": {"peak_temperature_k": 334.0},
            "battery": {"minimum_soc": 0.25},
            "compute": {"served_fraction": 0.9},
        },
    }
    finding_results = [
        {"requirement_id": "service", "status": "passed", "observed": 0.9},
        {"requirement_id": "thermal", "status": "passed", "observed": 334.0},
        {"requirement_id": "battery", "status": "passed", "observed": 0.25},
    ]
    assessment = _assessment([case], [{"iteration": 0, "status": "passed", "results": finding_results}])
    assessment_path = tmp_path / "assessment.json"
    assessment_path.write_text(json.dumps(assessment), encoding="utf-8")
    result = audit_file(assessment_path)
    assert result["valid"] is False
    assert any("missing retained evidence" in issue for issue in result["issues"])
