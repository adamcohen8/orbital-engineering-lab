from __future__ import annotations

from pathlib import Path

import pytest

from sim.analysis.study_assertions import (
    StudyAssertionError,
    evaluate_assertion,
    normalize_assertion,
)
from sim.analysis.study_lifecycle import StudyClaims, StudyLifecycleError, build_study_bundle, inspect_study_bundle
from sim.tests.test_study_lifecycle import _claims, _plan, _request, _write_sources


def test_numeric_assertions_compare_with_units_and_tolerance() -> None:
    assertion = normalize_assertion(
        {
            "assertion_id": "minimum-soc",
            "evidence": {"step_id": "power", "json_pointer": "/battery/minimum_soc_fraction"},
            "operator": "greater_than_or_equal",
            "expected": 0.2,
            "units": "fraction",
            "tolerance": 1.0e-12,
            "scope": "retained_evidence",
        },
        field="assertion",
        step_ids={"power"},
    )
    result = evaluate_assertion(
        assertion,
        {"power": {"battery": {"minimum_soc_fraction": 0.1999999999995}}},
    )
    assert result["status"] == "passed"
    assert result["units"] == "fraction"


def test_numeric_limit_assertions_retain_signed_margin() -> None:
    assertion = normalize_assertion(
        {
            "assertion_id": "temperature-limit",
            "evidence": {"step_id": "thermal", "json_pointer": "/peak_temp_k"},
            "operator": "less_than_or_equal",
            "expected": 340.0,
            "units": "K",
            "scope": "retained_evidence",
        },
        field="assertion",
        step_ids={"thermal"},
    )
    passed = evaluate_assertion(assertion, {"thermal": {"peak_temp_k": 332.0}})
    failed = evaluate_assertion(assertion, {"thermal": {"peak_temp_k": 342.0}})
    assert passed["margin"] == pytest.approx(8.0)
    assert passed["margin_units"] == "K"
    assert failed["margin"] == pytest.approx(-2.0)


def test_explicitly_unavailable_assertion_is_not_evaluated() -> None:
    assertion = normalize_assertion(
        {
            "assertion_id": "screen-temperature",
            "evidence": {"step_id": "thermal", "json_pointer": "/peak_temp_k"},
            "operator": "less_than",
            "expected": 1200.0,
            "units": "K",
            "scope": "retained_evidence",
        },
        field="assertion",
        step_ids={"thermal"},
    )
    result = evaluate_assertion(
        assertion,
        {
            "thermal": {
                "peak_temp_k": 0.0,
                "metric_availability": {
                    "peak_temp_k": {"status": "disabled", "reason": "thermal_model_not_integrated"}
                },
            }
        },
    )
    assert result["status"] == "not_evaluated"
    assert result["availability"] == "disabled"


def test_nested_comparison_assertion_honors_case_level_availability() -> None:
    assertion = normalize_assertion(
        {
            "assertion_id": "case-temperature",
            "evidence": {"step_id": "comparison", "json_pointer": "/case_results/0/summary/peak_temp_k"},
            "operator": "less_than",
            "expected": 1200.0,
            "units": "K",
            "scope": "retained_evidence",
        },
        field="assertion",
        step_ids={"comparison"},
    )
    result = evaluate_assertion(
        assertion,
        {
            "comparison": {
                "case_results": [
                    {
                        "summary": {"peak_temp_k": 0.0},
                        "metric_availability": {
                            "peak_temp_k": {"status": "disabled", "reason": "thermal_disabled"},
                        },
                    },
                ],
            },
        },
    )
    assert result["status"] == "not_evaluated"
    assert result["reason"] == "thermal_disabled"


def test_legacy_screen_assertion_does_not_pass_zero_temperature() -> None:
    assertion = normalize_assertion(
        {
            "assertion_id": "legacy-temperature",
            "evidence": {"step_id": "pass", "json_pointer": "/summary/peak_temp_k"},
            "operator": "less_than",
            "expected": 1200.0,
            "units": "K",
            "scope": "retained_evidence",
        },
        field="assertion",
        step_ids={"pass"},
    )
    result = evaluate_assertion(
        assertion,
        {"pass": {"summary": {"peak_temp_k": 0.0}, "resources": {"fidelity": "screen"}}},
    )
    assert result["status"] == "not_evaluated"
    assert result["availability"] == "disabled"


def test_assertion_preserves_component_time_and_result_identities() -> None:
    assertion = normalize_assertion(
        {
            "assertion_id": "thermal-result",
            "evidence": {"step_id": "pass", "json_pointer": "/summary/peak_temp_k"},
            "operator": "less_than",
            "expected": 340.0,
            "units": "K",
            "scope": "retained_evidence",
        },
        field="assertion",
        step_ids={"pass"},
    )
    digest = "b" * 64
    result = evaluate_assertion(
        assertion,
        {
            "pass": {
                "summary": {"peak_temp_k": 338.0},
                "metric_availability": {
                    "peak_temp_k": {
                        "status": "evaluated",
                        "units": "K",
                        "component": "thermal",
                        "time_s": 7.5,
                        "input_semantic_sha256": digest,
                        "result_semantic_sha256": digest,
                    },
                },
            },
        },
    )
    assert result["status"] == "passed"
    assert result["provenance"]["component"] == "thermal"
    assert result["provenance"]["time_s"] == pytest.approx(7.5)
    assert result["provenance"]["result_semantic_sha256"] == digest
    packet_result = evaluate_assertion(
        assertion,
        {"pass": {"summary": {"peak_temp_k": 338.0}, "input_semantic_sha256": digest}},
    )
    assert packet_result["status"] == "passed"
    assert packet_result["provenance"]["input_semantic_sha256"] == digest


def test_assertion_rejects_availability_units_that_contradict_pointer_units() -> None:
    assertion = normalize_assertion(
        {
            "assertion_id": "distance-unit",
            "evidence": {"step_id": "comparison", "json_pointer": "/distance_km"},
            "operator": "less_than",
            "expected": 2.0,
            "units": "km",
            "scope": "retained_evidence",
        },
        field="assertion",
        step_ids={"comparison"},
    )
    result = evaluate_assertion(
        assertion,
        {
            "comparison": {
                "distance_km": 1.0,
                "metric_availability": {"distance_km": {"status": "evaluated", "units": "m"}},
            },
        },
    )
    assert result["status"] == "unsupported"
    assert result["reason"] == "units_incompatible"


def test_contradicted_summary_is_not_a_passed_assertion() -> None:
    assertion = normalize_assertion(
        {
            "assertion_id": "summary-consistency",
            "evidence": {"step_id": "pass", "json_pointer": "/peak_temp_k"},
            "operator": "less_than",
            "expected": 340.0,
            "units": "K",
            "scope": "retained_evidence",
        },
        field="assertion",
        step_ids={"pass"},
    )
    result = evaluate_assertion(
        assertion,
        {"pass": {"status": "inconclusive", "feasible": True, "peak_temp_k": 330.0}},
    )
    assert result["status"] == "error"
    assert result["reason"] == "contradicted_summary"


@pytest.mark.parametrize(
    ("pointer", "units", "reason"),
    [
        ("/distance_km", "m", "units_incompatible"),
        ("/distance", "km", "units_unknown"),
    ],
)
def test_numeric_assertions_reject_incompatible_or_unknown_units(pointer, units, reason) -> None:
    assertion = normalize_assertion(
        {
            "assertion_id": "unit-check",
            "evidence": {"step_id": "step", "json_pointer": pointer},
            "operator": "equals",
            "expected": 1.0,
            "units": units,
            "scope": "retained_evidence",
        },
        field="assertion",
        step_ids={"step"},
    )
    result = evaluate_assertion(assertion, {"step": {"distance_km": 1.0, "distance": 1.0}})
    assert result["status"] == "unsupported"
    assert result["reason"] == reason


@pytest.mark.parametrize(
    ("operator", "expected", "actual", "status"),
    [
        ("equals", True, False, "failed"),
        ("is_true", None, False, "failed"),
        ("greater_than", 2.0, 1.0, "failed"),
        ("in", ["feasible", "complete"], "infeasible", "failed"),
    ],
)
def test_assertion_outcomes_report_failed_comparisons(operator, expected, actual, status) -> None:
    raw = {
        "assertion_id": "check",
        "evidence": {"step_id": "step", "json_pointer": "/value_s"},
        "operator": operator,
        "scope": "retained_evidence",
    }
    if operator not in {"is_true", "is_false", "exists", "not_exists"}:
        raw["expected"] = expected
        if isinstance(expected, (int, float)) and not isinstance(expected, bool):
            raw["units"] = "s"
    assertion = normalize_assertion(raw, field="assertion", step_ids={"step"})
    result = evaluate_assertion(assertion, {"step": {"value_s": actual}})
    assert result["status"] == status


def test_missing_and_unsupported_scopes_are_explicit() -> None:
    missing = normalize_assertion(
        {
            "assertion_id": "missing",
            "evidence": {"step_id": "step", "json_pointer": "/missing"},
            "operator": "exists",
            "scope": "retained_evidence",
        },
        field="assertion",
        step_ids={"step"},
    )
    unsupported = normalize_assertion(
        {
            "assertion_id": "replay",
            "evidence": {"step_id": "step", "json_pointer": "/value"},
            "operator": "equals",
            "expected": 1,
            "units": "count",
            "scope": "authoritative_replay",
        },
        field="assertion",
        step_ids={"step"},
    )
    assert evaluate_assertion(missing, {"step": {"value": 1}})["status"] == "missing"
    assert evaluate_assertion(unsupported, {"step": {"value": 1}})["status"] == "unsupported"


def test_numeric_assertions_require_units() -> None:
    with pytest.raises(StudyAssertionError, match="units is required"):
        normalize_assertion(
            {
                "assertion_id": "check",
                "evidence": {"step_id": "step", "json_pointer": "/value"},
                "operator": "equals",
                "expected": 1.0,
                "scope": "retained_evidence",
            },
            field="assertion",
            step_ids={"step"},
        )


def test_numeric_membership_assertions_require_units() -> None:
    with pytest.raises(StudyAssertionError, match="units is required"):
        normalize_assertion(
            {
                "assertion_id": "check",
                "evidence": {"step_id": "step", "json_pointer": "/value_s"},
                "operator": "in",
                "expected": [1.0, 2.0],
                "scope": "retained_evidence",
            },
            field="assertion",
            step_ids={"step"},
        )


def test_assertion_presence_operators_distinguish_present_and_absent_values() -> None:
    for operator, pointer, status in (
        ("exists", "/value", "passed"),
        ("not_exists", "/value", "failed"),
        ("not_exists", "/missing", "passed"),
    ):
        assertion = normalize_assertion(
            {
                "assertion_id": f"{operator}-{pointer[1:]}",
                "evidence": {"step_id": "step", "json_pointer": pointer},
                "operator": operator,
                "scope": "retained_evidence",
            },
            field="assertion",
            step_ids={"step"},
        )
        assert evaluate_assertion(assertion, {"step": {"value": 1}})["status"] == status


def test_boolean_membership_does_not_coerce_to_numeric() -> None:
    assertion = normalize_assertion(
        {
            "assertion_id": "boolean-membership",
            "evidence": {"step_id": "step", "json_pointer": "/flag"},
            "operator": "in",
            "expected": [1],
            "units": "count",
            "scope": "retained_evidence",
        },
        field="assertion",
        step_ids={"step"},
    )
    assert evaluate_assertion(assertion, {"step": {"flag": True}})["status"] == "failed"


def test_legacy_v1_claim_shape_remains_unchanged_without_extension(tmp_path: Path) -> None:
    request = _request(("trajectory_targeting",))
    plan = _plan(("trajectory_targeting",))
    normalized = StudyClaims.from_mapping(_claims(("trajectory_targeting",)), request, plan).to_dict()
    claim = normalized["claims"][0]
    assert "status" not in claim
    assert "verification_scope" not in claim
    assert "assertions" not in claim
    sources = _write_sources(tmp_path / "sources", ("trajectory_targeting",))
    artifacts = build_study_bundle(request, plan, _claims(("trajectory_targeting",)), sources, tmp_path / "bundle")
    inspection = inspect_study_bundle(artifacts.output_dir)
    assert inspection["verification_scopes"]["assertions"] == "not_evaluated"
    assert inspection["claims"][0]["status"] == "freeform"


def test_legacy_v1_claims_round_trip_without_extension() -> None:
    request = _request(("trajectory_targeting",))
    plan = _plan(("trajectory_targeting",))
    first = StudyClaims.from_mapping(_claims(("trajectory_targeting",)), request, plan).to_dict()
    second = StudyClaims.from_mapping(first, request, plan).to_dict()
    assert second == first
    assert "status" not in second["claims"][0]
    assert "verification_scope" not in second["claims"][0]
    assert "assertions" not in second["claims"][0]


def test_bundle_reports_machine_assertion_scope_and_status(tmp_path: Path) -> None:
    request = _request(("spacecraft_power",))
    plan = _plan(("spacecraft_power",))
    claims = _claims(("spacecraft_power",))
    claims["claims"][0].update(
        {
            "status": "supported",
            "verification_scope": ["retained_evidence"],
            "assertions": [
                {
                    "assertion_id": "feasible",
                    "evidence": {"step_id": "spacecraft-power", "json_pointer": "/feasibility"},
                    "operator": "equals",
                    "expected": "feasible",
                    "scope": "retained_evidence",
                }
            ],
        }
    )
    sources = _write_sources(tmp_path / "sources", ("spacecraft_power",))
    artifacts = build_study_bundle(request, plan, claims, sources, tmp_path / "bundle")
    inspection = inspect_study_bundle(artifacts.output_dir)
    assert inspection["verification_scopes"]["assertions"] == "passed"
    assert inspection["assertion_status_counts"] == {"passed": 1}
    assert inspection["assertion_outcomes"][0]["assertions"][0]["status"] == "passed"
    assert inspection["claims"][0]["status"] == "supported"


def test_bundle_reports_unsupported_scope_separately_from_failed_comparison(tmp_path: Path) -> None:
    request = _request(("spacecraft_power",))
    plan = _plan(("spacecraft_power",))
    claims = _claims(("spacecraft_power",))
    claims["claims"][0]["assertions"] = [
        {
            "assertion_id": "replay-required",
            "evidence": {"step_id": "spacecraft-power", "json_pointer": "/feasibility"},
            "operator": "equals",
            "expected": "feasible",
            "scope": "authoritative_replay",
        }
    ]
    sources = _write_sources(tmp_path / "sources", ("spacecraft_power",))
    result = inspect_study_bundle(
        build_study_bundle(request, plan, claims, sources, tmp_path / "bundle").output_dir
    )
    assert result["status"] == "verified"
    assert result["verification_scopes"]["assertions"] == "unsupported"
    assert result["assertion_status_counts"] == {"unsupported": 1}


def test_assertion_step_must_be_cited_by_its_claim(tmp_path: Path) -> None:
    request = _request(("spacecraft_power", "orbit_lifetime"))
    plan = _plan(("spacecraft_power", "orbit_lifetime"))
    claims = _claims(("spacecraft_power", "orbit_lifetime"))
    claims["claims"][0]["assertions"] = [
        {
            "assertion_id": "uncited",
            "evidence": {"step_id": "spacecraft-power", "json_pointer": "/status"},
            "operator": "exists",
            "scope": "retained_evidence",
        }
    ]
    sources = _write_sources(tmp_path / "sources", ("spacecraft_power", "orbit_lifetime"))
    with pytest.raises(StudyLifecycleError, match="must reference a step cited by the claim"):
        build_study_bundle(request, plan, claims, sources, tmp_path / "bundle")


def test_contradictory_assertion_is_retained_as_failed(tmp_path: Path) -> None:
    request = _request(("spacecraft_power",))
    plan = _plan(("spacecraft_power",))
    claims = _claims(("spacecraft_power",))
    claims["claims"][0]["assertions"] = [
        {
            "assertion_id": "incorrect",
            "evidence": {"step_id": "spacecraft-power", "json_pointer": "/feasibility"},
            "operator": "equals",
            "expected": "infeasible",
            "scope": "retained_evidence",
        }
    ]
    sources = _write_sources(tmp_path / "sources", ("spacecraft_power",))
    artifacts = build_study_bundle(request, plan, claims, sources, tmp_path / "bundle")
    result = inspect_study_bundle(artifacts.output_dir)
    assert result["status"] == "verified"
    assert result["verification_scopes"]["assertions"] == "failed"
    assert result["assertion_status_counts"] == {"failed": 1}
    assert result["assertion_outcomes"][0]["assertions"][0]["status"] == "failed"


def test_missing_assertion_pointer_is_reported_without_breaking_bundle_integrity(tmp_path: Path) -> None:
    request = _request(("spacecraft_power",))
    plan = _plan(("spacecraft_power",))
    claims = _claims(("spacecraft_power",))
    claims["claims"][0]["assertions"] = [
        {
            "assertion_id": "missing-value",
            "evidence": {"step_id": "spacecraft-power", "json_pointer": "/not_retained"},
            "operator": "equals",
            "expected": "feasible",
            "scope": "retained_evidence",
        }
    ]
    sources = _write_sources(tmp_path / "sources", ("spacecraft_power",))
    result = inspect_study_bundle(
        build_study_bundle(request, plan, claims, sources, tmp_path / "bundle").output_dir
    )
    assert result["status"] == "verified"
    assert result["assertion_status_counts"] == {"missing": 1}
