from __future__ import annotations

import pytest

from sim.analysis.engineering_margins import (
    EngineeringMarginError,
    Requirement,
    evaluate_margin_matrix,
    evaluate_requirement,
    metric_availability,
)


def test_upper_limit_reports_positive_and_negative_margin() -> None:
    requirement = {
        "id": "thermal-limit",
        "metric": "peak_temp_k",
        "operator": "less_than_or_equal",
        "limit": 340.0,
        "units": "K",
    }
    passed = evaluate_requirement(requirement, {"peak_temp_k": 332.0})
    failed = evaluate_requirement(requirement, {"peak_temp_k": 342.0})
    assert passed["status"] == "passed"
    assert passed["margin"] == pytest.approx(8.0)
    assert failed["status"] == "violated"
    assert failed["margin"] == pytest.approx(-2.0)


def test_disabled_screen_metric_does_not_pass_from_zero_placeholder() -> None:
    requirement = {
        "id": "thermal-limit",
        "metric": "peak_temp_k",
        "operator": "less_than",
        "limit": 1200.0,
        "units": "K",
    }
    result = evaluate_requirement(requirement, {"peak_temp_k": 0.0}, candidate={"fidelity": "screen"})
    assert result["status"] == "not_evaluated"
    assert result["availability"]["status"] == "disabled"


def test_explicit_availability_overrides_numeric_placeholder() -> None:
    evidence = {
        "peak_temp_k": 0.0,
        "metric_availability": {
            "peak_temp_k": {"status": "unavailable", "reason": "thermal_disabled"},
        },
    }
    state = metric_availability(evidence, "peak_temp_k")
    assert state == {"status": "unavailable", "reason": "thermal_disabled"}
    result = evaluate_requirement(
        {"id": "thermal", "metric": "peak_temp_k", "operator": "less_than", "limit": 1200, "units": "K"},
        evidence,
    )
    assert result["status"] == "not_evaluated"


def test_matrix_distinguishes_violation_and_missing_evidence() -> None:
    matrix = evaluate_margin_matrix(
        [
            {"id": "temp", "metric": "peak_temp_k", "operator": "less_than", "limit": 340, "units": "K"},
            {"id": "soc", "metric": "minimum_soc_fraction", "operator": "greater_than", "limit": 0.2, "units": "fraction"},
        ],
        {"peak_temp_k": 342.0},
    )
    assert matrix["status"] == "not_evaluated"
    assert matrix["status_counts"] == {"violated": 1, "not_evaluated": 1}


def test_requirement_can_bind_a_retained_step_and_pointer() -> None:
    result = evaluate_requirement(
        {
            "id": "temp",
            "metric": "peak_temp_k",
            "operator": "less_than",
            "limit": 340,
            "units": "K",
            "evidence": {"step_id": "thermal", "json_pointer": "/summary/peak_temp_k"},
        },
        {"thermal": {"summary": {"peak_temp_k": 338.0}}},
    )
    assert result["status"] == "passed"
    assert result["observed"] == pytest.approx(338.0)


def test_full_evidence_packet_resolves_summary_and_sibling_availability() -> None:
    evidence = {
        "summary": {"peak_temp_k": 338.0},
        "metric_availability": {"peak_temp_k": {"status": "available", "units": "K"}},
    }
    assert metric_availability(evidence, "peak_temp_k") == {"status": "evaluated", "value": 338.0}


def test_requirement_rejects_ambiguous_or_unknown_input() -> None:
    with pytest.raises(EngineeringMarginError):
        Requirement.from_mapping({"id": "bad id", "metric": "x", "operator": "less_than", "limit": 1, "units": "K"})
    with pytest.raises(EngineeringMarginError):
        Requirement.from_mapping({"id": "bad", "metric": "x", "operator": "less_than", "limit": 1, "units": ""})
    with pytest.raises(EngineeringMarginError):
        Requirement.from_mapping({"id": "bad", "metric": "x", "operator": "less_than", "limit": 1, "units": "made-up"})


def test_matrix_rejects_empty_and_duplicate_requirement_ids() -> None:
    with pytest.raises(EngineeringMarginError, match="must not be empty"):
        evaluate_margin_matrix([], {})
    requirement = {"id": "same", "metric": "x", "operator": "less_than", "limit": 1, "units": "K"}
    with pytest.raises(EngineeringMarginError, match="unique"):
        evaluate_margin_matrix([requirement, dict(requirement)], {"x": 0.0})


@pytest.mark.parametrize(
    ("availability", "reason"),
    [
        ([], "must_be_object"),
        ({"peak_temp_k": {"status": "unknown"}}, "unknown availability"),
        ({"peak_temp_k": {"extra": 1}}, "unknown_availability_fields"),
        ({"peak_temp_k": {"status": "available", "units": ""}}, "availability_units_invalid"),
        ({"peak_temp_k": None}, "availability declaration"),
    ],
)
def test_invalid_explicit_metric_availability_is_reported(availability, reason) -> None:
    state = metric_availability({"peak_temp_k": 0.0, "metric_availability": availability}, "peak_temp_k")
    assert state["status"] == "invalid"
    assert reason in state["reason"]


def test_no_unit_or_pointer_substitution():
    req = {"id": "peak", "metric": "peak_temp_k", "operator": "less_than", "limit": 340, "units": "kg"}
    assert evaluate_requirement(req, {"peak_temp_k": 327})["status"] == "unsupported"
    req.update(units="K", evidence={"step_id": "t", "json_pointer": "/fuel_kg"})
    with pytest.raises(EngineeringMarginError, match="pointer"):
        evaluate_requirement(req, {"t": {"peak_temp_k": 410, "fuel_kg": 1}})


def test_unavailable_cannot_be_overridden_and_flux_is_a_separate_diagnostic():
    req = {"id": "peak", "metric": "peak_temp_k", "operator": "less_than", "limit": 340, "units": "K"}
    outcome = evaluate_requirement(req, {"peak_temp_k": 0}, candidate={"fidelity": "screen"},
                                   availability={"peak_temp_k": "evaluated"})
    assert outcome["status"] == "not_evaluated"
    assert metric_availability({"peak_flux_w_m2": 11}, "peak_flux_w_m2",
                               candidate={"fidelity": "screen"})["value"] == 11


@pytest.mark.parametrize(
    "evidence",
    [
        {"summary": {"peak_temp_k": 0.0}, "resources": {"fidelity": "screen"}},
        {"summary": {"peak_temp_k": 0.0}, "config": {"thermal": False}},
        {"summary": {"peak_temp_k": 0.0, "status": "screen"}},
    ],
)
def test_legacy_screen_packets_do_not_treat_zero_temperature_as_measured(evidence) -> None:
    state = metric_availability(evidence, "peak_temp_k")
    assert state["status"] == "disabled"
    assert state["reason"] == "thermal_model_not_integrated"


def test_nested_comparison_metric_can_use_case_level_availability() -> None:
    evidence = {
        "metric_availability": {"peak_temp_k": {"status": "evaluated", "units": "K"}},
        "case_results": [
            {
                "summary": {"peak_temp_k": 0.0},
                "metric_availability": {
                    "peak_temp_k": {"status": "disabled", "reason": "thermal_disabled"},
                },
            },
        ],
    }
    state = metric_availability(evidence, "case_results.0.summary.peak_temp_k")
    assert state["status"] == "disabled"
    assert state["reason"] == "thermal_disabled"


def test_provenance_is_retained_but_invalid_identity_is_rejected() -> None:
    digest = "a" * 64
    evidence = {
        "peak_temp_k": 338.0,
        "metric_availability": {
            "peak_temp_k": {
                "status": "evaluated",
                "units": "K",
                "component": "thermal",
                "time_s": 12.5,
                "input_semantic_sha256": digest,
                "result_semantic_sha256": digest,
            },
        },
    }
    result = evaluate_requirement(
        {"id": "thermal", "metric": "peak_temp_k", "operator": "less_than", "limit": 340, "units": "K"},
        evidence,
    )
    assert result["status"] == "passed"
    assert result["provenance"]["component"] == "thermal"
    assert result["provenance"]["time_s"] == pytest.approx(12.5)
    assert result["provenance"]["input_semantic_sha256"] == digest
    packet_result = evaluate_requirement(
        {"id": "packet", "metric": "peak_temp_k", "operator": "less_than", "limit": 340, "units": "K"},
        {"peak_temp_k": 338.0, "input_semantic_sha256": digest, "result_semantic_sha256": digest},
    )
    assert packet_result["provenance"]["input_semantic_sha256"] == digest
    invalid = metric_availability(
        {"peak_temp_k": 338.0, "metric_availability": {"peak_temp_k": {"input_semantic_sha256": "bad"}}},
        "peak_temp_k",
    )
    assert invalid["status"] == "invalid"


def test_requirement_rejects_declared_units_that_contradict_metric_units() -> None:
    result = evaluate_requirement(
        {"id": "distance", "metric": "distance_km", "operator": "less_than", "limit": 2, "units": "km"},
        {
            "distance_km": 1.0,
            "metric_availability": {"distance_km": {"status": "evaluated", "units": "m"}},
        },
    )
    assert result["status"] == "unsupported"
    assert result["reason"] == "units_incompatible"


def test_contradicted_summary_is_an_error_not_a_margin() -> None:
    matrix = evaluate_margin_matrix(
        [{"id": "thermal", "metric": "peak_temp_k", "operator": "less_than", "limit": 340, "units": "K"}],
        {"status": "inconclusive", "feasible": True, "peak_temp_k": 330.0},
    )
    assert matrix["status"] == "error"
    assert matrix["status_counts"] == {"error": 1}
    assert matrix["summary_consistency"]["status"] == "contradicted"


@pytest.mark.parametrize(
    ("metric", "rate_unit"),
    [
        ("required_slew_rate_deg_s", "deg/s"),
        ("maximum_slew_rate_rad_s", "rad/s"),
        ("mass_flow_kg_s", "kg/s"),
    ],
)
def test_rate_limits_are_distinct_from_elapsed_seconds(metric, rate_unit) -> None:
    requirement = {"id": "rate", "metric": metric, "operator": "less_than", "limit": 2, "units": "s"}
    evidence = {metric: 1.0}
    invalid = evaluate_requirement(requirement, evidence)
    assert invalid["status"] == "unsupported"
    assert invalid["reason"] == "units_incompatible"
    valid = evaluate_requirement({**requirement, "units": rate_unit}, evidence)
    assert valid["status"] == "passed"
    assert valid["margin_units"] == rate_unit


@pytest.mark.parametrize(
    ("metric", "summary"),
    [
        ("peak_temp_k", {"config": {"thermal": False}, "peak_temp_k": 0}),
        ("cases.0.peak_temp_k", {"cases": [{"fidelity": "screen", "peak_temp_k": 0}]}),
    ],
)
def test_summary_alias_follows_thermal_configuration_at_resolved_path(metric, summary):
    req = {"id": "temp", "metric": metric, "operator": "less_than", "limit": 340, "units": "K"}
    evidence = {"summary": summary}
    result = evaluate_requirement(req, evidence)
    assert result["status"] == "not_evaluated"
    assert result["reason"] == "thermal_model_not_integrated"
    assert "margin" not in result
    assert result["availability"] == metric_availability(evidence, f"summary.{metric}")
    # A directly resolved measurement still takes priority over the summary alias.
    if metric == "peak_temp_k":
        assert evaluate_requirement(req, {**evidence, metric: 330})["status"] == "passed"


def test_availability_restricts_the_bound_measurement_without_reselecting_it():
    req = {
        "id": "distance", "metric": "distance_km", "operator": "less_than", "limit": 2, "units": "km",
        "evidence": {"step_id": "run", "json_pointer": "/cases/0/distance_km"},
    }
    case = {"distance_km": 1, "metric_availability": {"distance_km": "evaluated"}}
    evidence = {"run": {"cases": [case]}}
    result = evaluate_requirement(req, evidence, availability={"distance_km": "evaluated"})
    assert result["status"] == "passed"
    assert result["observed"] == 1
    disabled = evaluate_requirement(req, evidence, availability={"distance_km": "disabled"})
    assert disabled["status"] == "not_evaluated"
    assert "margin" not in disabled


def test_caller_availability_units_cannot_override_metric_units():
    req = {"id": "distance", "metric": "distance_km", "operator": "less_than", "limit": 2, "units": "km"}
    result = evaluate_requirement(
        req, {"distance_km": 1}, availability={"distance_km": {"status": "evaluated", "units": "m"}},
    )
    assert result["status"] == "unsupported"
    assert result["reason"] == "units_incompatible"
    assert "margin" not in result


@pytest.mark.parametrize("use_wrapper", [True, False])
@pytest.mark.parametrize(
    ("metric", "root_units", "expected"),
    [("distance", "km", "unsupported"), ("distance_km", "m", "passed")],
)
def test_pointer_does_not_borrow_units_or_provenance(metric, root_units, expected, use_wrapper):
    req = {
        "id": "distance", "metric": metric, "operator": "less_than", "limit": 2, "units": "km",
        "evidence": {"step_id": "run", "json_pointer": f"/cases/0/{metric}"},
    }
    metadata = {"units": root_units, "component": "unrelated"}
    run = {"cases": [{metric: 1}]}
    if use_wrapper:
        run[metric] = {"value": 45, **metadata}
    else:
        run[metric] = 45
        run["metric_availability"] = {f"/{metric}": metadata}
    result = evaluate_requirement(req, {"run": run}, availability={metric: "evaluated"})
    assert result["status"] == expected
    assert "provenance" not in result
    if expected == "unsupported":
        assert result["reason"] == "units_unknown"
        assert "margin" not in result
    else:
        assert result["observed"] == 1
