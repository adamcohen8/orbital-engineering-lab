from __future__ import annotations

import json
from pathlib import Path

import pytest

from sim.analysis.study_execution import (
    execute_study,
    preflight_study_execution,
    recompute_study_execution,
    verify_study_execution,
)
from sim.analysis.study_lifecycle import (
    CAPABILITY_CONTRACTS,
    STUDY_CLAIMS_SCHEMA,
    STUDY_PLAN_SCHEMA,
    STUDY_REQUEST_SCHEMA,
    StudyLifecycleError,
)


def _summary(target: float = 1.0) -> dict:
    return {
        "feasible": True,
        "status": "completed",
        "plane_change_deg": target,
        "plane_error_deg": 0.001,
        "fuel_kg": 20.0,
        "remaining_kg": 4.0,
        "delta_v_m_s": 200.0,
        "recovery_dv_m_s": 100.0,
        "coast_min_km": 499.9,
        "coast_max_km": 500.1,
        "peri_km": 95.0,
        "peak_flux_w_m2": 100000.0,
        "peak_temp_k": 1000.0,
        "duration_s": 1000.0,
    }


def _document(*, comparison: bool = False) -> dict:
    capabilities = ["aero_pass", "aero_comparison"] if comparison else ["aero_pass"]
    study_id = "aero-study-test"
    request = {
        "schema_version": STUDY_REQUEST_SCHEMA,
        "study_id": study_id,
        "title": "Bounded atmospheric pass",
        "question": "Does the declared case satisfy its constraints?",
        "capabilities": capabilities,
        "assumptions": ["Synthetic deterministic test input."],
        "clarifications": [],
        "context": {"epoch": "0", "time_system": "UTC", "frame": "ECI", "units": "SI and km"},
        "fidelity": {"level": "screen", "description": "Bounded screen test."},
        "acceptance_criteria": [
            {"criterion_id": f"criterion-{item.replace('_', '-')}", "description": "Evidence is complete."}
            for item in capabilities
        ],
    }
    steps = [
        {
            "step_id": "aero-pass",
            "capability": "aero_pass",
            "analysis_interface": CAPABILITY_CONTRACTS["aero_pass"]["analysis_interface"],
            "expected_evidence_schema": CAPABILITY_CONTRACTS["aero_pass"]["evidence_schema"],
            "depends_on": [],
            "acceptance_criterion_ids": ["criterion-aero-pass"],
        }
    ]
    inputs = {
        "aero-pass": {
            "problem": {"config": {"mode": "direct", "fidelity": "screen", "mass_kg": 350.0, "target_deg": 1.0}}
        }
    }
    if comparison:
        steps.append(
            {
                "step_id": "aero-comparison",
                "capability": "aero_comparison",
                "analysis_interface": CAPABILITY_CONTRACTS["aero_comparison"]["analysis_interface"],
                "expected_evidence_schema": CAPABILITY_CONTRACTS["aero_comparison"]["evidence_schema"],
                "depends_on": ["aero-pass"],
                "acceptance_criterion_ids": ["criterion-aero-comparison"],
            }
        )
        inputs["aero-comparison"] = {
            "problem": {
                "cases": [
                    {"case_id": "direct-a", "config": {"mode": "direct", "fidelity": "screen", "mass_kg": 350.0, "target_deg": 1.0}},
                    {"case_id": "direct-b", "config": {"mode": "direct", "fidelity": "screen", "mass_kg": 350.0, "target_deg": 1.0, "entry_dv_m_s": 116.0}},
                ]
            }
        }
    claims = {
        "schema_version": STUDY_CLAIMS_SCHEMA,
        "study_id": study_id,
        "plan_sha256": "auto",
        "claims": [
            {
                "claim_id": f"claim-{item.replace('_', '-')}",
                "statement": "The retained evidence is complete.",
                "validation_level": "VC-1",
                "criterion_ids": [f"criterion-{item.replace('_', '-') }"],
                "evidence": [{"step_id": item.replace("_", "-"), "json_pointer": "/status"}],
            }
            for item in capabilities
        ],
        "non_claims": ["This test does not establish flight readiness."],
    }
    return {
        "schema_version": "oel.local_study_execution.v1",
        "request": request,
        "plan": {"schema_version": STUDY_PLAN_SCHEMA, "study_id": study_id, "request_sha256": "auto", "resource_profile": "laptop-safe", "steps": steps},
        "claims": claims,
        "inputs": inputs,
    }


def test_aero_pass_executes_and_recomputes() -> None:
    document = _document()
    report = preflight_study_execution(document)
    assert report["order"] == ["aero-pass"]
    import tempfile

    root = Path(tempfile.mkdtemp())
    first = root / "first"
    second = root / "second"
    execute_study(document, first, expected_sha256=report["execution_sha256"])
    assert verify_study_execution(first)["status"] == "verified"
    result = recompute_study_execution(first, second, expected_sha256=report["execution_sha256"])
    assert result["comparison"]["status"] == "equivalent"


def test_aero_comparison_binds_upstream_result_digest() -> None:
    document = _document(comparison=True)
    report = preflight_study_execution(document)
    import tempfile

    root = Path(tempfile.mkdtemp()) / "comparison"
    execute_study(document, root, expected_sha256=report["execution_sha256"])
    evidence = json.loads((root / "study/evidence/aero-comparison.json").read_text())
    upstream = json.loads((root / "study/evidence/aero-pass.json").read_text())
    assert evidence["source_product_sha256s"] == [upstream["result_semantic_sha256"]]
    assert verify_study_execution(root)["status"] == "verified"


def test_aero_comparison_rejects_unmatched_baseline_inputs() -> None:
    document = _document(comparison=True)
    document["inputs"]["aero-comparison"]["problem"]["cases"][1]["config"]["target_deg"] = 2.0
    try:
        preflight_study_execution(document)
    except StudyLifecycleError as exc:
        assert "target_deg" in str(exc)
    else:
        raise AssertionError("mismatched comparison baseline was accepted")


def test_aero_comparison_retains_feasible_alternative_without_false_savings(monkeypatch, tmp_path) -> None:
    import sim.analysis.aero_mission as aero_mission
    from sim.analysis.study_execution import _aero_comparison
    from sim.analysis.study_lifecycle import _validate_aero_comparison_evidence

    baseline = {"mode": "direct", "fidelity": "full", "mass_kg": 350.0, "target_deg": 1.0}
    alternative = {"mode": "aero", "fidelity": "full", "mass_kg": 350.0, "target_deg": 1.0}

    def fake_run_case(config):
        feasible = config["mode"] == "aero"
        summary = _summary()
        summary["feasible"] = feasible
        summary["fuel_kg"] = 20.0 if feasible else 22.0
        return {"summary": summary, "samples": []}

    monkeypatch.setattr(aero_mission, "run_case", fake_run_case)
    adapter = _aero_comparison({"problem": {"cases": [
        {"case_id": "baseline", "config": baseline},
        {"case_id": "alternative", "config": alternative},
    ]}}, {})
    evidence = adapter.run(tmp_path, {})
    _validate_aero_comparison_evidence(evidence)
    assert evidence["status"] == "inconclusive"
    assert evidence["comparison"]["baseline_feasible"] is False
    assert evidence["comparison"]["best_case_id"] == "alternative"
    assert evidence["comparison"]["fuel_savings_kg"] is None
    assert evidence["comparison"]["disposition"] == "baseline_infeasible_alternative_found"


def test_aero_comparison_rejects_unsupported_objective() -> None:
    from sim.analysis.study_execution import _aero_comparison

    with pytest.raises(StudyLifecycleError, match="only fuel_kg minimize"):
        _aero_comparison({"problem": {"objective": {"quantity": "peak_temp_k", "sense": "minimize"}, "cases": [
            {"case_id": "a", "config": {"mode": "direct", "fidelity": "screen", "mass_kg": 350.0, "target_deg": 1.0}},
            {"case_id": "b", "config": {"mode": "aero", "fidelity": "screen", "mass_kg": 350.0, "target_deg": 1.0}},
        ]}}, {})


def test_aero_pass_marks_screen_temperature_as_not_evaluated(monkeypatch, tmp_path) -> None:
    import sim.analysis.aero_mission as aero_mission
    from sim.analysis.study_execution import _aero_pass
    from sim.analysis.study_lifecycle import _validate_aero_pass_evidence

    summary = _summary()
    summary["peak_temp_k"] = 0.0
    monkeypatch.setattr(aero_mission, "run_case", lambda config: {"summary": summary, "samples": []})
    adapter = _aero_pass({"problem": {"config": {"mode": "aero", "fidelity": "screen", "mass_kg": 350.0, "target_deg": 1.0}}}, {})
    evidence = adapter.run(tmp_path, {})
    _validate_aero_pass_evidence(evidence)
    assert evidence["metric_availability"]["peak_temp_k"]["status"] == "not_evaluated"


def test_aero_comparison_baseline_only_has_no_numeric_savings(monkeypatch, tmp_path) -> None:
    import sim.analysis.aero_mission as aero_mission
    from sim.analysis.study_execution import _aero_comparison
    from sim.analysis.study_lifecycle import _validate_aero_comparison_evidence

    def fake_run_case(config):
        summary = _summary()
        summary["feasible"] = config["mode"] == "direct"
        summary["fuel_kg"] = 20.0 if summary["feasible"] else 0.0
        return {"summary": summary, "samples": []}

    monkeypatch.setattr(aero_mission, "run_case", fake_run_case)
    config = {"fidelity": "full", "mass_kg": 350.0, "target_deg": 1.0}
    adapter = _aero_comparison({"problem": {"cases": [
        {"case_id": "baseline", "config": {**config, "mode": "direct"}},
        {"case_id": "alternative", "config": {**config, "mode": "aero"}},
    ]}}, {})
    evidence = adapter.run(tmp_path, {})
    _validate_aero_comparison_evidence(evidence)
    comparison = evidence["comparison"]
    assert comparison["eligible_case_count"] == 1
    assert comparison["best_case_id"] == "baseline"
    assert comparison["fuel_savings_kg"] is None
    assert comparison["disposition"] == "baseline_only_eligible"


def test_aero_comparison_equal_eligible_pair_reports_real_zero(monkeypatch, tmp_path) -> None:
    import sim.analysis.aero_mission as aero_mission
    from sim.analysis.study_execution import _aero_comparison
    from sim.analysis.study_lifecycle import _validate_aero_comparison_evidence

    monkeypatch.setattr(aero_mission, "run_case", lambda config: {"summary": _summary(), "samples": []})
    config = {"fidelity": "full", "mass_kg": 350.0, "target_deg": 1.0}
    adapter = _aero_comparison({"problem": {"cases": [
        {"case_id": "baseline", "config": {**config, "mode": "direct"}},
        {"case_id": "equal", "config": {**config, "mode": "aero"}},
    ]}}, {})
    evidence = adapter.run(tmp_path, {})
    _validate_aero_comparison_evidence(evidence)
    assert evidence["comparison"]["eligible_case_count"] == 2
    assert evidence["comparison"]["fuel_savings_kg"] == 0.0


@pytest.mark.parametrize("field", ["heat_limit_k", "initial_speed_error_m_s", "vehicle"])
def test_aero_comparison_rejects_unmatched_physical_assumption(field: str) -> None:
    from sim.analysis.study_execution import _aero_comparison

    base = {"mode": "direct", "fidelity": "full", "mass_kg": 350.0, "target_deg": 1.0}
    other = {**base, "mode": "aero"}
    if field == "vehicle":
        from sim.analysis.aero_mission import validate_case

        other[field] = dict(validate_case(base)["vehicle"])
        other[field]["dry_mass_kg"] += 1.0
    elif field == "initial_speed_error_m_s":
        other[field] = 1.0
    else:
        other[field] = 1200.0
    with pytest.raises(StudyLifecycleError, match=field):
        _aero_comparison({"problem": {"cases": [
            {"case_id": "baseline", "config": base},
            {"case_id": "variant", "config": other},
        ]}}, {})


def test_aero_comparison_rejects_upstream_result_identity_mismatch(monkeypatch, tmp_path) -> None:
    import sim.analysis.aero_mission as aero_mission
    from sim.analysis.study_execution import _aero_comparison, _Step

    monkeypatch.setattr(aero_mission, "run_case", lambda config: {"summary": _summary(), "samples": []})
    config = {"mode": "direct", "fidelity": "full", "mass_kg": 350.0, "target_deg": 1.0}
    parent = _Step(aero_mission.validate_case(config), lambda *_: {}, {})
    adapter = _aero_comparison({"problem": {"cases": [
        {"case_id": "baseline", "config": config},
        {"case_id": "variant", "config": {**config, "mode": "aero"}},
    ]}}, {"upstream": parent})
    evidence = adapter.run(tmp_path, {})
    evidence["case_results"][0]["result_semantic_sha256"] = "0" * 64
    with pytest.raises(StudyLifecycleError, match="result does not match"):
        adapter.bind_result(evidence, {"upstream": {
            "problem_sha256": evidence["case_results"][0]["config_sha256"],
            "result_semantic_sha256": "1" * 64,
        }})


def test_real_screen_assertion_on_unavailable_temperature_is_not_evaluated(tmp_path) -> None:
    document = _document()
    document["claims"]["claims"][0]["assertions"] = [{
        "assertion_id": "screen-temperature",
        "description": "A screen run cannot establish a thermal ceiling.",
        "evidence": {"step_id": "aero-pass", "json_pointer": "/summary/peak_temp_k"},
        "operator": "less_than_or_equal",
        "expected": 2000.0,
        "units": "K",
    }]
    report = preflight_study_execution(document)
    root = tmp_path / "screen"
    result = execute_study(document, root, expected_sha256=report["execution_sha256"])
    assert result["study"]["assertion_status_counts"] == {"not_evaluated": 1}
    assert verify_study_execution(root)["status"] == "verified"
