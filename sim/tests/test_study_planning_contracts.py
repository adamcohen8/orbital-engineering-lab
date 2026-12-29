from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from sim.study_planning import (
    StudyContractError,
    bind_study_plan,
    bind_study_request,
    build_capability_manifest,
    build_plan_review,
    contract_schema,
    discovery_capability_catalog,
    preflight_study_plan,
    validate_document,
    verify_bound_plan,
)
from sim.study_planning.cli import _load_object
from sim.study_planning.cli import main as planning_main
from sim.study_planning.config_validation import validate_config_path
from sim.study_planning.contracts import (
    STUDY_COMPLAINT_RESOLUTION_SCHEMA_ID,
    canonical_sha256,
    require_valid_document,
)

FIXTURES = Path(__file__).parent / "fixtures" / "study_planning"
ROOT = Path(__file__).resolve().parents[2]


def _load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def _bind_plan(request: dict, proposal: dict) -> dict:
    manifest = build_capability_manifest(discovery_capability_catalog())
    return bind_study_plan(
        proposal,
        request_id=request["request_id"],
        request_sha256=request["request_sha256"],
        capability_manifest_sha256=manifest["manifest_sha256"],
        planner_version=manifest["planner_version"],
    )


def _valid_result() -> dict:
    scenario_path = ROOT / "configs" / "automation_smoke.yaml"
    receipt, normalized = validate_config_path(
        "scenario_main", scenario_path, workspace_root=ROOT, content=scenario_path.read_bytes()
    )
    assert normalized is not None
    return preflight_study_plan(
        _load("passive_request.json"),
        _load("passive_plan.json"),
        catalog=discovery_capability_catalog(),
        normalized_configs={"scenario_main": normalized},
        config_receipts=[receipt],
    )


def test_capability_catalog_reuses_validated_static_registry_without_sharing_serialized_data() -> None:
    first = discovery_capability_catalog()
    second = discovery_capability_catalog()

    assert first is not second
    serialized = first.to_list()
    serialized[0]["title"] = "caller mutation"
    assert second.to_list()[0]["title"] != "caller mutation"

    first.scope = "caller mutation"
    first._by_id.clear()
    assert second.scope == "public_agent_discovery"
    assert second.get("oel.review.query.v1") is not None
    assert deepcopy(second).available_ids() == second.available_ids()

    capability = second.require("oel.review.query.v1")
    with pytest.raises(AttributeError):
        capability.title = "caller mutation"
    with pytest.raises(AttributeError):
        capability.input_kinds = ()
    schema = capability.parameter_schema
    schema["properties"]["injected"] = {"type": "string"}
    assert "injected" not in capability.parameter_schema["properties"]
    assert second.available_ids()


def test_request_plan_and_review_are_content_bound_and_not_authorized() -> None:
    request = bind_study_request(_load("passive_request.json"))
    plan = _bind_plan(request, _load("passive_plan.json"))

    assert verify_bound_plan(plan).valid
    assert plan["request_sha256"] == request["request_sha256"]
    assert len(plan["capability_manifest_sha256"]) == 64
    modified = deepcopy(plan)
    modified["question_answered"] = "A different material question"
    assert not verify_bound_plan(modified).valid

    with pytest.raises(StudyContractError, match="study_planning_result"):
        build_plan_review(plan)

    result = _valid_result()
    review = build_plan_review(result)
    assert review["plan_sha256"] == result["plan_sha256"]
    assert review["request_sha256"] == result["request"]["request_sha256"]
    assert review["capability_manifest_sha256"] == result["capability_manifest_sha256"]
    assert review["operations"] == result["plan"]["operations"]
    assert review["acceptance_criteria"] == result["plan"]["acceptance_criteria"]
    assert review["claims"] == result["plan"]["claims"]
    assert review["resource_accounting"] == result["resource_accounting"]
    assert review["commercial_status"]["oel_execution_amount"] == 0
    assert review["user_review_required"] is True
    assert review["execution_authorized"] is False
    assert review["agent_may_authorize"] is False


def test_plan_review_rejects_request_edited_after_preflight(tmp_path: Path, capsys) -> None:
    result = _valid_result()
    result["request"]["question"] += " This was edited after preflight."
    result_path = tmp_path / "stored-result.json"
    result_path.write_text(json.dumps(result), encoding="utf-8")

    with pytest.raises(StudyContractError, match=r"request\.request_sha256.*canonical request content"):
        build_plan_review(result)

    assert planning_main(["plan-review", "--planning-result", str(result_path)]) == 2
    assert "canonical request content" in json.loads(capsys.readouterr().err)["error"]


def test_boolean_policy_constants_are_not_numeric_flags() -> None:
    plan = _load("passive_plan.json")
    plan["operations"][1]["parameters"]["approval_required"] = 1
    result = preflight_study_plan(_load("passive_request.json"), plan, catalog=discovery_capability_catalog())
    assert "capability.parameters_invalid" in {item["code"] for item in result["findings"]}

    result = _valid_result()
    result["commercial_status"]["payment_authorized"] = 0
    with pytest.raises(StudyContractError, match="payment_authorized"):
        build_plan_review(result)

    result = _valid_result()
    result["commercial_status"]["oel_execution_amount"] = False
    with pytest.raises(StudyContractError, match="oel_execution_amount"):
        build_plan_review(result)


def test_closed_contract_rejects_unknown_fields_and_dependency_cycles() -> None:
    request = bind_study_request(_load("passive_request.json"))
    plan = _load("passive_plan.json")
    plan["surprise"] = True
    with pytest.raises(StudyContractError, match="not an allowed field"):
        _bind_plan(request, plan)

    cyclic = _load("passive_plan.json")
    cyclic["operations"][0]["depends_on"] = ["execute"]
    with pytest.raises(StudyContractError, match="acyclic"):
        _bind_plan(request, cyclic)


def test_malformed_resource_envelope_returns_a_contract_error() -> None:
    request = bind_study_request(_load("passive_request.json"))
    malformed = _load("passive_plan.json")
    malformed["resource_envelope"] = None
    with pytest.raises(StudyContractError, match="resource_envelope"):
        _bind_plan(request, malformed)


def test_planning_cli_rejects_symlinked_json_documents(tmp_path: Path) -> None:
    target = tmp_path / "request.json"
    target.write_text(json.dumps(_load("passive_request.json")), encoding="utf-8")
    alias = tmp_path / "alias.json"
    alias.symlink_to(target)

    with pytest.raises(ValueError, match="Could not safely read planning document"):
        _load_object(alias)


def test_manifest_digest_binds_access_policy_and_executor_bindings() -> None:
    manifest = build_capability_manifest(discovery_capability_catalog())
    assert manifest["manifest_sha256"] == canonical_sha256(
        {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    )
    capabilities = {item["capability_id"]: item for item in manifest["capabilities"]}
    assert capabilities["oel.scenario.execute.v1"]["executor_binding"] == {
        "status": "bound",
        "executor_contract_ids": ["oel.run_scenario.v1"],
        "adapter_id": "oel.study.adapter.public_scenario_execute.v1",
    }
    assert capabilities["oel.pro.campaign.monte_carlo.v1"]["availability"] == "unavailable"

    tampered = deepcopy(manifest)
    tampered["access"]["pro_execution_tools_exposed"] = True
    issues = {(issue.path, issue.code) for issue in validate_document(tampered).issues}
    assert ("$.access.pro_execution_tools_exposed", "schema.invalid") in issues
    assert ("$.manifest_sha256", "identity.capability_manifest_digest_mismatch") in issues
    with pytest.raises(StudyContractError, match="manifest digest"):
        require_valid_document(tampered, expected_schema="oel.hosted_study_capability_manifest.v2")


def test_manifest_digest_check_does_not_traverse_malformed_capabilities() -> None:
    manifest = build_capability_manifest(discovery_capability_catalog())
    manifest["capabilities"] = None
    issues = {(issue.path, issue.code) for issue in validate_document(manifest).issues}
    assert ("$.capabilities", "schema.invalid") in issues
    assert ("$.manifest_sha256", "identity.capability_manifest_digest_mismatch") in issues


def test_required_request_input_requires_a_digest() -> None:
    request = _load("passive_request.json")
    request["inputs"][0]["content_sha256"] = None
    with pytest.raises(StudyContractError, match="required request input"):
        bind_study_request(request)


def test_config_constraint_paths_teach_and_enforce_json_pointer_syntax() -> None:
    schema = contract_schema("oel.hosted_study_plan.v2")
    path_schema = schema["properties"]["config_constraints"]["items"]["properties"]["path"]
    assert "RFC 6901 JSON Pointer" in path_schema["description"]
    assert path_schema["examples"] == ["/scenario_name", "/simulator/duration_s"]

    request = bind_study_request(_load("passive_request.json"))
    dotted = _load("passive_plan.json")
    dotted["config_constraints"][0]["path"] = "simulator.duration_s"
    with pytest.raises(StudyContractError, match="has an invalid format"):
        _bind_plan(request, dotted)

    escaped = _load("passive_plan.json")
    escaped["config_constraints"][0]["path"] = "/metadata/key~1with~1slashes/~0literal"
    assert _bind_plan(request, escaped)["config_constraints"][0][
        "path"
    ] == "/metadata/key~1with~1slashes/~0literal"


def test_confirmed_refund_resolution_must_refund_full_oel_charge() -> None:
    resolution = {
        "schema": STUDY_COMPLAINT_RESOLUTION_SCHEMA_ID,
        "resolution_id": "resolution:one",
        "study_complaint_id": "complaint:one",
        "disposition": "refund",
        "reason": "The completed run omitted promised evidence.",
        "charged_oel_amount_usd": 275,
        "refund_amount_usd": 99,
        "corrected_run_id": None,
    }
    with pytest.raises(StudyContractError, match="full charged OEL amount"):
        require_valid_document(resolution, expected_schema=STUDY_COMPLAINT_RESOLUTION_SCHEMA_ID)

    resolution["refund_amount_usd"] = 275
    assert require_valid_document(
        resolution, expected_schema=STUDY_COMPLAINT_RESOLUTION_SCHEMA_ID
    )["refund_amount_usd"] == 275
