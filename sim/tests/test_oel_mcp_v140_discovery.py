from __future__ import annotations

import json
from pathlib import Path

from integrations.oel_mcp.agent_guidance import workflow_routes
from integrations.oel_mcp.public_handlers import PublicOELMCPHandlers
from integrations.oel_mcp.public_registry import public_contracts_for_profile
from integrations.oel_mcp.resources import build_public_resource_catalog
from sim.analysis.study_lifecycle import build_study_bundle
from sim.tests.test_oel_mcp_orbital_analysis import PUBLIC_HANDLING, _build
from sim.tests.test_study_lifecycle import _claims, _plan, _request, _write_sources


def _analysis_workflows() -> dict[str, dict]:
    contracts = public_contracts_for_profile("public_local")
    resources = build_public_resource_catalog(profile="public_local", tool_contracts=contracts)
    resource = next(item for item in resources if item.contract.uri == "oel://analysis/workflows/v1")
    return {item["workflow_id"]: item for item in json.loads(resource.text)["workflows"]}


def test_v140_engineering_workflows_are_discoverable_and_bound_to_active_tools() -> None:
    workflows = _analysis_workflows()
    expected = {
        "coupled_spacecraft_resources",
        "engineering_requirements",
        "numerical_convergence",
        "vehicle_definitions",
        "thermal_visualization",
    }
    assert expected <= set(workflows)

    active = {contract.tool_id for contract in public_contracts_for_profile("public_local")}
    for workflow_id in expected:
        workflow = workflows[workflow_id]
        assert workflow["product_boundary"] == "public"
        assert workflow["mcp_tools"]
        assert set(workflow["mcp_tools"]) <= active
        assert workflow["authoritative_replay"]
        assert workflow["mcp_scope"]
        assert workflow["cli_fallback_reason"]
    assert workflows["vehicle_definitions"]["interfaces"] == [
        "scenario YAML",
        "sim.analysis.vehicle_definition",
        "sim.aero.tables",
        "sim.spacecraft_resources",
    ]
    assert workflows["numerical_convergence"]["interfaces"][:2] == [
        "python -m sim.study convergence",
        "python -m sim.convergence",
    ]


def test_v140_plot_route_is_read_only_until_render_approval() -> None:
    active = tuple(contract.tool_id for contract in public_contracts_for_profile("public_local"))
    routes = {route["route_id"]: route for route in workflow_routes(active)["routes"]}
    route = routes["engineering_confidence"]
    assert route["tools"] == [
        "oel.inspect_study.v1",
        "oel.replay_study.v1",
        "oel.compare_studies.v1",
        "oel.query_review.v1",
        "oel.plan_review_plot.v1",
        "oel.render_review_plot.v2",
    ]
    assert route["all_tools_registered_here"] is True


def test_v140_discovery_stays_truthful_when_new_inspection_tools_are_absent() -> None:
    payload = workflow_routes(("oel.describe_capabilities.v1", "oel.query_review.v1"))
    routes = {route["route_id"]: route for route in payload["routes"]}
    # The route is useful even for a reduced host, but it advertises only the
    # exact registered subset and never invents a plotting or study tool.
    route = routes["engineering_confidence"]
    assert route["tools"] == ["oel.query_review.v1"]
    assert route["missing_tools"] == []
    assert route["all_tools_registered_here"] is True


def test_study_inspection_and_identity_replay_retain_assertion_verification_fields(tmp_path: Path) -> None:
    artifacts = _build(tmp_path / "study")
    handlers = PublicOELMCPHandlers(read_roots=(Path.cwd(), tmp_path), write_roots=(tmp_path,))

    inspected = handlers.inspect_study(bundle_dir=artifacts.output_dir, handling=PUBLIC_HANDLING)
    replayed = handlers.replay_study(bundle_dir=artifacts.output_dir, handling=PUBLIC_HANDLING)
    compared = handlers.compare_studies(
        left_bundle_dir=artifacts.output_dir,
        right_bundle_dir=artifacts.output_dir,
        handling=PUBLIC_HANDLING,
    )

    assert inspected["status"] == replayed["status"] == "completed"
    for envelope in (inspected, replayed):
        result = envelope["result"]
        assert result["status"] == "verified"
        assert result["assertion_count"] == 0
        assert result["assertion_status_counts"] == {}
        assert result["assertion_outcomes"] == []
        assert result["verification_scopes"]["integrity"] == "verified"
    assert replayed["result"]["replay_status"] == "identity_verified"
    assert compared["status"] == "completed"
    assert compared["result"]["same_bundle"] is True


def test_mcp_study_inspection_retains_a_nonempty_assertion_outcome(tmp_path: Path) -> None:
    capabilities = ("trajectory_targeting",)
    sources = _write_sources(tmp_path / "sources", capabilities)
    claims = _claims(capabilities)
    claims["claims"][0]["assertions"] = [
        {
            "assertion_id": "converged",
            "evidence": {"step_id": "trajectory-targeting", "json_pointer": "/converged"},
            "operator": "is_true",
            "scope": "retained_evidence",
        }
    ]
    artifacts = build_study_bundle(
        _request(capabilities), _plan(capabilities), claims, sources, tmp_path / "bundle"
    )
    handlers = PublicOELMCPHandlers(read_roots=(Path.cwd(), tmp_path), write_roots=(tmp_path,))

    inspected = handlers.inspect_study(bundle_dir=artifacts.output_dir, handling=PUBLIC_HANDLING)
    replayed = handlers.replay_study(bundle_dir=artifacts.output_dir, handling=PUBLIC_HANDLING)

    for envelope in (inspected, replayed):
        result = envelope["result"]
        assert result["assertion_count"] == 1
        assert result["assertion_status_counts"] == {"passed": 1}
        assert result["verification_scopes"]["assertions"] == "passed"
        assert result["assertion_outcomes"][0]["assertions"][0]["status"] == "passed"
