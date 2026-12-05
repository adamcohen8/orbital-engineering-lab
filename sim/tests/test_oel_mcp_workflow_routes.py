from __future__ import annotations

import json
from pathlib import Path

import pytest

from integrations.oel_mcp.agent_guidance import workflow_routes
from integrations.oel_mcp.public_registry import public_contracts_for_profile
from integrations.oel_mcp.resources import MAX_RESOURCE_BYTES, build_public_resource_catalog


def _route_map(tool_ids: list[str] | tuple[str, ...]) -> dict[str, dict]:
    return {route["route_id"]: route for route in workflow_routes(tool_ids)["routes"]}


def test_public_workflow_routes_cover_registered_public_workflows() -> None:
    tool_ids = tuple(contract.tool_id for contract in public_contracts_for_profile("public_local"))
    routes = _route_map(tool_ids)

    assert set(routes) == {
        "scenario", "study_plan", "review", "comparison", "plot", "animation", "tasks",
        "report_evidence", "handoff", "maneuver_readiness", "public_fsw", "cr3bp_render",
        "study_evidence", "interchange", "orbit_determination", "scale",
        "trajectory_optimization", "fswdk", "spacecraft_twin",
    }
    assert routes["plot"]["tools"] == [
        "oel.plot_evidence.v1", "oel.plan_review_plot.v1", "oel.render_review_plot.v2",
    ]
    assert all(route["all_tools_registered_here"] for name, route in routes.items() if name != "study_plan")
    assert routes["study_plan"]["all_tools_registered_here"] is False
    assert "oel.inspect_od_json.v1" in routes["orbit_determination"]["tools"]
    routed = {tool for route in routes.values() for tool in route["tools"]}
    assert set(tool_ids) - {"oel.describe_capabilities.v1"} <= routed
    assert all(
        not tool_id.startswith("oel.pro.")
        for route in workflow_routes(tool_ids)["routes"]
        for tool_id in route["tools"]
    )




def test_new_cr3bp_and_od_routes_follow_active_ids() -> None:
    routes = _route_map([
        "oel.plan_cr3bp_render.v1",
        "oel.render_cr3bp.v1",
        "oel.run_ground_sensor_od.v1",
        "oel.run_relative_od.v1",
    ])

    assert routes["cr3bp_render"]["tools"] == [
        "oel.plan_cr3bp_render.v1", "oel.render_cr3bp.v1",
    ]
    assert routes["cr3bp_render"]["all_tools_registered_here"] is True
    assert routes["orbit_determination"]["tools"] == [
        "oel.run_ground_sensor_od.v1", "oel.run_relative_od.v1",
    ]


def test_partial_new_route_reports_missing_pair_without_advertising_pro_tools() -> None:
    routes = _route_map(["oel.plan_cr3bp_render.v1"])

    assert routes["cr3bp_render"]["all_tools_registered_here"] is False
    assert routes["cr3bp_render"]["missing_tools"] == ["oel.render_cr3bp.v1"]
    assert "orbit_determination" not in routes
    assert workflow_routes(["oel.plan_cr3bp_render.v1"])["study_planner"]["registered_here"] is False


@pytest.mark.parametrize("profile", ["public_local", "direct_frontier_restricted"])
def test_local_workflow_discovery_does_not_advertise_unregistered_tools_or_authorize_effects(profile: str) -> None:
    contracts = public_contracts_for_profile(profile)
    resources = build_public_resource_catalog(profile=profile, tool_contracts=contracts)
    resource = next(item for item in resources if item.contract.uri == "oel://agent/workflows/v1")
    payload = json.loads(resource.text)
    local = payload["local_workflows"]

    assert resource.size <= MAX_RESOURCE_BYTES
    assert local["host_authorization_required"] is True
    assert local["discovery_authorizes_effects"] is False
    assert {item["workflow_id"] for item in local["workflows"]} == {
        "modular_data_io", "full_state_innovation_recovery",
    }
    for item in local["workflows"]:
        assert item["dedicated_mcp_tools"] == []
        assert (Path(__file__).resolve().parents[2] / item["documentation"]).is_file()
    assert "sim.pro_" not in resource.text
    assert "agents/pro" not in resource.text
    assert "/Users/" not in resource.text
    active_ids = {contract.tool_id for contract in contracts}
    for route in payload["routes"]:
        assert set(route["tools"]) - set(route["missing_tools"]) <= active_ids


def _analysis_workflow_map(profile, contracts):
    resources = build_public_resource_catalog(profile=profile, tool_contracts=contracts)
    resource = next(item for item in resources if item.contract.uri == "oel://analysis/workflows/v1")
    return {item["workflow_id"]: item for item in json.loads(resource.text)["workflows"]}


@pytest.mark.parametrize("profile", ["public_local", "direct_frontier_restricted"])
def test_analysis_workflow_tools_follow_the_active_public_registry(profile: str) -> None:
    contracts = public_contracts_for_profile(profile)
    workflows = _analysis_workflow_map(profile, contracts)
    advertised = {tool_id for item in workflows.values() for tool_id in item["mcp_tools"]}
    assert advertised <= {contract.tool_id for contract in contracts}
    if profile == "public_local":
        assert workflows["scale_catalog"]["mcp_tools"][0] == "oel.inspect_scale_catalog.v1"
    else:
        assert workflows["scale_catalog"]["mcp_tools"] == []
        assert workflows["scale_catalog"]["interfaces"] == ["python -m sim.scale"]
