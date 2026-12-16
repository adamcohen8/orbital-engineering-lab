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

    expected_baseline_routes = {
        "scenario", "study_plan", "review", "comparison", "plot", "animation", "tasks",
        "report_evidence", "handoff", "maneuver_readiness", "public_fsw", "cr3bp_render",
        "study_evidence", "interchange", "orbit_determination", "scale",
        "trajectory_optimization", "fswdk", "spacecraft_twin",
    }
    assert expected_baseline_routes <= set(routes)
    assert routes["plot"]["tools"] == [
        "oel.plot_evidence.v1", "oel.plan_review_plot.v1", "oel.render_review_plot.v2",
    ]
    assert all(route["all_tools_registered_here"] for name, route in routes.items() if name != "study_plan")
    assert routes["study_plan"]["all_tools_registered_here"] is False
    assert "oel.inspect_od_json.v1" in routes["orbit_determination"]["tools"]
    assert "oel.diagnose_od_covariance.v1" in routes["orbit_determination"]["tools"]
    assert "oel.diagnose_od_covariance.v1" not in routes["od_productization"]["tools"]
    assert "oel.evaluate_rf_link_budget.v1" in routes["rf_engineering"]["tools"]
    assert "Create, screen, inspect, and refresh" in routes["scale"]["purpose"]
    assert routes["od_productization"]["purpose"] == "Emit bounded OD state products"
    assert all("constellation_optimization" not in tool_id for tool_id in routes["constellation_design"]["tools"])
    assert "oel.run_constellation_optimization.v1" in routes["constellation_optimization"]["tools"]
    routed = {tool for route in routes.values() for tool in route["tools"]}
    assert set(tool_ids) - {"oel.describe_capabilities.v1"} <= routed
    assert all(
        not tool_id.startswith("oel.pro.")
        for route in workflow_routes(tool_ids)["routes"]
        for tool_id in route["tools"]
    )

    # New public families are discovered from their active registry IDs.  A
    # future profile may omit one family, so this test does not freeze the
    # route catalog to a historical tool count.
    family_routes = {
        "trajectory_targeting": "trajectory_design",
        "precision_science": "planetary_models",
        "planetary_encounters": "planetary",
    }
    for route_id, marker in family_routes.items():
        if any(marker in tool_id for tool_id in tool_ids):
            assert route_id in routes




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


def test_new_study_and_trajectory_contracts_follow_their_owner_routes() -> None:
    routes = _route_map([
        "oel.study.validate_documents.v1",
        "oel.study.export_orbit_history.v1",
        "oel.study.build_orbit_bound_link.v1",
        "oel.trajectory_design.solve_to_file.v1",
    ])

    assert "oel.study.validate_documents.v1" in routes["study_products"]["tools"]
    assert "oel.study.export_orbit_history.v1" in routes["study_products"]["tools"]
    assert "oel.study.build_orbit_bound_link.v1" in routes["study_products"]["tools"]
    assert routes["trajectory_targeting"]["tools"] == ["oel.trajectory_design.solve_to_file.v1"]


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
    active_ids = {contract.tool_id for contract in contracts}
    for item in local["workflows"]:
        assert set(item["dedicated_mcp_tools"]) <= active_ids
        assert (Path(__file__).resolve().parents[2] / item["documentation"]).is_file()
    assert "sim.pro_" not in resource.text
    assert "agents/pro" not in resource.text
    assert "/Users/" not in resource.text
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
        active_io = {contract.tool_id for contract in contracts if contract.tool_id.startswith("oel.io.")}
        assert active_io <= set(workflows["data_io"]["mcp_tools"])
    else:
        assert workflows["scale_catalog"]["mcp_tools"] == []
        assert workflows["scale_catalog"]["interfaces"] == ["python -m sim.scale"]


def test_tracking_and_slr_discovery_stays_split_by_workflow() -> None:
    contracts = public_contracts_for_profile("public_local")
    workflows = _analysis_workflow_map("public_local", contracts)
    tracking = set(workflows["local_tracking_od"]["mcp_tools"])
    slr = set(workflows["local_slr_od"]["mcp_tools"])
    tdm_tracking = set(workflows["tracking_data_orbit_determination"]["mcp_tools"])
    aggregate = set(workflows["local_tracking_and_slr"]["mcp_tools"])

    assert tracking
    assert slr
    assert tdm_tracking
    assert all("slr" not in tool_id for tool_id in tracking)
    assert all("tracking_od" not in tool_id for tool_id in slr)
    assert not tracking & tdm_tracking
    assert "oel.run_tracking_od.v1" in tdm_tracking
    assert "oel.run_tdm_tracking_od.v1" in tdm_tracking
    assert "oel.run_tracking_od.v1" not in tracking
    assert "oel.run_tdm_tracking_od.v1" not in tracking
    assert "state-product" not in workflows["tracking_data_orbit_determination"]["evidence"]
    assert "state_estimate" in workflows["tracking_data_orbit_determination"]["mcp_scope"]
    assert aggregate == tracking | slr


def test_analysis_metadata_distinguishes_exact_partial_and_cli_only_surfaces() -> None:
    workflows = _analysis_workflow_map(
        "public_local", public_contracts_for_profile("public_local"),
    )

    constellation = workflows["constellation_optimization"]
    assert constellation["mcp_support"] == "partial"
    assert constellation["mcp_tools"] == [
        "oel.replay_constellation_optimization.v1",
        "oel.run_constellation_optimization.v1",
        "oel.validate_constellation_optimization.v1",
    ]
    assert "native imaging schema" in constellation["cli_fallback_reason"]

    imaging = workflows["imaging_constellation_design"]
    assert imaging["mcp_support"] == "partial"
    assert imaging["mcp_tools"] == [
        "oel.query_imaging_constellation.v1",
        "oel.replay_imaging_constellation.v1",
        "oel.run_imaging_constellation.v1",
        "oel.validate_imaging_constellation.v1",
    ]
    assert imaging["nearest_public_workflow"] == "constellation_optimization"
    assert imaging["nearest_public_workflow_exact"] is False
    assert "generated-orbit" in imaging["cli_fallback_reason"]
    assert not any("imaging_constellation" in tool_id for tool_id in workflows["collection_analysis"]["mcp_tools"])

    rf = workflows["rf_engineering"]
    assert rf["mcp_support"] == "partial"
    assert rf["mcp_tools"] == ["oel.evaluate_rf_link_budget.v1"]
    assert "one-way spacecraft-to-fixed-site" in rf["evidence"]
    assert rf["nearest_public_workflow"] == "access_chains"
    assert rf["nearest_public_workflow_exact"] is False
    assert "sim.pro_communications" in rf["cli_fallback_reason"]
    assert "No standalone RF replay contract" in rf["authoritative_replay"]

    scale = workflows["scale_catalog"]
    assert scale["mcp_support"] == "partial"
    assert "passive OGP propagation/screening" in scale["mcp_scope"]
    assert "oel.create_scale_catalog.v1" in scale["mcp_tools"]
    assert "oel.screen_scale_catalog.v1" in scale["mcp_tools"]
    assert "measurement fitting" in scale["cli_fallback_reason"]
    assert "recomputation" in scale["authoritative_replay"]

    productization = workflows["od_productization"]
    assert productization["mcp_support"] == "partial"
    assert productization["mcp_tools"] == [
        "oel.emit_relative_state_product.v1",
        "oel.emit_sequential_state_products.v1",
    ]
    assert productization["nearest_public_workflow"] == "local_tracking_od"
    assert productization["nearest_public_workflow_exact"] is False
    assert "sim.estimation" in productization["cli_fallback_reason"]


def test_discovery_corrects_cli_replay_and_binds_handoffs_to_profile() -> None:
    contracts = public_contracts_for_profile("public_local")
    resources = build_public_resource_catalog(profile="public_local", tool_contracts=contracts)
    workflows = _analysis_workflow_map("public_local", contracts)

    assert "No standalone replay subcommand" in workflows["trajectory_targeting"]["authoritative_replay"]
    assert "oel.replay_conjunction.v1" in workflows["conjunction_assessment"]["authoritative_replay"]
    handoff = json.loads(next(
        resource.text for resource in resources
        if resource.contract.uri == "oel://handoff/product-kinds/v1"
    ))
    state = next(item for item in handoff["product_kinds"] if item["product_kind"] == "oel.state_estimate")
    assert "oel.run_dynamics_od.v1" in state["producer_tools"]
    assert "oel.emit_sequential_state_products.v1" in state["producer_tools"]
    assert not any(
        token in producer
        for producer in state["producer_tools"]
        for token in ("run_tracking_od", "run_slr_od", "run_tdm_tracking_od", "run_ground_sensor_od", "run_ogp_od")
    )
    relative = next(item for item in handoff["product_kinds"] if item["product_kind"] == "oel.relative_state_estimate")
    assert relative["producer_tools"] == ["oel.emit_relative_state_product.v1"]
    assert set(state["producer_tools"]) <= {contract.tool_id for contract in contracts}

    restricted = public_contracts_for_profile("direct_frontier_restricted")
    restricted_resources = build_public_resource_catalog(
        profile="direct_frontier_restricted", tool_contracts=restricted,
    )
    restricted_handoff = json.loads(next(
        resource.text for resource in restricted_resources
        if resource.contract.uri == "oel://handoff/product-kinds/v1"
    ))
    assert all(not item["available_in_profile"] for item in restricted_handoff["product_kinds"])
