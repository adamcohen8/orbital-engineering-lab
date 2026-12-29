from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from importlib.resources import files
from typing import Any, Iterable

from integrations.oel_mcp.agent_guidance import BOOTSTRAP_URI, WORKFLOWS_URI, workflow_routes
from integrations.oel_mcp.contracts import DEPLOYMENT_PROFILES, ToolContract
from sim.installation.resources import agent_bootstrap_text

RESOURCE_SCHEMA_VERSION = 1
MAX_RESOURCE_BYTES = 500_000
# Keep the v1 tool-schema resource inline for existing MCP hosts while allowing
# the additive public tool surface to grow within one documented static bound.
# Other published resources retain the tighter 500 kB cap.
MAX_TOOL_CATALOG_BYTES = 1_000_000
PUBLIC_RESOURCE_URIS = (
    "oel://capabilities/tools/v1",
    "oel://review/saved-queries/v1",
    "oel://agent/tasks/v1",
    "oel://docs/operator-guide/v1",
    "oel://handoff/product-kinds/v1",
    "oel://review/plot-recipes/v1",
    "oel://review/animation-recipes/v1",
    "oel://analysis/workflows/v1",
    BOOTSTRAP_URI,
    WORKFLOWS_URI,
)


def _public_saved_query_names() -> frozenset[str]:
    """Return the public registry names while preserving the legacy export."""
    from sim.review.queries import list_saved_review_queries

    return frozenset(query.name for query in list_saved_review_queries())


PUBLIC_SAVED_QUERY_NAMES = _public_saved_query_names()


@dataclass(frozen=True)
class ResourceContract:
    uri: str
    name: str
    title: str
    description: str
    mime_type: str
    source: str
    maturity: str = "supported"


def _utf8_size(text: str) -> int:
    # Listing the catalog only needs byte counts. Plain ASCII text uses one
    # byte per character, so avoid encoding the entire tool schema on each list.
    if type(text) is str and text.isascii():
        return len(text)
    return len(text.encode("utf-8"))


@dataclass(frozen=True)
class PublishedResource:
    contract: ResourceContract
    text: str

    @property
    def size(self) -> int:
        return _utf8_size(self.text)


PUBLIC_RESOURCE_CONTRACTS = (
    # Preserve existing resource ordering; append new resources below.
    ResourceContract(
        uri=PUBLIC_RESOURCE_URIS[0],
        name="oel-public-tool-schemas-v1",
        title="OEL public MCP tool schemas",
        description="Versioned schemas and effect annotations for the public OEL MCP tool registry.",
        mime_type="application/json",
        source="integrations.oel_mcp.public_registry",
    ),
    ResourceContract(
        uri=PUBLIC_RESOURCE_URIS[1],
        name="oel-public-saved-review-queries-v1",
        title="OEL public saved review queries",
        description="Bounded metadata for supported public read-only review queries.",
        mime_type="application/json",
        source="sim.review.queries",
    ),
    ResourceContract(
        uri=PUBLIC_RESOURCE_URIS[2],
        name="oel-public-agent-tasks-v1",
        title="OEL public agent task definitions",
        description="Public agent task definitions suitable for deterministic OEL workflow routing.",
        mime_type="application/json",
        source="sim.agent_task.recipes",
    ),
    ResourceContract(
        uri=PUBLIC_RESOURCE_URIS[3],
        name="oel-mcp-operator-guide-v1",
        title="OEL MCP operator guide",
        description="Packaged guidance for the supported local stdio MCP surface.",
        mime_type="text/markdown",
        source="integrations.oel_mcp.resource_data/operator-guide.md",
    ),
    ResourceContract(
        uri=PUBLIC_RESOURCE_URIS[4],
        name="oel-handoff-product-kinds-v1",
        title="OEL handoff product kinds",
        description="Public-safe routing metadata for typed OEL products and supported MCP next actions.",
        mime_type="application/json",
        source="sim.handoff",
    ),
    ResourceContract(
        uri=PUBLIC_RESOURCE_URIS[5],
        name="oel-public-review-plot-recipes-v1",
        title="OEL review plot recipes",
        description="Supported plot recipes, required evidence, renderers, and natural-language routing triggers.",
        mime_type="application/json",
        source="sim.review.plot_recipes",
    ),
    ResourceContract(
        uri=PUBLIC_RESOURCE_URIS[6],
        name="oel-public-review-animation-recipes-v1",
        title="OEL review animation recipes",
        description="Supported animation recipes, evidence requirements, renderers, and quality policy.",
        mime_type="application/json",
        source="sim.review.animation_recipes",
    ),
    ResourceContract(
        uri=PUBLIC_RESOURCE_URIS[7],
        name="oel-public-analysis-workflows-v1",
        title="OEL public orbital-analysis workflows",
        description="Versioned routing contracts for standalone public orbital-analysis problems, evidence, replay, and MCP support.",
        mime_type="application/json",
        source="docs/agent-capability-routing.md; sim.analysis",

    ),
    ResourceContract(
        uri=BOOTSTRAP_URI, name="oel-agent-bootstrap-v1", title="Start here: operating OEL",
        description="Shared agent operating procedure, planning routes, evidence and recovery rules.",
        mime_type="text/markdown", source="sim.installation/data/agent-bootstrap.md",
    ),
    ResourceContract(
        uri=WORKFLOWS_URI, name="oel-agent-workflows-v1", title="OEL agent workflow routes",
        description="Compact workflow routes and separate prototype planner, matched to the active tool registry.",
        mime_type="application/json", source="integrations.oel_mcp.agent_guidance",
    ),
)


def build_public_resource_catalog(
    *,
    profile: str,
    tool_contracts: Iterable[ToolContract],
) -> tuple[PublishedResource, ...]:
    if profile not in DEPLOYMENT_PROFILES:
        raise ValueError("Unknown OEL MCP deployment profile.")
    contracts = tuple(tool_contracts)
    # The main local server marks its contracts ``mcp`` while the separate
    # public study-planning server marks its contracts ``public``.  Both are
    # safe public MCP surfaces; private/pro registries are passed through
    # neither server and therefore remain excluded by the handler contract
    # set itself.  Filtering to only ``mcp`` made the study server advertise
    # tools through ``tools/list`` while publishing an empty tool-schema
    # resource.
    public_tools = tuple(contract for contract in contracts if contract.install_profile in {"mcp", "public"})
    active_tools = frozenset(contract.tool_id for contract in contracts)
    loaders = {
        PUBLIC_RESOURCE_URIS[0]: lambda: json.dumps(
            _tool_schema_payload(profile, public_tools), ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        ) + "\n",
        PUBLIC_RESOURCE_URIS[1]: lambda: _json_text(_saved_query_payload()),
        PUBLIC_RESOURCE_URIS[2]: lambda: _json_text(_agent_task_payload()),
        PUBLIC_RESOURCE_URIS[3]: _operator_guide_text,
        PUBLIC_RESOURCE_URIS[4]: lambda: _json_text(_handoff_product_payload(active_tools)),
        PUBLIC_RESOURCE_URIS[5]: lambda: _json_text(_plot_recipe_payload()),
        PUBLIC_RESOURCE_URIS[6]: lambda: _json_text(_animation_recipe_payload()),
        PUBLIC_RESOURCE_URIS[7]: lambda: _json_text(_analysis_workflow_payload(active_tools)),
        BOOTSTRAP_URI: agent_bootstrap_text,
        WORKFLOWS_URI: lambda: _json_text(workflow_routes(contract.tool_id for contract in contracts)),
    }
    published: list[PublishedResource] = []
    for contract in PUBLIC_RESOURCE_CONTRACTS:
        text = loaders[contract.uri]()
        size = _utf8_size(text)
        limit = MAX_TOOL_CATALOG_BYTES if contract.uri == PUBLIC_RESOURCE_URIS[0] else MAX_RESOURCE_BYTES
        if size > limit:
            raise ValueError(f"Packaged MCP resource exceeds the {limit}-byte limit: {contract.uri}")
        published.append(PublishedResource(contract=contract, text=text))
    return tuple(published)


def public_resource_map(resources: Iterable[PublishedResource]) -> dict[str, PublishedResource]:
    return {resource.contract.uri: resource for resource in resources}


def _tool_schema_payload(profile: str, contracts: tuple[ToolContract, ...]) -> dict[str, Any]:
    return {
        "schema_version": RESOURCE_SCHEMA_VERSION,
        "resource_uri": PUBLIC_RESOURCE_URIS[0],
        "deployment_profile": profile,
        "source": "integrations.oel_mcp.public_registry",
        "tools": [contract.mcp_definition() for contract in contracts],
        "non_claims": [
            "Resource discovery is not execution authority.",
            "Only the listed deployment registry is available through this resource.",
        ],
    }


def _saved_query_payload() -> dict[str, Any]:
    from sim.review.queries import list_saved_review_queries

    queries = [
        {
            "name": query.name,
            "description": query.description,
            "sql": query.sql,
            "source_tables": list(query.source_tables),
            "maturity": query.maturity,
            "allow_empty": query.allow_empty,
        }
        for query in list_saved_review_queries()
    ]
    return {
        "schema_version": RESOURCE_SCHEMA_VERSION,
        "resource_uri": PUBLIC_RESOURCE_URIS[1],
        "source": "sim.review.queries",
        "queries": queries,
        "query_count": len(queries),
        "rules": {
            "read_only_prefixes": ["SELECT", "WITH"],
            "units_are_never_inferred": True,
            "review_database_mutation_allowed": False,
        },
    }


def _agent_task_payload() -> dict[str, Any]:
    from sim.agent_task.recipes import is_public_mcp_recipe, list_recipes

    recipes = [asdict(recipe) for recipe in list_recipes() if is_public_mcp_recipe(recipe)]
    return {
        "schema_version": RESOURCE_SCHEMA_VERSION,
        "resource_uri": PUBLIC_RESOURCE_URIS[2],
        "source": "sim.agent_task.recipes",
        "tasks": recipes,
        "task_count": len(recipes),
        "non_claims": [
            "Task resources describe documented workflows; reading them does not run a task.",
            "Examples and recipes do not replace scenario validation or deterministic OEL evidence.",
        ],
    }


def _operator_guide_text() -> str:
    resource = files("integrations.oel_mcp").joinpath("resource_data/operator-guide.md")
    return resource.read_text(encoding="utf-8")


def _handoff_product_payload(active_tools: frozenset[str]) -> dict[str, Any]:
    """Describe only handoff producers and consumers active in this profile."""

    def available(tool_ids: tuple[str, ...]) -> list[str]:
        return [tool_id for tool_id in tool_ids if tool_id in active_tools]

    state_producers = available((
        "oel.run_dynamics_od.v1",
        "oel.emit_sequential_state_products.v1",
        "oel.pro.run_dynamics_od.v1",
    ))

    def product(kind: str, producers: tuple[str, ...], consumers: tuple[str, ...]) -> dict[str, Any]:
        producer_tools = available(producers)
        next_actions = available(consumers)
        return {
            "product_kind": kind,
            "producer_tools": producer_tools,
            "next_actions": next_actions,
            "available_in_profile": bool(producer_tools or next_actions),
        }

    return {
        "schema_version": RESOURCE_SCHEMA_VERSION,
        "resource_uri": PUBLIC_RESOURCE_URIS[4],
        "source": "sim.handoff",
        "product_kinds": [
            product(
                "oel.state_estimate",
                tuple(state_producers),
                ("oel.inspect_handoff.v1", "oel.materialize_onp_handoff.v1"),
            ),
            product(
                "oel.relative_state_estimate",
                ("oel.emit_relative_state_product.v1", "oel.pro.emit_relative_state_product.v1"),
                ("oel.inspect_handoff.v1",),
            ),
            product(
                "oel.completed_run_state",
                ("oel.export_run_product.v1",),
                ("oel.inspect_handoff.v1", "oel.materialize_onp_handoff.v1"),
            ),
            product(
                "oel.completed_run_snapshot",
                ("oel.export_run_product.v1",),
                ("oel.inspect_handoff.v1", "oel.materialize_onp_handoff.v1"),
            ),
            product(
                "oel.maneuver_detection",
                ("oel.export_run_product.v1",),
                ("oel.inspect_handoff.v1",),
            ),
            product(
                "oel.scenario_patch",
                ("oel.emit_scenario_overlay.v1",),
                ("oel.inspect_handoff.v1", "oel.materialize_scenario_patch.v1"),
            ),
            product(
                "oel.satellite_checkpoint",
                (
                    "oel.export_satellite_checkpoint.v1", "oel.pro.export_satellite_checkpoint.v1",
                    "oel.io.object_export.v1",
                ),
                (
                    "oel.inspect_handoff.v1", "oel.materialize_satellite_checkpoint.v1",
                    "oel.io.object_materialize_continuation.v1",
                ),
            ),
            product(
                "oel.ogp_mean_element_product",
                ("oel.pro.run_ogp_od.v1", "oel.io.object_export.v1"),
                ("oel.inspect_handoff.v1", "oel.materialize_ogp_handoff.v1"),
            ),
        ],
        "rules": {
            "materialization_executes": False,
            "generated_scenarios_execution_authorized": False,
            "inspect_before_consume": True,
        },
    }


def _plot_recipe_payload() -> dict[str, Any]:
    from sim.review.plot_recipes import PLOT_RECIPE_SCHEMA_VERSION, list_review_plot_recipes

    recipes = [recipe.to_dict() for recipe in list_review_plot_recipes() if recipe.maturity == "supported"]
    return {
        "schema_version": PLOT_RECIPE_SCHEMA_VERSION,
        "resource_uri": PUBLIC_RESOURCE_URIS[5],
        "source": "sim.review.plot_recipes",
        "recipes": recipes,
        "recipe_count": len(recipes),
        "routing": {
            "oel_review_evidence_plotter_is_authoritative": True,
            "prefer_recipe_before_custom_spec": True,
            "custom_spec_tool": "oel.render_review_plot.v2",
            "visual_inspection_required": True,
        },
        "non_claims": [
            "A plot visualizes recorded review evidence; it does not validate physics accuracy.",
            "Missing review columns are not reconstructed or approximated by the plotting layer.",
        ],
    }


def _animation_recipe_payload() -> dict[str, Any]:
    from sim.plotting.animation_quality import (
        ATMOSPHERIC_PASS_ANIMATION_QUALITY,
        STRICT_AGENT_ANIMATION_QUALITY,
    )
    from sim.review.animation_recipes import ANIMATION_RECIPE_SCHEMA_VERSION, list_review_animation_recipes

    recipes = [recipe.to_dict() for recipe in list_review_animation_recipes() if recipe.maturity == "supported"]
    return {
        "schema_version": ANIMATION_RECIPE_SCHEMA_VERSION,
        "resource_uri": PUBLIC_RESOURCE_URIS[6],
        "source": "sim.review.animation_recipes",
        "recipes": recipes,
        "recipe_count": len(recipes),
        "quality_policies": [
            {
                "policy_id": STRICT_AGENT_ANIMATION_QUALITY.policy_id,
                "policy_version": STRICT_AGENT_ANIMATION_QUALITY.version,
                "max_frames": STRICT_AGENT_ANIMATION_QUALITY.max_frames,
                "max_duration_s": STRICT_AGENT_ANIMATION_QUALITY.max_duration_s,
            },
            {
                "policy_id": ATMOSPHERIC_PASS_ANIMATION_QUALITY.policy_id,
                "policy_version": ATMOSPHERIC_PASS_ANIMATION_QUALITY.version,
                "max_frames": ATMOSPHERIC_PASS_ANIMATION_QUALITY.max_frames,
                "max_duration_s": ATMOSPHERIC_PASS_ANIMATION_QUALITY.max_duration_s,
            },
        ],
        "quality_policy": {
            "policy_id": STRICT_AGENT_ANIMATION_QUALITY.policy_id,
            "policy_version": STRICT_AGENT_ANIMATION_QUALITY.version,
            "max_frames": STRICT_AGENT_ANIMATION_QUALITY.max_frames,
            "max_duration_s": STRICT_AGENT_ANIMATION_QUALITY.max_duration_s,
            "contact_sheet_required": True,
            "visual_inspection_required": True,
        },
        "contact_sheet_required": True,
        "visual_inspection_required": True,
        "routing": {
            "prefer_supported_recipe": True,
            "plan_tool": "oel.plan_review_animation.v1",
            "render_tool": "oel.render_review_animation.v1",
        },
        "non_claims": [
            "An animation visualizes recorded review evidence; it does not validate physics accuracy.",
            "Automated frame and encoding checks do not replace inspection of the movie and contact sheet.",
        ],
    }


def _analysis_workflow_payload(active_tools: frozenset[str]) -> dict[str, Any]:
    workflows = [
        {
            "workflow_id": "ccsds_interchange",
            "product_boundary": "public",
            "interfaces": ["python -m sim.ccsds", "sim.ccsds"],
            "evidence": "typed inspection or conversion receipt",
            "authoritative_replay": "reparse or reconvert from the retained source",
            "mcp_tools": ["oel.inspect_ccsds.v1"],
        },
        {
            "workflow_id": "frame_time_conversion",
            "product_boundary": "public",
            "interfaces": ["python -m sim.frame_time", "sim.frame_time"],
            "evidence": "epoch, EOP, or frame-transform receipt",
            "authoritative_replay": "repeat the content-bound conversion with the retained EOP source",
            "mcp_tools": ["oel.convert_frame_time.v1"],
        },
        {
            "workflow_id": "trajectory_targeting",
            "product_boundary": "public",
            "interfaces": [
                "python -m sim.trajectory_design solve",
                "python -m sim.trajectory_design propagate",
                "sim.trajectory_design",
            ],
            "evidence": "oel.trajectory_targeting_evidence.v1",
            "authoritative_replay": (
                "Repeat python -m sim.trajectory_design solve or propagate with the identical problem "
                "and compare the retained evidence. No standalone replay subcommand is published."
            ),
            "mcp_tools": [],
        },
        {
            "workflow_id": "constellation_design",
            "product_boundary": "public",
            "interfaces": ["python -m sim.constellation_design solve", "sim.constellation_design"],
            "evidence": "oel.constellation_design_evidence.v1",
            "authoritative_replay": "python -m sim.constellation_design replay",
            "mcp_scope": (
                "Exact-candidate evaluation only; this MCP route does not generate the finite design grid, "
                "Pareto search, or imaging-specific design search exposed by the optimization workflow."
            ),
            "mcp_tools": [],
        },
        {
            "workflow_id": "imaging_constellation_design",
            "product_boundary": "public",
            "interfaces": ["python -m sim.pro_constellation_optimization"],
            "evidence": "oel.imaging_constellation_optimization.v1 native imaging-design evidence",
            "authoritative_replay": (
                "Use python -m sim.pro_constellation_optimization replay over the retained imaging packet "
                "and compare the content-bound receipt."
            ),
            "mcp_scope": (
                "The native imaging schema, generated-orbit/refinement operations, and imaging-specific "
                "evidence are CLI/Python surfaces; fixed-catalog retained-product search is exposed only "
                "through the active imaging MCP subset."
            ),
            "nearest_public_workflow": "constellation_optimization",
            "nearest_public_workflow_exact": False,
            "cli_fallback_reason": (
                "Use python -m sim.pro_constellation_optimization for generated-orbit designs, refinement, "
                "path-referenced templates, resume, or native imaging operations outside the fixed-catalog "
                "MCP subset."
            ),
            "mcp_tools": [],
        },
        {
            "workflow_id": "conjunction_assessment",
            "product_boundary": "public",
            "interfaces": ["python -m sim.conjunction assess", "sim.conjunction"],
            "evidence": "oel.conjunction_assessment_evidence.v1",
            "authoritative_replay": (
                "Repeat python -m sim.conjunction assess with the identical problem and compare the "
                "retained evidence. No standalone replay subcommand is published."
            ),
            "mcp_tools": [],
        },
        {
            "workflow_id": "collection_analysis",
            "product_boundary": "public",
            "interfaces": ["python -m sim.collection", "sim.collection"],
            "evidence": "typed collection opportunity or capacity evidence",
            "authoritative_replay": "workflow-specific replay over retained typed inputs",
            "mcp_scope": (
                "MCP routes bounded collection and imaging post-processing; it does not replace imaging "
                "constellation design search."
            ),
            "mcp_tools": [],
        },
        {
            "workflow_id": "access_chains",
            "product_boundary": "public",
            "interfaces": ["oel review access-chains", "sim.analysis.access_chains"],
            "evidence": "content-bound same-epoch access-chain windows and outage comparisons",
            "authoritative_replay": "Repeat the access-chain analysis over the retained run evidence and compare the receipt.",
            "mcp_tools": [],
        },
        {
            "workflow_id": "tracking_data_orbit_determination",
            "product_boundary": "public",
            "interfaces": ["python -m sim.tracking_od", "sim.tracking_od"],
            "evidence": "typed tracking/TDM fit, holdout, and replay evidence",
            "authoritative_replay": "workflow-specific replay over retained TDM and problem inputs",
            "mcp_scope": (
                "Evidence-only tracking/TDM fit and replay; these contracts do not promote an "
                "oel.state_estimate handoff product."
            ),
            "mcp_tools": [],
        },
        {
            "workflow_id": "mission_scheduling",
            "product_boundary": "public",
            "interfaces": ["python -m sim.mission_scheduling solve", "sim.mission_scheduling"],
            "evidence": "oel.mission_scheduling_evidence.v1",
            "authoritative_replay": "python -m sim.mission_scheduling replay",
            "mcp_tools": [],
        },
        {
            "workflow_id": "spacecraft_power",
            "product_boundary": "public",
            "interfaces": ["python -m sim.spacecraft_power analyze", "sim.spacecraft_power"],
            "evidence": "oel.spacecraft_power_evidence.v1",
            "authoritative_replay": "python -m sim.spacecraft_power replay",
            "mcp_tools": [],
        },
        {
            "workflow_id": "coupled_spacecraft_resources",
            "product_boundary": "public",
            "interfaces": [
                "python -m sim.study execute",
                "python -m sim.study verify-execution",
                "sim.analysis.scheduled_resources",
                "sim.spacecraft_resources",
            ],
            "evidence": (
                "Versioned scheduled-resource evidence with planned-versus-realized activity records, "
                "battery and thermal histories, margins, event diagnostics, and source digests."
            ),
            "authoritative_replay": (
                "Replay the retained study bundle and inspect its bound schedule, vehicle, trajectory, "
                "attitude, resource-state and evidence identities."
            ),
            "mcp_tools": [
                tool_id for tool_id in (
                    "oel.inspect_study.v1", "oel.replay_study.v1", "oel.compare_studies.v1",
                    "oel.query_review.v1", "oel.plan_review_plot.v1", "oel.render_review_plot.v2",
                ) if tool_id in active_tools
            ],
            "mcp_scope": (
                "MCP reads and plots retained evidence. Study execution, resource advancement, and "
                "schedule realization remain the documented local Python/CLI workflow."
            ),
            "cli_fallback_reason": (
                "Use the local study executor for fixed-plan schedule-to-resource assessment; no MCP "
                "tool authorizes a new resource execution."
            ),
        },
        {
            "workflow_id": "engineering_requirements",
            "product_boundary": "public",
            "interfaces": [
                "python -m sim.study verify-execution",
                "python -m sim.study margins",
                "sim.analysis.study_assertions",
                "sim.analysis.engineering_margins",
                "sim.study_requirements",
            ],
            "evidence": (
                "Content-bound requirement and metric records that distinguish evaluated, unavailable, "
                "unsupported, failed, and inconclusive evidence and retain signed margins."
            ),
            "authoritative_replay": (
                "Verify the saved study bundle, then re-evaluate its retained assertions and compare the "
                "normalized evidence record. Assertion verification does not rerun physics."
            ),
            "mcp_tools": [
                tool_id for tool_id in (
                    "oel.inspect_study.v1", "oel.replay_study.v1", "oel.compare_studies.v1",
                    "oel.query_review.v1", "oel.plan_review_plot.v1", "oel.render_review_plot.v2",
                ) if tool_id in active_tools
            ],
            "mcp_scope": (
                "MCP can inspect, query, compare, and plot requirement evidence. It does not promote "
                "a failed, missing, or unsupported metric to an engineering acceptance."
            ),
            "cli_fallback_reason": (
                "Use the local study and assertion APIs to author or verify requirement records; the "
                "MCP route is read-only except for approved evidence plots."
            ),
        },
        {
            "workflow_id": "numerical_convergence",
            "product_boundary": "public",
            "interfaces": [
                "python -m sim.study convergence",
                "python -m sim.convergence",
                "sim.analysis.convergence",
                "sim.execution.refinement",
                "sim.analysis.event_refinement",
            ],
            "evidence": (
                "Versioned refinement evidence with effective solver resolutions, event matches, metric "
                "differences, tolerance decisions, resource estimates, and incomplete-level diagnostics."
            ),
            "authoritative_replay": (
                "Re-run the declared refinement levels with the retained base inputs and compare the "
                "content-bound convergence packet."
            ),
            "mcp_tools": [
                tool_id for tool_id in (
                    "oel.inspect_study.v1", "oel.replay_study.v1", "oel.compare_studies.v1",
                    "oel.query_review.v1", "oel.plan_review_plot.v1", "oel.render_review_plot.v2",
                ) if tool_id in active_tools
            ],
            "mcp_scope": (
                "MCP inspects and plots retained refinement evidence. It does not start refinement work "
                "or interpret numerical stability as independent physical validation."
            ),
            "cli_fallback_reason": (
                "Use the documented local convergence command or Python owner to execute refinement, then "
                "use MCP study and review routes for bounded inspection."
            ),
        },
        {
            "workflow_id": "vehicle_definitions",
            "product_boundary": "public",
            "interfaces": [
                "scenario YAML",
                "sim.analysis.vehicle_definition",
                "sim.aero.tables",
                "sim.spacecraft_resources",
            ],
            "evidence": (
                "Resolved, versioned vehicle specifications with source digests, units, geometry, mass "
                "properties, aerodynamic and thermal mappings, and model applicability limits."
            ),
            "authoritative_replay": (
                "Resolve the same vehicle definition and compare its canonical digest before using it in "
                "a scenario or study."
            ),
            "mcp_tools": [
                tool_id for tool_id in (
                    "oel.inspect_study.v1", "oel.replay_study.v1", "oel.query_review.v1",
                    "oel.plan_review_plot.v1", "oel.render_review_plot.v2",
                ) if tool_id in active_tools
            ],
            "mcp_scope": (
                "MCP exposes retained vehicle-linked evidence and plots. Vehicle authoring, validation, "
                "and scenario execution remain local configuration workflows."
            ),
            "cli_fallback_reason": (
                "Use scenario validation and the versioned vehicle-definition API before execution; a "
                "plot or inspection response cannot validate an unbound vehicle input."
            ),
        },
        {
            "workflow_id": "thermal_visualization",
            "product_boundary": "public",
            "interfaces": [
                "oel.plot_evidence.v1",
                "oel.plan_review_plot.v1",
                "oel.render_review_plot.v2",
                "sim.review.plot_recipes",
            ],
            "evidence": (
                "Review-store plots for temperature, operating-limit events, heat-flow, energy balance, "
                "network topology, and bounded comparisons with source provenance."
            ),
            "authoritative_replay": (
                "Re-run the read-only plot query against the same review store and verify its content-bound "
                "plot plan before rendering."
            ),
            "mcp_tools": [
                tool_id for tool_id in (
                    "oel.plot_evidence.v1", "oel.plan_review_plot.v1", "oel.render_review_plot.v2",
                ) if tool_id in active_tools
            ],
            "mcp_scope": (
                "The OEL review plotting route is authoritative for plots derived from OEL review evidence. "
                "Plots do not reconstruct missing thermal state or validate model accuracy."
            ),
            "cli_fallback_reason": (
                "Use sim.review or the local review CLI when a plot recipe is unavailable, while preserving "
                "the same read-only query and visual-inspection contract."
            ),
        },
        {
            "workflow_id": "orbit_lifetime",
            "product_boundary": "public",
            "interfaces": ["python -m sim.orbit_lifetime analyze", "sim.orbit_lifetime"],
            "evidence": "oel.orbit_lifetime_evidence.v1",
            "authoritative_replay": "python -m sim.orbit_lifetime replay",
            "mcp_tools": [],
        },
        {
            "workflow_id": "planetary_encounters",
            "product_boundary": "public",
            "interfaces": ["python -m sim.pro_trajectory_optimization encounters", "sim.rocket.mars_ascent"],
            "evidence": "bounded planetary encounter, powered-ascent, and local handoff evidence",
            "authoritative_replay": "Replay the retained planetary problem with the matching source and native environment.",
            "mcp_tools": [],
        },
        {
            "workflow_id": "precision_science",
            "product_boundary": "public",
            "interfaces": [
                "sim.dynamics.planetary.preparation",
                "sim.api.sample_planetary_forces",
                "sim.review.observation_comparison",
                "sim.dynamics.orbit.lambert",
            ],
            "evidence": "bounded model metadata, force sample, observation-treatment comparison, or Lambert solution",
            "authoritative_replay": "Repeat the selected deterministic OEL operation with identical inputs.",
            "mcp_tools": [],
        },
        {
            "workflow_id": "data_io",
            "product_boundary": "public",
            "interfaces": ["oel io", "python -m sim.data_io"],
            "evidence": "bounded import, conversion, or completed-evidence export receipt",
            "authoritative_replay": "Repeat the selected conversion or export with the retained source and options.",
            "mcp_tools": [],
        },
        {
            "workflow_id": "run_lifecycle",
            "product_boundary": "public",
            "interfaces": ["oel runs start", "oel runs await", "oel runs inspect", "oel runs reconcile"],
            "evidence": "identity-bound durable run manifest and terminal lifecycle records",
            "authoritative_replay": "Inspect the accepted manifest and reconcile only a verified owner loss.",
            "mcp_tools": [],
        },
        {
            "workflow_id": "study_lifecycle",
            "product_boundary": "public",
            "interfaces": ["python -m sim.study", "sim.study"],
            "evidence": "content-bound study request, plan, run, evidence, claims, and receipt",
            "authoritative_replay": "identity and citation replay over retained completed evidence",
            "mcp_tools": ["oel.inspect_study.v1", "oel.replay_study.v1", "oel.compare_studies.v1"],
        },
        {
            "workflow_id": "source_schedule_power_study",
            "product_boundary": "public",
            "interfaces": [
                "python -m sim.study build-source-schedule-power",
                "python -m sim.study inspect-source-schedule-power",
            ],
            "evidence": "oel.source_schedule_power_study.v1 with retained collection/link, schedule, power, and study packets",
            "authoritative_replay": "python -m sim.study inspect-source-schedule-power",
            "mcp_tools": [],
        },
        {
            "workflow_id": "orbit_bound_source_study",
            "product_boundary": "public",
            "interfaces": [
                "python -m sim.study export-orbit-history",
                "python -m sim.collection <problem> --orbit-history-dir <orbit-history> --output <collection-product>",
                "python -m sim.study build-orbit-bound-link",
                "python -m sim.study build-orbit-bound-source-study",
                "python -m sim.study inspect-orbit-bound-source-study",
            ],
            "evidence": "oel.orbit_bound_source_study.v1 with one retained parent ECI history",
            "authoritative_replay": "python -m sim.study inspect-orbit-bound-source-study",
            "mcp_tools": [],
        },
        {
            "workflow_id": "od_productization",
            "product_boundary": "public",
            "interfaces": ["python -m sim.estimation --help", "sim.estimation"],
            "evidence": "typed state, covariance, relative-state, or sequential-product artifacts",
            "authoritative_replay": (
                "Re-run the selected sim.estimation productization or materialization command over the "
                "retained producer evidence; no single MCP contract covers these operations."
            ),
            "mcp_scope": (
                "The MCP OD routes fit and inspect selected evidence; state-product emission, covariance "
                "materialization, and relative/sequential product binding remain CLI/Python operations."
            ),
            "nearest_public_workflow": "local_tracking_od",
            "nearest_public_workflow_exact": False,
            "cli_fallback_reason": (
                "Use python -m sim.estimation for emit-sequential-state-products, emit-relative-state-product, "
                "and covariance or ONP materialization steps not represented by a dedicated MCP contract."
            ),
            "mcp_tools": [],
        },
        {
            "workflow_id": "rf_engineering",
            "product_boundary": "public",
            "interfaces": ["sim.pro_communications"],
            "evidence": "bounded one-way spacecraft-to-fixed-site RF link-budget and availability result",
            "authoritative_replay": (
                "Repeat the selected sim.pro_communications operation with identical inputs and retain its "
                "local result; no dedicated RF-engineering MCP contract is registered."
            ),
            "mcp_scope": (
                "No exact MCP route is published for RF engineering. Access-chain and directed-link tools "
                "provide geometry or free-space link evidence, not antenna/media engineering."
            ),
            "nearest_public_workflow": "access_chains",
            "nearest_public_workflow_exact": False,
            "cli_fallback_reason": (
                "Use the sim.pro_communications Python API for antenna, atmosphere/media, and link-budget "
                "operations; the nearest MCP access route is not an RF substitute."
            ),
            "mcp_tools": [],
        },
    ]
    for workflow_id, interfaces, evidence, replay, tools in (
        ("trajectory_optimization", ["python -m sim.pro_trajectory_optimization"],
         "bounded optimization result", "python -m sim.pro_trajectory_optimization replay",
         ["oel.validate_trajectory_optimization.v1", "oel.run_trajectory_optimization.v1",
          "oel.replay_trajectory_optimization.v1"]),
        ("constellation_optimization", ["python -m sim.pro_constellation_optimization"],
         "bounded design search with ranked candidates", "python -m sim.pro_constellation_optimization replay", []),
        ("scale_catalog", ["python -m sim.scale"],
         "local catalog, screening, and refresh artifacts",
         "Inspect retained catalog, screening, or refresh artifacts; repeat the matching operation with identical inputs for recomputation",
         ["oel.inspect_scale_catalog.v1", "oel.plan_scale_recompute.v1", "oel.inspect_scale_recompute_plan.v1",
          "oel.validate_scale_refresh.v1", "oel.run_scale_refresh_to_onp.v1", "oel.inspect_scale_refresh.v1"]),
        ("local_tracking_od", ["python -m sim.pro_tracking_od", "python -m sim.review.od diagnose-covariance"],
         "OD fit, holdout, and typed report/state-product evidence",
         "workflow-specific replay of retained observations and the matching producer",
         ["oel.inspect_od_json.v1", "oel.diagnose_od_covariance.v1", "oel.run_dynamics_od.v1", "oel.run_ground_sensor_od.v1", "oel.run_ogp_od.v1",
          "oel.run_sequential_od.v1", "oel.run_relative_od.v1"]),
        ("local_slr_od", ["python -m sim.pro_slr_od"],
         "bounded satellite-laser-ranging orbit-determination evidence",
         "python -m sim.pro_slr_od replay over the retained problem and observations", []),
        ("local_campaigns", ["oel-sim --config", "oel-sim --campaign"],
         "Monte Carlo, sensitivity, covariance, and config queue summaries", "repeat with the same inputs and seed", []),
        ("controller_bench", ["oel-sim --controller-bench", "python -m sim.controller_lab"],
         "bench summary, criteria, and review evidence", "rerun the same declared cases and variants", []),
    ):
        workflows.append({
            "workflow_id": workflow_id,
            "product_boundary": "public",
            "interfaces": interfaces,
            "evidence": evidence,
            "authoritative_replay": replay,
            "mcp_tools": tools,
        })

    # Preserve the pre-v1.3 aggregate name for hosts that cached it, while
    # making the two actual OEL workflows discoverable independently.  The
    # alias is explicitly marked so it cannot be mistaken for a separate SLR
    # implementation in the active MCP registry.
    workflows.append({
        "workflow_id": "local_tracking_and_slr",
        "legacy_alias_of": ["local_tracking_od", "local_slr_od"],
        "product_boundary": "public",
        "interfaces": ["python -m sim.pro_tracking_od", "python -m sim.pro_slr_od"],
        "evidence": "legacy aggregate for tracking and SLR evidence",
        "authoritative_replay": "Use the replay path of the selected tracking or SLR workflow.",
        "mcp_tools": [],
    })

    family_tokens = {
        "trajectory_targeting": ("trajectory_design", "trajectory_targeting"),
        "constellation_design": ("constellation_design",),
        "constellation_optimization": ("constellation_optimization",),
        "imaging_constellation_design": ("imaging_constellation",),
        "rf_engineering": ("rf_engineering", "rf_", "link_budget", "communications"),
        "conjunction_assessment": ("conjunction", "collision_probability"),
        "collection_analysis": (
            "imaging", "collection_analysis", "collection_opportunity", "collection_opportunit",
        ),
        "mission_scheduling": ("mission_scheduling",),
        "spacecraft_power": ("spacecraft_power",),
        "orbit_lifetime": ("orbit_lifetime",),
        "scale_catalog": (
            "scale_catalog", "scale_ingest", "scale_recompute", "scale_refresh",
            "scale_screen", "scale_measure", "scale_fit",
        ),
        "study_lifecycle": ("oel.study.build_bundle", "oel.study.validate_documents"),
        "source_schedule_power_study": ("oel.study.build_schedule_power", "oel.study.review_schedule_power"),
        "orbit_bound_source_study": (
            "oel.study.export_orbit_history", "oel.study.build_orbit_bound_link",
            "oel.study.build_schedule_power", "oel.study.review_schedule_power",
            "oel.assess_collection_opportunities",
        ),
        "local_campaigns": ("campaign", "sensitivity", "monte_carlo"),
        "controller_bench": ("controller_bench",),
        "planetary_encounters": (
            "planetary_encounter", "planetary_handoff", "mars_", "mars_ascent", "mars_insertion",
            "mars_climate", "encounter",
        ),
        "precision_science": (
            "planetary_models", "planetary_forces", "planetary_config", "planetary_apsis",
            "observation_treatments", "lambert"
        ),
        # Do not use the broad ``tracking_od`` token here: the public
        # tracking/TDM adapters are evidence-only and must not be presented as
        # the older productized OD contracts.
        "local_tracking_od": ("dynamics_od", "ground_sensor_od", "ogp_od", "sequential_od", "relative_od"),
        "local_slr_od": ("slr", "laser_ranging"),
        "tracking_data_orbit_determination": ("tracking_data", "tracking_od"),
        "od_productization": (
            "od_product", "state_product", "stateproduct", "covariance",
            "emit_sequential", "emit_relative", "materialize_sequential", "materialize_relative",
        ),
        "access_chains": ("access_chain", "access-chain"),
        "data_io": ("data_io", "dataio", "oel.io."),
        "run_lifecycle": (
            "run_lifecycle", "runs_start", "runs_await", "start_run", "await_run",
            "inspect_execution", "reconcile_run", "run_events",
        ),
    }
    workflow_by_id = {workflow["workflow_id"]: workflow for workflow in workflows}
    for workflow_id, tokens in family_tokens.items():
        workflow = workflow_by_id.get(workflow_id)
        if workflow is None:
            continue
        existing = list(workflow["mcp_tools"])
        existing.extend(sorted(
            tool_id for tool_id in active_tools
            if any(token in tool_id.lower() for token in tokens)
            and not (workflow_id == "od_productization" and tool_id == "oel.diagnose_od_covariance.v1")
            and not (
                workflow_id == "collection_analysis"
                and (tool_id == "oel.review_imaging.v1" or "imaging_constellation" in tool_id)
            )
        ))
        workflow["mcp_tools"] = list(dict.fromkeys(existing))
    aggregate = workflow_by_id["local_tracking_and_slr"]
    aggregate["mcp_tools"] = list(dict.fromkeys(
        workflow_by_id["local_tracking_od"]["mcp_tools"]
        + workflow_by_id["local_slr_od"]["mcp_tools"]
    ))
    for workflow in workflows:
        registered_tools = []
        for tool_id in workflow["mcp_tools"]:
            if tool_id in active_tools:
                registered_tools.append(tool_id)
            else:
                pro_alias = tool_id.replace("oel.", "oel.pro.", 1)
                if pro_alias in active_tools:
                    registered_tools.append(pro_alias)
        workflow["mcp_tools"] = registered_tools
        if (
            workflow["workflow_id"] == "source_schedule_power_study"
            and "oel.study.review_schedule_power.v1" in registered_tools
        ):
            workflow["authoritative_replay"] = (
                "Use oel.study.review_schedule_power.v1 with kind source_schedule over the retained product_dir; "
                "the matching CLI inspect command remains available."
            )
        elif (
            workflow["workflow_id"] == "orbit_bound_source_study"
            and "oel.study.review_schedule_power.v1" in registered_tools
        ):
            workflow["authoritative_replay"] = (
                "Use oel.study.review_schedule_power.v1 with kind orbit_bound over the retained product_dir; "
                "the matching CLI inspect command remains available."
            )
        replay_tool = next(
            (
                tool_id for tool_id in registered_tools
                if ".replay_" in tool_id or tool_id.startswith("oel.replay_")
            ),
            None,
        )
        if replay_tool and workflow["workflow_id"] == "constellation_design":
            workflow["authoritative_replay"] = (
                f"Use {replay_tool} over the retained explicit-candidate evidence; "
                "the matching CLI replay remains available for CLI-produced packets."
            )
        elif replay_tool and workflow["workflow_id"] == "constellation_optimization":
            workflow["authoritative_replay"] = (
                f"Use {replay_tool} over retained finite-grid optimizer evidence; "
                "use the CLI replay for native imaging or other packets outside the MCP scope."
            )
        elif replay_tool and workflow["workflow_id"] == "conjunction_assessment":
            workflow["authoritative_replay"] = (
                f"Use {replay_tool} with the retained original problem and evidence to recompute the "
                "bounded assessment."
            )
        elif replay_tool and workflow["workflow_id"] == "access_chains":
            workflow["authoritative_replay"] = (
                f"Use {replay_tool} over the retained run evidence and compare the returned receipt."
            )
        elif replay_tool and workflow["workflow_id"] == "tracking_data_orbit_determination":
            workflow["authoritative_replay"] = (
                f"Use {replay_tool} for retained ground/optical tracking evidence; repeat TDM fitting "
                "with identical inputs because no standalone TDM replay contract is registered."
            )
        elif replay_tool and workflow["workflow_id"] == "mission_scheduling":
            workflow["authoritative_replay"] = (
                f"Use {replay_tool} over the retained schedule evidence; use the source-bound replay "
                "contract when the schedule was built from collection/link products."
            )
        elif replay_tool and workflow["workflow_id"] == "spacecraft_power":
            workflow["authoritative_replay"] = f"Use {replay_tool} over the retained spacecraft-power evidence."
        elif replay_tool and workflow["workflow_id"] == "orbit_lifetime":
            workflow["authoritative_replay"] = f"Use {replay_tool} over the retained orbit-lifetime evidence."
        elif replay_tool and workflow["workflow_id"] == "planetary_encounters":
            workflow["authoritative_replay"] = (
                f"Use {replay_tool} over the matching retained planetary problem/evidence; use the "
                "corresponding replay contract when the packet is a different planetary sub-workflow."
            )
        elif replay_tool and workflow["workflow_id"] == "trajectory_optimization":
            workflow["authoritative_replay"] = f"Use {replay_tool} over the retained trajectory-optimization evidence."
        elif replay_tool and workflow["workflow_id"] == "local_slr_od":
            workflow["authoritative_replay"] = (
                f"Use {replay_tool} over the retained SLR evidence; the matching CLI replay remains available."
            )
        if workflow["workflow_id"] == "scale_catalog":
            # The registered contracts cover bounded catalog creation,
            # inspection, targeted planning, passive screening, and
            # refresh-to-ONP; the broader Scale CLI remains authoritative for
            # other workflows.
            workflow["mcp_support"] = "partial" if registered_tools else "none"
            workflow["mcp_scope"] = (
                "Bounded catalog creation from acquired TLE/OGP products, aggregate inspection, targeted "
                "recompute planning, passive OGP propagation/screening, and validated refresh-to-ONP; broader "
                "Scale ingest, refinement, and measurement-fitting workflows remain CLI-only."
            )
            workflow["cli_fallback_reason"] = (
                "Use python -m sim.scale for catalog inputs or screening/refinement modes not represented by "
                "the active Scale MCP contracts, measurement fitting, and other Scale operations outside this scope."
            )
        elif workflow["workflow_id"] == "constellation_optimization":
            # Generic optimization has validate/run/replay contracts, but the
            # same CLI also owns the native imaging schema and resume/query
            # operations. Keep the family explicitly partial.
            workflow["mcp_support"] = "partial" if registered_tools else "none"
        elif workflow["workflow_id"] == "rf_engineering":
            # RF contracts are expected to cover bounded engineering slices;
            # retain the Python API as the authority for operations outside
            # the active contracts.
            workflow["mcp_support"] = "partial" if registered_tools else "none"
        elif workflow["workflow_id"] == "od_productization":
            workflow["mcp_support"] = "partial" if registered_tools else "none"
        elif workflow["workflow_id"] == "imaging_constellation_design":
            workflow["mcp_support"] = "partial" if registered_tools else "none"
        else:
            workflow.setdefault("mcp_support", "exact" if registered_tools else "none")
        if workflow["workflow_id"] == "constellation_optimization":
            workflow["mcp_scope"] = (
                "MCP covers the generic finite design grid/Pareto search's validate, run, and replay steps. "
                "The same public CLI also owns the native imaging schema, resume, and query operations."
            )
            workflow["cli_fallback_reason"] = (
                "Use python -m sim.pro_constellation_optimization for native imaging schema inputs, resume, query, "
                "or any optimizer operation outside the three active MCP contracts."
            )
        elif workflow["workflow_id"] == "local_tracking_od":
            workflow["mcp_scope"] = (
                "Productized OD contracts: dynamics OD can emit an oel.state_estimate; the other selected "
                "legacy paths emit retained OD report/evidence products. Use sim.estimation for additional "
                "state-product emission or materialization steps."
            )
        elif workflow["workflow_id"] == "local_slr_od":
            workflow["mcp_scope"] = (
                "Bounded SLR fit, holdout, and replay evidence; this route does not emit a promoted "
                "oel.state_estimate handoff product."
            )
        elif workflow["workflow_id"] == "rf_engineering" and registered_tools:
            workflow["authoritative_replay"] = (
                "Repeat oel.evaluate_rf_link_budget.v1 with the identical retained geometry, profile, and "
                "options, including the coefficient table identified by p676_table_sha256 when applicable. "
                "Compare the returned result and audit envelope. Use "
                "sim.pro_communications directly for operations outside the active MCP scope. "
                "No standalone RF replay contract is registered."
            )
            workflow["mcp_scope"] = (
                "Active MCP contracts cover bounded RF operations listed in mcp_tools; the broader "
                "sim.pro_communications API remains authoritative for other antenna, media, and link-budget work."
            )
            workflow["cli_fallback_reason"] = (
                "Use sim.pro_communications for RF operations not represented by the active MCP contracts."
            )
        elif workflow["workflow_id"] == "od_productization" and registered_tools:
            workflow["authoritative_replay"] = (
                "Re-run the matching active OD product-emission contract over the identical retained producer "
                "evidence; use python -m sim.estimation for productization operations outside the active MCP scope."
            )
            workflow["mcp_scope"] = (
                "Active MCP contracts cover the productization operations listed in mcp_tools; use "
                "python -m sim.estimation for any remaining state-product, covariance, or materialization step."
            )
            workflow["cli_fallback_reason"] = (
                "Use python -m sim.estimation for OD productization operations not represented by the active "
                "MCP contracts."
            )
        elif workflow["workflow_id"] == "imaging_constellation_design" and registered_tools:
            workflow["authoritative_replay"] = (
                "Use oel.replay_imaging_constellation.v1 over the retained fixed-catalog packet; use the "
                "matching CLI replay for generated-orbit or refinement packets."
            )
            workflow["mcp_scope"] = (
                "Active MCP contracts cover fixed catalogs of retained EO/SAR or quality products, bounded "
                "candidate queries, and replay. Generated orbit design, refinement, and path-referenced "
                "templates remain CLI/Python operations."
            )
            workflow["cli_fallback_reason"] = (
                "Use python -m sim.pro_constellation_optimization for generated-orbit designs, refinement, "
                "path-referenced templates, or native imaging operations outside the fixed-catalog MCP subset."
            )
    return {
        "schema_version": RESOURCE_SCHEMA_VERSION,
        "resource_uri": PUBLIC_RESOURCE_URIS[7],
        "source": "docs/agent-capability-routing.md; docs/v1-local-workflows.md; sim.analysis",
        "workflow_count": len(workflows),
        "workflows": workflows,
        "cross_cutting_pro_escalations": [],
        "routing": {
            "common_loop": (
                "request -> route -> scenario YAML or typed orbital-analysis problem -> validate -> execute -> "
                "authoritative replay -> inspect -> bounded claim"
            ),
            "unlisted_mcp_execution_tools_are_not_available": True,
            "cli_and_python_api_remain_foundational": True,
            "pro_recommendations_are_not_execution_authority": True,
            "hosted_execution_package_validator": "oel.hosted.validate_package.v1",
            "hosted_pro_package_validator": "oel.hosted.validate_package.v1",
            "hosted_pro_package_validation_is_not_execution": True,
        },
        "non_claims": [
            "Workflow discovery is not execution authority.",
            "An empty mcp_tools list means use the documented CLI or Python API; it does not authorize approximation.",
            "Public evidence does not establish operational qualification, maneuver authority, or global optimality.",
            "The Hosted package validator is provided by the separate oel-study-mcp server; "
            "a locally valid package still requires authoritative Hosted preflight and explicit approval.",
        ],
    }


def _json_text(value: dict[str, Any]) -> str:
    return json.dumps(value, indent=2, sort_keys=True) + "\n"


__all__ = [
    "MAX_RESOURCE_BYTES",
    "MAX_TOOL_CATALOG_BYTES",
    "PUBLIC_RESOURCE_CONTRACTS",
    "PUBLIC_RESOURCE_URIS",
    "PUBLIC_SAVED_QUERY_NAMES",
    "PublishedResource",
    "ResourceContract",
    "build_public_resource_catalog",
    "public_resource_map",
]
