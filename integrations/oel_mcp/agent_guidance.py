"""Small routing catalog derived from the active registry, without authorizing effects."""

from __future__ import annotations

from collections.abc import Iterable

BOOTSTRAP_URI = "oel://agent/bootstrap/v1"
WORKFLOWS_URI = "oel://agent/workflows/v1"


_OPTIONAL_ROUTE_DEFINITIONS = (
    ("engineering_confidence", "Inspect coupled spacecraft resources, requirements, convergence, and thermal evidence", (
        "oel.inspect_study.v1", "oel.replay_study.v1", "oel.compare_studies.v1",
        "oel.query_review.v1", "oel.plan_review_plot.v1", "oel.render_review_plot.v2")),
    ("study_evidence", "Inspect, replay, and compare completed study bundles", (
        "oel.inspect_study.v1", "oel.replay_study.v1", "oel.compare_studies.v1")),
    ("study_products", "Build and verify public study, schedule, power, and orbit-bound products", (
        "oel.study.build_bundle.v1", "oel.study.validate_documents.v1",
        "oel.study.build_schedule_power.v1", "oel.study.review_schedule_power.v1",
        "oel.study.export_orbit_history.v1", "oel.study.build_orbit_bound_link.v1")),
    ("interchange", "Inspect CCSDS data and convert supported frames and times", (
        "oel.inspect_ccsds.v1", "oel.convert_frame_time.v1")),
    ("animation", "Plan and render a supported review animation", (
        "oel.plan_review_animation.v1", "oel.render_review_animation.v1")),
    ("tasks", "Run a checked-in public OEL task recipe", ("oel.run_agent_task.v1",)),
    ("report_evidence", "Prepare and audit a provider-neutral evidence packet", (
        "oel.prepare_report_packet.v1", "oel.audit_report.v1")),
    ("handoff", "Inspect, export, materialize, and compare typed OEL handoffs", (
        "oel.inspect_handoff.v1", "oel.export_run_product.v1", "oel.emit_scenario_overlay.v1",
        "oel.export_satellite_checkpoint.v1", "oel.materialize_satellite_checkpoint.v1",
        "oel.materialize_ogp_handoff.v1", "oel.materialize_onp_handoff.v1",
        "oel.materialize_scenario_patch.v1", "oel.compare_handoff.v1")),
    ("maneuver_readiness", "Assess bounded maneuver-readiness evidence", (
        "oel.assess_maneuver_readiness.v1",)),
    ("public_fsw", "Author and smoke-test a public flight-software candidate", (
        "oel.fsw.describe.v1", "oel.fsw.inspect_candidate.v1", "oel.fsw.plan_candidate.v1",
        "oel.fsw.scaffold_candidate.v1", "oel.fsw.validate_candidate.v1",
        "oel.fsw.run_candidate_tests.v1", "oel.fsw.run_candidate_smoke.v1",
        "oel.fsw.verify_receipt.v1", "oel.fsw.build_candidate.v1")),
)

_CR3BP_ROUTE = ("cr3bp_render", "Render frame-checked CR3BP research evidence", (
    "oel.plan_cr3bp_render.v1", "oel.render_cr3bp.v1"))

_OD_ROUTE_PREFIXES = ("oel.od.", "oel.pro.od.")
_OD_ROUTE_TOOL_IDS = ("oel.run_dynamics_od.v1",)


def _active_tools_matching(active: frozenset[str], *tokens: str) -> tuple[str, ...]:
    """Return active tools whose IDs belong to a documented family."""

    needles = tuple(token.lower() for token in tokens)
    return tuple(sorted(tool_id for tool_id in active if any(
        needle in tool_id.lower() for needle in needles
    )))


def _is_od_tool(tool_id: str) -> bool:
    """Recognize registered OD contracts without advertising guessed IDs."""
    if not tool_id.startswith("oel."):
        return False
    if tool_id.startswith(_OD_ROUTE_PREFIXES):
        return True
    return any(
        "orbit_determination" in token
        or token.startswith("od_")
        or token.endswith("_od")
        or "_od_" in token
        for token in tool_id.split(".")
    )


def _active_od_tools(active: frozenset[str]) -> tuple[str, ...]:
    ordered = [tool_id for tool_id in _OD_ROUTE_TOOL_IDS if tool_id in active]
    ordered.extend(sorted(tool_id for tool_id in active if _is_od_tool(tool_id) and tool_id not in ordered))
    return tuple(ordered)


def workflow_routes(tool_ids: Iterable[str]) -> dict:
    active = frozenset(tool_ids)
    review_tools = [
        "oel.inspect_run.v1", "oel.query_review.v1", "oel.review_scientific.v1",
    ]
    if "oel.review_imaging.v1" in active:
        review_tools.append("oel.review_imaging.v1")
    scenario_steps = ["oel.plan_run.v1", "oel.validate_scenario.v1", "oel.run_scenario.v1", "oel.inspect_run.v1"]
    if "oel.scenario.config_help.v1" in active:
        scenario_steps.insert(0, "oel.scenario.config_help.v1")
    routes = (
        ("scenario", "Validate and execute an existing scenario", tuple(scenario_steps)),
        ("study_plan", "Resolve a typed study proposal before execution", (
            "oel.study.capabilities.v1", "oel.study.preflight.v1", "oel.study.plan_review.v1")),
        ("review", "Answer a question from completed evidence", tuple(review_tools)),
        ("comparison", "Compare completed runs", ("oel.compare_runs.v1",)),
        ("plot", "Render a standard recipe or plan and render a custom evidence plot", (
            "oel.plot_evidence.v1", "oel.plan_review_plot.v1", "oel.render_review_plot.v2")),
    )

    # Optional routes are shared across profiles.  Keep only the contracts
    # registered by the active profile so a private/pro catalog does not claim
    # that a local-only adapter is available (and so ``all_tools_registered``
    # remains a truthful invariant for every returned route).
    for route_id, purpose, declared_tools in _OPTIONAL_ROUTE_DEFINITIONS:
        steps = tuple(tool_id for tool_id in declared_tools if tool_id in active)
        if steps:
            routes += ((route_id, purpose, steps),)
    if any(tool_id in active for tool_id in _CR3BP_ROUTE[2]):
        routes += (_CR3BP_ROUTE,)
    od_tools = _active_od_tools(active)
    if od_tools:
        routes += (("orbit_determination", "Use registered orbit determination solvers and inspect their artifacts", od_tools),)
    local_families = (
        ("scale", "Create, screen, inspect, and refresh a bounded local catalog", lambda tool: "_scale_" in tool),
        ("trajectory_optimization", "Validate, run, and replay a bounded trajectory problem",
         lambda tool: "trajectory_optimization." in tool),
        ("trajectory_targeting", "Solve and verify an event-driven trajectory-targeting problem",
         lambda tool: any(token in tool for token in ("trajectory_targeting", "trajectory_design"))),
        ("constellation_design", "Evaluate a bounded public constellation design inventory",
         lambda tool: "constellation_design" in tool and "constellation_optimization" not in tool),
        ("constellation_optimization", "Search a bounded public constellation design grid",
         lambda tool: "constellation_optimization" in tool),
        ("conjunction_assessment", "Assess a bounded civilian conjunction geometry problem",
         lambda tool: any(token in tool for token in ("conjunction", "collision_probability"))),
        ("collection_analysis", "Derive and review bounded collection opportunities",
         lambda tool: "imaging_constellation" not in tool and tool != "oel.review_imaging.v1" and any(
             token in tool for token in ("imaging", "collection_analysis", "collection_opportunity", "collection_opportunit")
         )),
        ("imaging_constellation_design", "Search a bounded fixed-catalog imaging constellation",
         lambda tool: "imaging_constellation" in tool),
        ("access_chains", "Analyze bounded same-epoch communications access chains",
         lambda tool: any(token in tool for token in ("access_chain", "access-chain"))),
        ("rf_engineering", "Evaluate a bounded public RF link-budget problem",
         lambda tool: any(token in tool for token in ("rf_engineering", "rf_", "link_budget", "communications"))),
        ("mission_scheduling", "Solve and replay a bounded supplied-opportunity schedule",
         lambda tool: "mission_scheduling" in tool),
        ("spacecraft_power", "Assess a bounded spacecraft power history",
         lambda tool: "spacecraft_power" in tool),
        ("orbit_lifetime", "Assess a bounded drag-decay or atmosphere comparison",
         lambda tool: "orbit_lifetime" in tool),
        ("campaigns", "Run bounded campaign or sensitivity cases",
         lambda tool: any(token in tool for token in ("campaign", "sensitivity", "monte_carlo"))),
        ("controller_bench", "Compare bounded controller-bench cases",
         lambda tool: "controller_bench" in tool),
        ("planetary_encounters", "Solve and review bounded planetary encounter studies",
         lambda tool: any(token in tool for token in (
             "planetary_encounter", "planetary_handoff", "mars_", "mars_ascent", "mars_insertion",
             "mars_climate", "encounter"
         ))),
        ("precision_science", "Inspect bounded planetary force models, transfers, and observation treatments",
         lambda tool: any(token in tool for token in (
             "planetary_models", "planetary_forces", "planetary_config", "planetary_apsis",
             "observation_treatments", "lambert"
         ))),
        ("data_io", "Inspect and convert bounded offline engineering files",
         lambda tool: any(token in tool for token in ("data_io", "dataio", "oel.io."))),
        ("run_lifecycle", "Observe and reconcile one identity-bound scenario run",
         lambda tool: any(token in tool for token in (
             "run_lifecycle", "runs_start", "runs_await", "start_run", "await_run",
             "inspect_execution", "reconcile_run", "run_events",
         ))),
        ("od_productization", "Emit bounded OD state products",
         lambda tool: tool != "oel.diagnose_od_covariance.v1" and any(token in tool for token in (
             "od_product", "state_product", "stateproduct", "covariance",
             "emit_sequential", "emit_relative", "materialize_sequential", "materialize_relative",
         ))),
        ("fswdk", "Use the local FSWDK candidate lifecycle", lambda tool: tool.startswith("oel.fswdk.")),
        ("spacecraft_twin", "Build a source-backed spacecraft model from engineering files",
         lambda tool: tool.startswith(("oel.twin.", "oel.pro.twin."))),
    )
    for name, purpose, matches in local_families:
        steps = tuple(sorted(tool for tool in active if matches(tool)))
        if steps and not any(route[0] == name for route in routes):
            routes += ((name, purpose, steps),)
    return {
        "schema_version": 1,
        "bootstrap_uri": BOOTSTRAP_URI,
        "routes": [
            {"route_id": name, "purpose": purpose, "tools": list(steps),
             "all_tools_registered_here": all(step in active for step in steps),
             "missing_tools": [step for step in steps if step not in active]}
            for name, purpose, steps in routes
        ],
        "study_planner": {
            "maturity": "prototype", "separate_server_command": "oel-study-mcp",
            "registered_here": "oel.study.preflight.v1" in active,
            "connection_action": "A host operator configures the separate local planner when needed.",
            "outcomes": ["PLAN_VALID", "CLARIFICATION_REQUIRED", "UNSUPPORTED"],
            "execution_authorized": False,
        },
        "authoring": {
            "main_scenario_input": "existing config_path",
            "route": "Documented scenario YAML or sim.api.ScenarioBuilder through authorized host file tools.",
            "arbitrary_file_write_tool": False,
        },
        "local_workflows": {
            "host_authorization_required": True,
            "discovery_authorizes_effects": False,
            "workflows": [
                {
                    "workflow_id": "modular_data_io",
                    "interfaces": ["oel io", "python -m sim.data_io", "sim.data_io"],
                    "documentation": "docs/data-io.md",
                    "dedicated_mcp_tools": list(_active_tools_matching(active, "data_io", "dataio", "oel.io.")),
                    "purpose": (
                        "Inspect or convert offline files, compose objects into a new validated scenario, "
                        "or export completed evidence with receipts."
                    ),
                    "boundaries": [
                        "Discover exact profiles and optional dependencies with oel io formats.",
                        "Object import and materialization do not execute scenarios or replay source histories.",
                        "Export uses saved review evidence; serializers do not propagate or fit an orbit.",
                        "Use oel io fit-review for a separate local OGP fit from saved review data. Supply a template, a fit cutoff, holdout samples and RMS limits.",
                    ],
                },
                {
                    "workflow_id": "full_state_innovation_recovery",
                    "interfaces": ["scenario YAML", "sim.estimation"],
                    "documentation": "docs/innovation-recovery.md",
                    "dedicated_mcp_tools": list(_active_tools_matching(active, "innovation_recovery", "innovation-recovery")),
                    "purpose": (
                        "Opt into experimental full-state knowledge-estimator recovery "
                        "through an existing scenario or estimator API."
                    ),
                    "boundaries": [
                        "Disabled by default; requires full-state observations and positive-definite covariance.",
                        "Use ordinary scenario validation/run and review-query routes when registered and authorized.",
                        "This is separate from flight-software navigation and sequential/continuous tracking OD.",
                    ],
                },
            ],
        },
        "rules": [
            "Registered tools may still require configured operator approvals and entitlements.",
            "Inspect describe_capabilities readiness; it never authorizes an exact input or run.",
            "A missing route does not authorize changing servers or using a more permissive data boundary.",
            "The CLI/Python run lifecycle remains foundational; when run-lifecycle tools are registered, they expose bounded identity-bound observation and reconciliation over the same records.",
        ],
    }
