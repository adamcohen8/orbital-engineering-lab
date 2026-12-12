# OEL MCP Operator Guide

This packaged guide covers the supported local stdio OEL MCP surface.

Agents should start with `oel.describe_capabilities.v1`, then read
`oel://agent/bootstrap/v1` and `oel://agent/workflows/v1`. The bootstrap is also
installed as `AGENTS.md` in new managed workspaces. Workflow routes provide a
compact subset of tools registered here and distinguish them from the separate
`oel-study-mcp` planning prototype; some registered workflows remain absent
from the route catalog. Configure that connection through the host operator
only when needed.

The route and analysis resources are generated from the active deployment
registry. A route with no matching MCP tool is a documented CLI or Python
fallback. A route with a partial tool set lists its missing steps explicitly.
Do not infer a producer or consumer from a product name alone. Read the active
handoff product catalog before using a typed product.

The v1 tool-schema resource keeps complete inline definitions for existing MCP
hosts and has a static 1 MB deployment bound. The other packaged resources use
the 500 kB bound. A host should use the active resource text as the complete
schema set for its profile and should not infer a second page or hidden tool
registry.

Discovery's `readiness.tools` reports process-configuration blockers and local
entitlement status without exposing approval IDs or granting authority. A
`configuration_ready` tool still checks input handling, exact approval IDs,
trust, paths, validation and resource bounds on every call. For errors, use
optional `error.recovery` in tool envelopes or `data.recovery` in SDK admission
errors. These contain a stable code, the actor needed and an applicable action.

- Install with `python -m pip install "orbital-engineering-lab[mcp]"`.
- Start with `oel-mcp`; the official SDK adapter is the default.
- Run `oel-mcp --doctor` before connecting a host. Use
  `oel-mcp --print-host-config codex` or `claude` for a launchable starting
  configuration. For a custom command, repeat `--arg` for every server
  argument.
- Use `OEL_MCP_ADAPTER=legacy` only as the documented M3 read-only rollback
  path; it does not advertise M4 workflow tools.
- Configure the narrowest required `OEL_MCP_READ_ROOTS` and
  `OEL_MCP_WRITE_ROOTS`.
- Configure `OEL_MCP_WRITE_APPROVAL_IDS` and
  `OEL_MCP_EXECUTION_APPROVAL_IDS` outside the model before enabling M4
  write or execution calls. Configure `OEL_MCP_TRUST_APPROVAL_IDS` before a
  validation call may import scenario plugins. Approval IDs are non-secret
  audit references.
- Treat deployment profiles and handling metadata as operator policy inputs,
  not authentication or release approval.
- Treat deterministic OEL artifacts and review stores as the evidence
  authority.
- Use `oel.review_scientific.v1` for supported typed quantity discovery,
  recorded-sample selection, or derived evidence with provenance.
- Use `oel.review_imaging.v1` for typed read-only EO/SAR derived-product
  selections, including literal-point best-resolution queries.
- Read `oel://review/saved-queries/v1` before composing free-form SQL. Pass the
  relevant saved `query_names` to `inspect_run` or `prepare_report_packet` so
  analytical claims can cite stable query evidence IDs instead of only the
  entire review store.
- Coverage studies can request `coverage_summary` and
  `coverage_transition_summary`; directed-link studies can request
  `directed_link_summary` and `directed_link_windows`. These queries require
  the corresponding coverage or link tables in the completed review store;
  their presence is not inferred and they may legitimately return no rows.
- Read `oel://review/plot-recipes/v1` before plotting review evidence. Use a
  supported OEL recipe when one matches; otherwise validate the exact query and
  mapping with `oel.plan_review_plot.v1` before the approved
  `oel.render_review_plot.v2` write. Inspect the returned image before handoff.
- Read `oel://review/animation-recipes/v1` before animating review evidence.
  Plan with `oel.plan_review_animation.v1`, then render the matching content-
  bound plan with `oel.render_review_animation.v1` and an approved write ID.
  Inspect both the contact sheet and encoded movie before handoff.
- For GNC v2 evidence, prefer `fsw_invocation_summary`,
  `fsw_sensor_deliveries`, `actuator_command_chain`, `fsw_deadline_misses`,
  `safety_requirement_status`, and `fsw_checkpoint_summary`. These are
  additive saved-query names; MCP tool versions and approval semantics are
  unchanged.
- Read `oel://handoff/product-kinds/v1` before routing a typed product. Inspect
  a product before consuming it; materialization tools validate and write new
  scenarios but never authorize or execute those scenarios.
- Read `oel://analysis/workflows/v1` before routing a standalone orbital
  analysis. The resource distinguishes scenario YAML from versioned analysis
  problems and lists the supported evidence/replay path. Match specialized
  workflows against active tool schemas. Use the documented CLI or Python API
  when the connection has no matching tool.
- In that analysis resource, `mcp_support: exact` means the listed active MCP
  tools cover the declared workflow scope; `partial` means they cover only the
  narrower `mcp_scope`; and `none` means the CLI or Python interface remains
  the exact route. A `nearest_public_workflow` with
  `nearest_public_workflow_exact: false` is only a discovery hint, never a
  substitute for the named workflow.
- `oel.inspect_study.v1`, `oel.replay_study.v1`, and
  `oel.compare_studies.v1` verify retained study identity and citations; they
  do not rerun domain physics. Inspection and identity replay retain the
  study's `assertion_count`, `assertion_status_counts`, `assertion_outcomes`,
  and `verification_scopes` fields. A failed or unavailable assertion remains
  evidence about that status and is not promoted to an acceptance. `oel.inspect_ccsds.v1` and
  `oel.convert_frame_time.v1` return bounded receipts and never execute a
  scenario.
- Policy and approval denials occur before tool execution and may be returned
  by a host as protocol-level MCP errors. Operation failures after policy
  admission use the standard structured OEL envelope.
- `audit.arguments_sha256` deliberately hashes argument names and handling
  labels only. It is a payload-free shape audit, not a unique invocation or
  evidence identity; use validation IDs and execution manifests for content
  provenance.

The local surface also supports content-bound planning/validation, one approved
deterministic scenario run, completed-run comparison, allowlisted plots, and
supported public scenario-task recipes. Validation never authorizes execution.
Run tools require a matching trusted validation ID where applicable, a safe
resource preflight, a new output directory, and a server-configured approval.
When the active registry includes the run-lifecycle family, its start, await,
inspect, events, and reconcile tools observe the same identity-bound lifecycle
records as `oel runs`; retain the accepted manifest reference and normalized
configuration digest for every observation.

The ordinary scenario tools can run a supported existing config that opts into
the headless `ground_segment` layer or ONP `specs.thermal`/`specs.power` models;
these are scenario features, not standalone analysis tools. Use the
`docs/agent-capability-routing.md` entry points and the corresponding
`docs/models/ground-segment.md` or `docs/models/spacecraft-resources.md` contract
to prepare and interpret those runs. There is no separate MCP tool that authors
these scenario sections.

Provider-neutral report packet and audit tools can hash completed local
evidence and verify report structure/references. They do not call a model or
perform semantic claim review.

The glue-aware surface can export exact completed-run states, atomic snapshots,
and maneuver detections; materialize accepted products or patches; compare
handoff semantics; and assess maneuver readiness.
These glue-aware writes require operator-configured approval and a new
output target, and record an operation manifest.

Successful results are checked against the advertised result schema. Scale
refresh runs against an isolated snapshot of the exact validated store.

Discover active workflow groups with `oel://agent/workflows/v1`. Local CR3BP
research figures and movies use `oel.plan_cr3bp_render.v1`, followed by
`oel.render_cr3bp.v1` with an unchanged specification, matching
`cr3bp_plan_id`, and configured write approval. The render writes new media and its receipt
to an authorized destination under the source run. These experimental
transforms do not establish J2000 alignment or rerun dynamics; inspect the
image and any contact sheet/movie before handoff.

`public_local` exposes bounded dynamics, ground-sensor, OGP TEME PV,
sequential EKF/UKF, and batch relative OD with JSON inspection. It also exposes
Scale, trajectory optimization, FSWDK, and spacecraft twin workflows. Inspect
the active tool schemas and readiness first. Local analysis calls require
local-only handling. Writes and runs require the applicable approval. FSWDK
steps that run candidate code also require separate source-trust approval and
an operator-provided host security boundary with `OEL_FSWDK_HOST_SANDBOX_ACTIVE=1`.
Scale's MCP family is intentionally partial: its contracts cover bounded
catalog creation from acquired TLE/OGP products, aggregate inspection,
targeted recompute planning, passive OGP propagation/screening, and validated
refresh-to-ONP. Use `python -m sim.scale` for broader catalog inputs,
screening/refinement modes, measurement fitting, or any operation outside
those contracts. Derived OD products remain subject to their quality gates and
carry no execution authority.

Trajectory targeting uses `python -m sim.trajectory_design solve` or
`python -m sim.trajectory_design propagate` with a validated problem. The
public CLI has no standalone trajectory-targeting replay subcommand. Repeat
the original operation with identical inputs when an independent replay is
needed.
The `local_tracking_od` route identifies the productized OD contracts; the
dynamics producer can emit an `oel.state_estimate`, while the other legacy
paths primarily retain report/evidence products. The separate tracking/TDM and
SLR routes are bounded fit, holdout, and replay evidence routes and do not
promote an `oel.state_estimate` handoff. When registered, the
`oel.emit_sequential_state_products.v1` and
`oel.emit_relative_state_product.v1` contracts cover their bounded product
emissions. Integrated-relative truth comparisons, covariance materialization,
and productization steps outside those contracts still use the documented
`python -m sim.estimation` surfaces.
Thermal and power resources use the generic scenario/review path unless the
active registry advertises the bounded spacecraft-power analysis family. Use
local fallbacks only within the host-authorized workflow and paths.

RF engineering is a partial MCP family: when registered, use
`oel.evaluate_rf_link_budget.v1` for its bounded one-way fixed-site closure.
Use the public `sim.pro_communications` Python API for antenna, media, and
link-budget operations outside that contract. Access-chain and directed-link
MCP tools are the nearest generic geometry/free-space evidence routes, not
RF-engineering substitutes.

The imaging MCP family covers bounded collection and imaging post-processing,
plus fixed-catalog EO/SAR constellation scoring and queries when the
`imaging_constellation` tools are registered. Use
`python -m sim.pro_constellation_optimization` for generated-orbit designs,
refinement, path-referenced templates, or native imaging operations outside
that fixed-catalog MCP subset. The exact-candidate `constellation_design` MCP
route is nearby but is not an equivalent optimizer.

For offline format conversion, shared object import/composition, or export of
completed evidence, use the host-authorized `oel io` / `python -m sim.data_io`
workflow in `docs/data-io.md`; discover profiles with `oel io formats`. The
`local_workflows` metadata in `oel://agent/workflows/v1` identifies the CLI
fallback and lists any active dedicated MCP tools. Object materialization writes
a new validated scenario and never runs it. Exports select saved evidence and
retain receipts; serializers do not propagate or fit an orbit. Review-to-OGP/TLE
fitting uses the separate `oel io fit-review` command. The existing CCSDS,
frame/time and handoff tools keep their advertised input and output contracts.

Experimental full-state innovation recovery is an opt-in knowledge-estimator
setting; see `docs/innovation-recovery.md`. It is disabled by default and
requires full-state observations and positive-definite measurement covariance.
Use an existing scenario through the ordinary validation/run tools and inspect
saved recovery metrics through `oel.query_review.v1`. It has no dedicated MCP
tool and does not configure flight-software navigation or sequential or
continuous tracking OD. The workflow catalog separates the bounded tracking
OD and SLR routes when their corresponding tools are registered. Use the
documented local routes for any advanced OD or calibration step that is absent
from the active MCP profile.

Remote transport, arbitrary filesystem resources, prompts, sampling,
unrestricted scenario generation, private campaigns, and frontier release
brokering are not part of the supported local surface.
