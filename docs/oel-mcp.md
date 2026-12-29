# OEL MCP Supported Local Surface

OEL MCP is an optional interoperability adapter over documented Orbital
Engineering Lab workflows. It does not replace `AGENTS.md`, scenario YAML, the
CLI, Python APIs, deterministic physics, or saved evidence.

The supported OEL tool surface is local. It uses the
official Python MCP SDK v2 over stdio. Clients can discover available tools,
validate inputs, run bounded scenarios and engineering analyses, inspect or
exchange their evidence, and render plots and animations. See the
[public local engineering tools](#public-local-engineering-tools) for domain
entry points and the [active registry](#public-resources) for exact contracts.
The adapter cannot
authorize itself, execute an untrusted config, expose private resources, start
remote transport, or communicate externally.

## Local Stdio Server

Install the bounded optional profile and start its packaged console command:

```bash
.venv/bin/python -m pip install ".[mcp]"
.venv/bin/oel-mcp
```

For an installed distribution, the equivalent profile is:

```bash
.venv/bin/python -m pip install "orbital-engineering-lab[mcp]"
oel-mcp
```

The `integrations.oel_mcp` package, console entry point, and resource data are
included in the OEL wheel. The SDK remains a bounded optional
`mcp>=2.0.0,<3` dependency; OEL core does not import or require it. The console
command selects the SDK adapter by default. `OEL_MCP_ADAPTER=legacy` selects the
dependency-free M3 read-only rollback registry; M4 tools require SDK lifecycle
and cancellation support and are not advertised by that adapter. Any other
value fails closed.

From a source checkout, `.venv/bin/python -m integrations.oel_mcp` is equivalent
to the console command. A local MCP server is a process role; it does not listen
on a network port.

Check the installation and generate a host-specific starting configuration
before connecting an agent:

```bash
.venv/bin/oel-mcp --doctor
.venv/bin/oel-mcp --print-host-config codex
.venv/bin/oel-mcp --print-host-config claude
```

When the console entry point is unavailable, configuration generation falls
back to the current Python executable with `-m integrations.oel_mcp`. A custom
launcher can be expressed with `--command` and repeated `--arg` options.
The generated configuration uses the selected public deployment profile and
the adapter selected by `OEL_MCP_ADAPTER`.

The doctor reports the SDK/protocol versions, active registry, configured root
counts, and whether write, execution, or plugin-trust effects remain disabled.
It does not start the stdio server or perform a tool effect. Generated host
configuration contains no approval IDs; add short-lived, purpose-specific IDs
only when a connected workflow needs them.

The dated M4 interoperability record covers the historical public registry and
remains immutable evidence. The current source checkout includes later
contracts and ten public resources, so that record is not current
interoperability or release-qualification evidence. Rerun the host checks after
source or contract changes with:

```bash
.venv/bin/python -m integrations.oel_mcp.interop --all \
  --python .venv/bin/python \
  --output /tmp/oel-mcp-interop.json
```

An explicitly authorized model-backed routing fixture can additionally verify
that Codex and Claude select OEL's flagship RIC recipe from a natural-
language request and receive an inspectable image:

```bash
.venv/bin/python -m integrations.oel_mcp.interop --codex --claude \
  --plot-selection-output-dir outputs/quickstart_5min \
  --python .venv/bin/python \
  --output /tmp/oel-mcp-plot-selection.json
```

This opt-in check invokes the configured model-backed hosts and may incur their
normal usage. It is not part of the offline release gate.

The selected host checks may invoke configured model-backed CLIs and may incur
their normal usage. They isolate host configuration and enable only the
read-only capability tool. See the preserved
[historical result](operations/evidence/oel_mcp_sdk_v2/interop-m4-2026-07-31.json).

By default, paths are restricted to the OEL workspace. Configure distinct
operating-system path-separated roots when an authorized host needs other
locations:

```text
OEL_MCP_READ_ROOTS=/approved/read/root
OEL_MCP_WRITE_ROOTS=/approved/write/root
```

The legacy `OEL_MCP_ALLOWED_ROOTS` setting remains a temporary compatibility
alias. Tools that publish artifacts require an authorized write root. Tools
that perform a calculation in memory declare the required execution approval.

### Secure output writes

Path authorization and descriptor-bound writing are separate steps. A handler
that needs the secure writer must use `MCPPathPolicy.open_secure_writer()` or
the `staged_output()` transaction from the public MCP adapter. The writer
keeps the approved directory open, traverses directory components without
following symlinks, creates new files exclusively, and publishes staged
regular files without replacing existing entries. It rejects traversal,
symlinks, special files, and path collisions.

The secure writer requires a POSIX host with `O_DIRECTORY`, `O_NOFOLLOW`, and
the required `dir_fd` operations. If those primitives are unavailable, it
fails closed with `SecureWriteUnavailable`; this documentation makes no
Windows support or qualification claim for the descriptor-bound writer.
`resolve_write()` performs the lexical root and symlink precheck, but a
path-facing producer must still route its effect through the secure writer to
obtain descriptor-bound no-follow behavior.

## Operator Approval

Write and execution authorization is configured when the server starts, not by
the model. Use distinct opaque references for the approvals granted to that
server process:

```text
OEL_MCP_WRITE_APPROVAL_IDS=review-plot-2026-07-31
OEL_MCP_EXECUTION_APPROVAL_IDS=public-run-2026-07-31
OEL_MCP_TRUST_APPROVAL_IDS=reviewed-config-2026-07-31
```

The caller must echo an allowlisted `approval_id` with the exact `write` or
`execute` scope. Trusted validation that imports plugin modules separately
requires an allowlisted ID with `trust` scope. If the applicable environment
allowlist is absent, empty, or does not match, the operation fails before the
sensitive effect. Approval IDs are audit references, not credentials, and
should not contain secrets.

Standing approval-ID allowlists remain supported. Hosts that need tighter
request binding can additionally configure bounded grants through
`OEL_MCP_APPROVAL_GRANTS_JSON` (with the legacy alias
`OEL_MCP_APPROVAL_GRANTS`) and revoke configured grant IDs through
`OEL_MCP_REVOKED_APPROVAL_GRANTS`. These values are server configuration;
request data may select a configured grant but cannot define one. A bounded
grant carries an expiry with an explicit timezone and may bind any combination
of the following reviewed facts:

- `trust`, `write`, or `execute` scope and an allowlisted tool ID;
- the exact canonical request digest, excluding mutable approval metadata;
- a reviewed operation ID;
- file content identities resolved beneath an authorized read root, or a
  trusted review-digest identity; and
- finite non-negative resource ceilings such as byte, row, or count limits.

A bounded grant requires an exact tool ID, an expiry, and either the reviewed
request digest or both the reviewed operation ID and host-verified content
identities. See [Approval grants and durable effects](oel-mcp-approval-grants.md).

Expired or revoked grants, scope/tool/input/operation/content mismatches, and
ceiling violations fail before the requested effect. An unbounded standing
approval ID remains a process-level allowlist entry and is not converted into
a content-bound grant.

The public `DurableOperationLedger` primitive reserves an operation with its
tool, authority, and request identity, then records a terminal `completed`,
`failed`, or `partial` envelope. Reusing an operation whose terminal envelope
is already recorded returns that envelope; finding a `begun` record without a
terminal result raises `UnknownOperationOutcome` and requires local evidence
inspection or explicit reconciliation before any retry. Ledger records are
local, bounded JSON files written with restrictive permissions and no-follow
path checks. Only handlers that adopt the ledger receive these durable
unknown-outcome semantics; the primitive does not make every existing tool
durable automatically.

Approval and other policy denials happen before execution, so MCP hosts may
surface them as protocol-level errors rather than completed tool envelopes.
The envelope field `audit.arguments_sha256` intentionally hashes argument
names and handling labels, not argument values. This prevents the audit record
from becoming a side channel for paths, SQL, or other payload content. Exact
execution provenance comes from content-bound validation IDs and durable MCP
execution manifests.

## Public Tools

Start with `oel.describe_capabilities.v1` and the shared agent bootstrap at
`oel://agent/bootstrap/v1`. `oel://agent/workflows/v1` connects common workflows
to tools registered on this connection. The catalog also identifies local CLI
entry points and the separate study-planning prototype. Check each contract
for the supported operation and input type.

Discovery includes additive `agent_guide_uri`, `workflow_routes_uri` and
`readiness` fields. Per-tool `configuration_ready` describes configured process
prerequisites only. `entitlement_status` is `not_required`, `available`,
`unavailable` or `not_checked`; unknown checks never imply availability.
Conditional source trust remains a separate requirement. No approval IDs, paths,
license payloads or secrets are returned in readiness, and
`execution_authorized` stays false. Every call still enforces its full contract.

Failed envelopes may include additive `error.recovery` with `code`, `actor`
(`agent` or `operator`) and `action`. SDK admission errors retain code `-32602`
and their existing message, with the same guidance in `data.recovery` when
available. These diagnostics never automatically edit inputs or authorize a
retry. MCP policy messages do not recommend unsupported CLI retention switches.

| Tool | Risk | Behavior |
| --- | --- | --- |
| `oel.describe_capabilities.v1` | `R0_read` | Reports the active registry, maturity, effects, limits, and non-claims |
| `oel.inspect_run.v1` | `R0_read` | Inspects an existing output without writing a new packet |
| `oel.query_review.v1` | `R0_read` | Executes one bounded `SELECT` or `WITH` query |
| `oel.review_scientific.v1` | `R0_read` | Describes quantities, selects recorded samples, or computes bounded derived evidence with provenance |
| `oel.plan_run.v1` | `R0_read` | Safe-validates and estimates an exact config/output/profile proposal without authorizing it |
| `oel.validate_scenario.v1` | `R0_read` | Runs safe validation first, then optional trusted validation, and returns a normalized-config validation ID |
| `oel.run_scenario.v1` | `R2_execute` | Executes one matching trusted validation into a new approved output directory |
| `oel.compare_runs.v1` | `R0_read` | Compares allowlisted semantic metrics from two completed review stores without rerunning them |
| `oel.plot_evidence.v1` | `R1_write` | Writes one allowlisted evidence plot and operation manifest |
| `oel.plan_review_plot.v1` | `R0_read` | Validates a typed read-only query and custom plot mapping without writing |
| `oel.render_review_plot.v2` | `R1_write` | Renders an exact content-bound custom plot with provenance and automated QA |
| `oel.plan_review_animation.v1` | `R0_read` | Plans one bounded supported review animation without writing |
| `oel.render_review_animation.v1` | `R1_write` | Renders the matching content-bound movie, contact sheet, quality receipt, and manifest |
| `oel.run_agent_task.v1` | `R2_execute` | Runs one checked-in supported public scenario recipe and writes its evidence packet |
| `oel.prepare_report_packet.v1` | `R1_write` | Writes a bounded, hashed, provider-neutral evidence packet and authoring brief from one completed run |
| `oel.audit_report.v1` | `R1_write` | Verifies packet/artifact hashes, report structure, and evidence references without calling a model |
| `oel.inspect_handoff.v1` | `R0_read` | Validates and summarizes a typed product or handoff manifest with supported next actions |
| `oel.export_run_product.v1` | `R1_write` | Exports an exact state, atomic snapshot, or maneuver-detection product from completed review evidence |
| `oel.emit_scenario_overlay.v1` | `R1_write` | Emits a source-bound typed scenario overlay; it does not apply or execute it |
| `oel.materialize_onp_handoff.v1` | `R1_write` | Materializes and validates an ONP scenario from an accepted absolute state or atomic snapshot |
| `oel.materialize_scenario_patch.v1` | `R1_write` | Applies an accepted source-bound patch into a new validated scenario without execution |
| `oel.compare_handoff.v1` | `R1_write` | Writes semantic-parity evidence across product, materialization, manifest, and optional consumer evidence |
| `oel.assess_maneuver_readiness.v1` | `R1_write` | Applies explicit thresholds and writes a fail-closed readiness packet |
| `oel.inspect_study.v1` | `R0_read` | Verifies and summarizes one content-bound public study bundle |
| `oel.replay_study.v1` | `R0_read` | Recomputes a study bundle's identity and citation bindings without rerunning domain analysis |
| `oel.compare_studies.v1` | `R0_read` | Compares study identities, root records, and evidence-step digests |
| `oel.inspect_od_json.v1` | `R0_read` | Inspects bounded metadata and record counts in one local OD JSON artifact |
| `oel.inspect_ccsds.v1` | `R0_read` | Parses and inspects one bounded OEM, ODM, TDM, or CDM source |
| `oel.convert_frame_time.v1` | `R0_read` | Converts one epoch, audits one EOP source, or transforms one state/covariance |
| `oel.diagnose_od_covariance.v1` | `R0_read` | Scores an inline OD packet, optional Cartesian forecast, and paired or population state reference; summarizes covariance growth and observability without reading a path or writing an artifact |
| `oel.fsw.describe.v1` | `R0_read` | Reports public FSW authoring templates, contracts, limits, and private boundaries |
| `oel.fsw.inspect_candidate.v1` | `R0_read` | Hashes and inspects a candidate without importing or executing its source |
| `oel.fsw.plan_candidate.v1` | `R0_read` | Plans one validate, component-test, deterministic-smoke, or native-build operation |
| `oel.fsw.scaffold_candidate.v1` | `R1_write` | Creates an ADCS or RPO Python or native starter in an approved workspace |
| `oel.fsw.validate_candidate.v1` | `R1_write` | With separate source-trust and write approvals, validates lifecycle and smoke contracts and writes a receipt |
| `oel.fsw.run_candidate_tests.v1` | `R2_execute` | Revalidates and runs the declared bounded component suite |
| `oel.fsw.run_candidate_smoke.v1` | `R2_execute` | Revalidates and runs one deterministic serial smoke with ordinary OEL evidence |
| `oel.fsw.verify_receipt.v1` | `R0_read` | Recomputes candidate and listed artifact identity without executing code |
| `oel.fsw.build_candidate.v1` | `R2_execute` | Builds a trusted native candidate with fixed local toolchain commands and binds the executable identity |

Data-bearing calls require handling metadata containing an authoritative
marking and one of these release scopes: `public`, `local_only`, or
`frontier_eligible`. Missing or conflicting handling metadata fails closed.
A direct-frontier deployment view rejects `local_only` data.
It also replaces local paths under authorized roots with opaque
`oel-local-ref:<digest>` values, including paths found inside projected query
rows. Unexpected internal errors do not return local diagnostic details.

After admission, a tool call returns a versioned envelope containing tool ID,
risk class, status, effects, evidence completeness/empty/truncation state,
structured error, a payload-free audit record, and an explicitly projected
result. The SDK adapter places that same envelope in `structuredContent` and
also emits it as JSON text content; plot tools may append image content. Input,
handling, approval, or other admission failures are protocol-level MCP errors
(SDK code `-32602`), not successful tool envelopes. Beginning with v0.24.2, a
projected result must satisfy the tool's advertised result schema before the
adapter can return a successful envelope.

## Execution Contract

Planning and validation take the same scenario path, proposed output directory,
and required resource profile (`laptop-safe` or `standard`). Validation always
runs without plugin imports first. Trusted validation is a separate
operator-enabled request and returns a validation ID bound to the fully
normalized config,
including the selected resource profile, forced review output, quiet stdio
posture, and output directory.

`oel.run_scenario.v1` recomputes trusted validation and refuses a stale or
mismatched ID. It also refuses unsafe resource estimates and non-empty output
directories. During execution it writes `mcp_execution_config.yaml` and
`mcp_execution_manifest.json`. The manifest moves from `running` to
`completed`, `failed`, or `cancelled`; cancelled evidence is never reported as
complete. SDK cancellation is propagated through deterministic simulation step
callbacks, and progress is reported only for meaningful validation,
execution, and evidence phases.

`oel.run_agent_task.v1` accepts only recipes that are checked in, tagged
`public`, marked `supported`, and use the ordinary scenario-run workflow.
Hosted-only, prototype, experimental, and specialized private workflows fail
closed.

## Public FSW Authoring

The nine `oel.fsw.*.v1` tools expose the bounded workflow documented in
[`fsw-authoring.md`](fsw-authoring.md). They are available only in
`public_local`, accept public Python or native complete-stack candidates, remain inside
one authorized workspace, and never use hidden truth, private orchestration,
hosted AI, network calls, or multiple workers.

Safe inspection is read-only and does not import candidate code. Lifecycle
validation requires an independently configured source-trust approval, and
writing the validation receipt requires write approval. Component tests and
the smoke scenario require execute approval, source-trust approval, and a
matching validation ID. The handler recomputes validation before execution to
verify candidate identity. Native builds also require execute and source-trust
approvals.

The deterministic smoke is ordinary OEL simulation evidence, not Controller
Bench, tuning, qualification, certification, hardware readiness, or
operational approval. The separate `oel.fswdk.*.v1` tools support the local FSWDK lifecycle.

## Local Analysis Tools

The `public_local` profile includes the following OEL tool families. Use
`oel.describe_capabilities.v1` for exact input schemas, limits, and readiness.

| Workflow | Tool IDs |
| --- | --- |
| Orbit determination | `oel.run_dynamics_od.v1`, `oel.run_ground_sensor_od.v1`, `oel.run_ogp_od.v1`, `oel.run_sequential_od.v1`, `oel.run_relative_od.v1`, `oel.inspect_od_json.v1`, `oel.diagnose_od_covariance.v1` |
| Scale | `oel.inspect_scale_catalog.v1`, `oel.plan_scale_recompute.v1`, `oel.inspect_scale_recompute_plan.v1`, `oel.validate_scale_refresh.v1`, `oel.run_scale_refresh_to_onp.v1`, `oel.inspect_scale_refresh.v1` |
| Trajectory optimization | `oel.validate_trajectory_optimization.v1`, `oel.run_trajectory_optimization.v1`, `oel.replay_trajectory_optimization.v1` |
| FSWDK | `oel.fswdk.*.v1` |
| Spacecraft twin authoring | `oel.twin.*.v1` |

The analysis contracts take local handling metadata. Set `release_scope` to
`local_only`, `data_label` to `public_source_local_analysis`, and
`hidden_truth_access` to `false`. Supply the operator grant for a write or
execution. FSWDK steps that run candidate code also require independent
source-trust approval and an operator-provided host security boundary with
`OEL_FSWDK_HOST_SANDBOX_ACTIVE=1`. These workflows use the installed OEL engine
and local files.

For clients migrating from the legacy local server, use `oel.run_relative_od.v1`
for `oel.pro.run_relative_od.v1` and `oel.twin.*.v1` for `oel.pro.twin.*.v1`.
Use `oel.fswdk.*.v1` for `oel.pro.fsw.*.v1`. The local Dynamics OD and OD
inspection tool IDs appear in the table above.

## Agent-Native Review Plotting

Agents should read `oel://review/plot-recipes/v1` and use
`oel.plot_evidence.v1` when a supported semantic recipe matches the request.
The first professional relative-motion recipe,
`relative_position_ric_2d`, renders equal-aspect I-R, I-C, and C-R panels from
the recorded rectangular-RIC review columns. It never recomputes missing
physics in the plotting layer.

For other review-store data, `oel.plan_review_plot.v1` validates one bounded
SELECT/WITH query plus a typed line, scatter, bar, histogram, or heatmap
mapping. It returns a `plot_plan_id` bound to the exact review store and plot
specification without authorizing a write. `oel.render_review_plot.v2` requires
that matching plan ID and an operator-configured write approval. The render
records query, store, style, mapping, row/truncation, and QA provenance in the
generated-artifact and operation manifests.

The SDK includes a PNG or SVG preview when the published file is at most
8 MB and its bytes still match the SHA-256 digest in the plot receipt.
The structured result includes the artifact identity even when the preview
is unavailable. Automated QA checks file existence, non-empty output, query rows,
truncation, image dimensions, and obvious blank output. The result remains
`visual_qa_status: pending_agent_review` until the calling agent inspects the
image; automated QA never substitutes for visual review.

## Agent-Native Review Animations

Agents should read `oel://review/animation-recipes/v1` before requesting a
movie. Version 1 supports `relative_position_ric_2d` from recorded
rectangular-RIC review evidence. `oel.plan_review_animation.v1` validates the
recipe and computes a content-bound frame and resource plan without writing.
`oel.render_review_animation.v1` requires the unchanged specification,
matching plan ID, and an operator-configured write approval.

The renderer limits output to 600 frames and 30 encoded seconds, freezes one
numeric format per axis for the sequence, enforces the declared `fixed`,
`fit_history`, or `follow` camera policy, and checks every frame. It writes the
MP4 or GIF, a `.quality.json` receipt, a `.contact-sheet.png`, and an operation
manifest. Automated success remains pending visual review; inspect both the
movie and contact sheet before handoff. See
[`animation-quality-contract.md`](animation-quality-contract.md).

## Provider-Neutral Report Evidence

`oel.prepare_report_packet.v1` inspects one completed local run, inventories at
most 100 artifacts that remain beneath that run directory, hashes each included
file, and writes `report_evidence_packet.json`, `report_brief.md`, and an
operation manifest into a new approved directory. OEL does not call a provider
or author prose.

An agent or human may write Markdown from that packet and cite file artifacts
or saved-query results with `[evidence:<evidence_id>]`. Pass bounded names from
`oel://review/saved-queries/v1` as `query_names` when preparing a packet so
analytical claims receive stable `[evidence:query.<name>]` citations. The
packet and brief also project concise execution provenance without approval
IDs or source payloads. `oel.audit_report.v1` then verifies the packet content
hash, current artifact hashes, unique evidence identities, required `Evidence`
and `Limitations` sections, and known/available evidence references. The audit
explicitly records
`semantic_claim_review_performed: false`: structural and integrity checks do
not prove that every narrative interpretation is correct.

These tools are local-only and absent from `direct_frontier_restricted`.

## CR3BP Research Rendering

`oel.plan_cr3bp_render.v1` and `oel.render_cr3bp.v1` expose the existing
experimental CR3BP review renderer in local profiles. Plan against completed
review evidence, then supply the unchanged specification and matching plan ID
with a server-configured write approval. Planning grants no write authority.
The renderer checks recorded frame/system metadata and transforms recorded
samples; it does not propagate a new trajectory or establish J2000 alignment.
Inspect the returned figure and, for a movie, its contact sheet and encoded
movie before handoff. See [CR3BP research workflows](cr3bp-research.md).

For example, plan with `output_dir`, `object_id`, `kind: "trajectory"`,
`axes: "rotating"`, `origin: "barycenter"`, `plane: "xy"`, and authoritative
`handling` metadata. Render with those same fields, the returned
`cr3bp_plan_id`, and a write-scoped `approval`. `output_dir` identifies the
completed source run. Put that run within the configured write roots so the
renderer can write new figures and a separate operation receipt beneath its
review directory. CR3BP tools are absent from frontier, sealed, and
tandem profiles.

The workflow resource now groups the tools registered in the active profile,
including animation, task recipes, reports, handoffs, FSW, and available private
workflows. Registration and route completeness do not establish input trust,
entitlement, approval, or execution authority. The typed study planner remains
a separate prototype connection.

## Public local engineering tools

Use `oel://agent/workflows/v1` to find the installed tools for a task. Use
`oel://capabilities/tools/v1` for their exact inputs, outputs and effects.
These tools call the same local domain implementations as the CLI. Each tool
accepts its own inputs and can be called independently when its prerequisites
are satisfied.

| To work with | Start with | Available operations |
| --- | --- | --- |
| Scenario fields and orbital transfers | `oel.scenario.config_help.v1`, `oel.trajectory_design.validate.v1` | Look up public fields, then use the trajectory-design validate/propagate/solve contracts (or `oel.trajectory_design.solve_impulsive_transfer.v1` for a bounded one- or two-impulse Earth-orbit specification). Use `oel.trajectory_design.solve_to_file.v1` for a retained solver result. |
| Planetary encounters | `oel.inspect_planetary_encounter.v1` | Validate, solve and replay a v1.3 encounter, export a state handoff and materialize a receiving scenario. |
| Planetary models and measurements | `oel.inspect_planetary_models.v1`, `oel.compare_observation_treatments.v1` | Inspect model inputs, sample forces, solve Lambert transfers and compare observation treatments. Use `oel.sample_sgp4_observation_treatments.v1` to generate synthetic observations from a TLE. |
| Mars ascent, insertion and atmospheric inputs | `oel.validate_mars_ascent.v1`, `oel.validate_mars_insertion.v1`, `oel.validate_mars_climate.v1` | Validate local inputs, run and replay the supported ascent and insertion cases, and materialize a coast scenario. |
| Single-link RF engineering | `oel.evaluate_rf_link_budget.v1` | Evaluate a declared RF profile against supplied same-epoch geometry and inspect the link budget. |
| Tracking and laser ranging | `oel.validate_tracking_od.v1`, `oel.validate_slr_od.v1`, `oel.validate_tdm_tracking_od.v1`, `oel.emit_sequential_state_products.v1`, `oel.emit_relative_state_product.v1` | Fit supported tracking, SLR and TDM inputs, replay retained fits, and emit sequential or relative products from retained OD evidence. Relative emission additionally requires an accepted chief state product. |
| Offline catalogs and conjunction screening | `oel.create_scale_catalog.v1`, `oel.screen_scale_catalog.v1` | Build a local catalog from supplied TLEs or OGP mean-element products, then screen a bounded catalog and retain the results. |
| Offline interchange | `oel.io.formats.v1` | Discover installed format capabilities, inspect and convert files, export review data, import or export an object, fit a review arc to OGP, and materialize a continuation. |
| Imaging and communications access | `oel.validate_imaging_request.v1`, `oel.derive_access_chain.v1` | Derive EO/SAR products, query points, maps, fleets and intervals, and derive or replay same-epoch access chains. For a fixed catalog of imaging products, use `oel.validate_imaging_constellation.v1` to start a constellation search. |
| Standalone studies | `oel://analysis/workflows/v1` | Validate and run constellation design, orbit lifetime, conjunction assessment, optical collection, mission scheduling and spacecraft power problems. |
| State handoffs | `oel.inspect_handoff.v1`, `oel.export_satellite_checkpoint.v1` | Export a checkpoint, materialize a satellite continuation, or initialize a passive scenario from an accepted OGP mean-element product. |
| Combined study products | `oel.study.validate_documents.v1`, `oel.study.build_bundle.v1`, `oel.study.build_schedule_power.v1`, `oel.study.review_schedule_power.v1` | Check requests, plans and claims, then bind retained evidence or build and review a schedule/power study. For a shared-orbit study, export a completed orbit with `oel.study.export_orbit_history.v1`, retain collection output with `oel.assess_collection_opportunities.v1` (`orbit_history_dir` plus `output_path`) or the CLI's `--orbit-history-dir ... --output ...`, and derive a ground link with `oel.study.build_orbit_bound_link.v1` before building the source study. |
| Campaigns and Controller Bench | `oel.plan_campaign.v1`, `oel.plan_controller_bench.v1` | Inspect bounded inputs, validate, execute and inspect the resulting evidence. |
| Durable single-scenario execution | `oel.start_run.v1` | Retain the accepted handle, await progress, inspect execution and events, and reconcile interrupted ownership. Configure a private lifecycle store with `OEL_MCP_RUN_STATE_ROOT`. |

Operators configure read roots, write roots, approvals and optional data on
the local server. The active tool contract identifies which of those a call
needs. Standalone trajectory propagation and solving return evidence directly
and need an execution approval even with no writable root. The file-based
solver also requires a writable destination and returns the file digest.

For a single-link RF profile with gaseous attenuation, supply the local ITU-R
P.676-13 Annex 2 Part 1 coefficient table through `p676_table_path` or
`OEL_P676_ANNEX2_PART1` within a configured read root. The response records
`p676_table_sha256` so a repeat evaluation can identify the same table.

Scenario YAML remains the entry point for integrated thermal models and
full-state innovation recovery. Use the documented local commands for external
data acquisition, custom engineering scripts and provider-specific work.
See [offline data interchange](data-io.md) and the
[public local workflow inventory](v1-local-workflows.md).

## Public Resources

| URI | Content | Source |
| --- | --- | --- |
| `oel://capabilities/tools/v1` | Public tool schemas and effect annotations | Public MCP registry |
| `oel://review/saved-queries/v1` | Allowlisted read-only saved-query metadata | Review query registry |
| `oel://agent/tasks/v1` | Public-tagged agent task definitions | Agent task registry |
| `oel://docs/operator-guide/v1` | Packaged local operator guidance | MCP package data |
| `oel://agent/bootstrap/v1` | Shared installed-workspace agent operating procedure | `sim.installation` package data |
| `oel://agent/workflows/v1` | Compact routes matched to this registry and separate prototype planner | Active tool registry |
| `oel://handoff/product-kinds/v1` | Public-safe product-kind producers, next actions, and non-execution rules | `sim.handoff` |
| `oel://review/plot-recipes/v1` | Supported recipes, evidence requirements, renderers, and natural-language routing triggers | `sim.review.plot_recipes` |
| `oel://review/animation-recipes/v1` | Supported animation recipes, evidence requirements, bounds, and quality policy | `sim.review.animation_recipes` |
| `oel://analysis/workflows/v1` | Public standalone-analysis routing, evidence, replay, and MCP support | `docs/agent-capability-routing.md`; `sim.analysis` |

Resource discovery is one bounded page. The static tool-schema catalog is at most
1,000,000 encoded bytes. Every other resource is limited to 500,000 encoded
bytes. Each has an explicit media type and resolves from packaged source. Arbitrary file URIs, resource templates, subscriptions, prompts, and
private resource discovery are not supported.

## Boundaries

- Code under `sim/` does not import or require this integration.
- The adapter delegates to documented `sim.agent_task` and `sim.review` APIs.
- Review stores retain SQLite read-only/query-only mode, the OEL SQL authorizer,
  a single-statement rule, and an execution-step budget.
- Read and write paths remain inside separately configured roots.
- Response, row, query-step, and review-store size budgets fail closed.
- Tool discovery is deployment-specific; the resource catalog is public-safe
  in every profile and never includes private resources.
- Workflow and glue tools are absent from `direct_frontier_restricted`.
- MCP discovery and transport are not authorization or release policy.
- Deployment-profile selection is trusted operator configuration, not
  authentication, entitlement, or proof of caller identity.
- Remote HTTP, unrestricted scenario generation, external communication, and
  unrestricted filesystem or shell access remain outside the supported surface.

See [MCP Local Stdio Threat Model](security/mcp-local-stdio-threat-model.md) for
the trust assumptions, protected assets, deployment-profile interpretation,
and stop-line for later remote or authenticated operation.

`AGENTS.md` remains the behavioral doctrine. MCP is only a typed control
surface, and deterministic OEL artifacts remain the evidence authority.

## Acceptance And Release Gate

Run the offline compatibility and complete public-workflow gate without a
model-provider call:

```bash
.venv/bin/python -m integrations.oel_mcp.interop --release-gate \
  --python .venv/bin/python \
  --output /tmp/oel-mcp-release-gate.json
```

The gate verifies the restricted three-tool profile and the public registry
through real SDK stdio subprocesses. It validates the shipped transfer example
and checks its source digest across two sessions. The workflow checks exercise
product export and inspection, ONP and patch materialization, semantic handoff
comparison, maneuver readiness, bounded FSW authoring, and the study, CCSDS,
and frame/time adapters. Dedicated CR3BP rendering is covered separately
by its focused SDK/renderer tests. Generated exports record
`oel_commit: unavailable_public_export` instead of requiring `.git`. Add
`--with-hosts` only when model-backed Codex/Claude and Inspector checks are
intentionally authorized; those optional host checks may incur their normal
usage.
