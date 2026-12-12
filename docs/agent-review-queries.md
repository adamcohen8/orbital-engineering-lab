# Agent Review Query Recipes

When a scenario enables:

```yaml
outputs:
  review:
    enabled: true
    detail: standard
```

OEL writes `review/run.sqlite` under the run output directory. Agents should use
the SELECT-only review CLI/API for evidence-backed answers:

```bash
.venv/bin/python -m sim.review outputs/<scenario_name> --query "SELECT scenario_name, duration_s, samples FROM run_metadata"
```

For a compact response, set a decimal-place limit and optionally override individual
result columns. The following query selects samples with positive range
and keeps extra digits for the range rate.

```bash
python -m sim.review outputs/my_run --json --decimal-places 3 \
  --column-decimal-places range_rate_km_s=6 \
  --query "SELECT time_s, range_km, range_rate_km_s FROM relative_state WHERE range_km > 0 ORDER BY time_s LIMIT 20"
```

The same options apply to saved queries, `sim.review slice query`, and
`oel io export-table`. For
`oel.query_review.v1`, pass `"decimal_places": 3` and
`"column_decimal_places": {"range_rate_km_s": 6}`. Column keys match the
returned SQL names or aliases exactly. An override can be used on its own.
The supported range is 0–324 decimal places. Finite floating-point results are
truncated toward zero after SQL filtering, ordering and aggregation. Counts,
text, and SQL NULL retain their original values. Query responses and export
receipts record the selected precision. Omit both options for the usual output.

For common agent workflows, built-in saved query names are available:

```bash
.venv/bin/python -m sim.review outputs/<scenario_name> --list-saved-queries
.venv/bin/python -m sim.review outputs/<scenario_name> --saved-query run_metadata
.venv/bin/python -m sim.review outputs/<scenario_name> --saved-query object_state_first_last
.venv/bin/python -m sim.review outputs/<scenario_name> --saved-query object_final_state
.venv/bin/python -m sim.review outputs/<scenario_name> --saved-query object_eci_radius_extrema
.venv/bin/python -m sim.review outputs/<scenario_name> --saved-query object_orbital_elements_first_last
.venv/bin/python -m sim.review outputs/<scenario_name> --saved-query rendezvous_metrics
.venv/bin/python -m sim.review outputs/<scenario_name> --saved-query actuator_command_chain
.venv/bin/python -m sim.review outputs/<scenario_name> --saved-query safety_requirement_status
.venv/bin/python -m sim.review outputs/<scenario_name> --saved-query event_log
```

Use only `SELECT` or `WITH` queries. If `review/run.sqlite` is missing, inspect
`index.md`, `master_run_summary.json`, CSV histories, and plots instead. Do not
claim structured review evidence exists when the review store was not written.

The `object_final_state`, `passive_final_state`, and `object_state_first_last`
saved queries include `state_frame` when the review schema records it. Use that
field to interpret the position and velocity values in the legacy `*_eci_*`
columns. If the field is missing or null, those column names alone cannot
establish the frame. Python callers can bind a saved query to an open workspace
with `saved_query.for_workspace(workspace)` before using its `sql`.

For completed Monte Carlo, controller-bench, sensitivity, and validation
workflows, inspect the common workflow manifest first:

```bash
.venv/bin/python -m sim.review outputs/<workflow_output> --manifest
.venv/bin/python -m sim.review outputs/<workflow_output> --list-artifacts
.venv/bin/python -m sim.review outputs/<workflow_output> --saved-query workflow_metadata
```

When a workflow writes table-backed review evidence, use the workflow saved
queries before parsing JSON/CSV artifacts by hand:

```bash
.venv/bin/python -m sim.review outputs/<controller_bench_output> --saved-query controller_bench_runs
.venv/bin/python -m sim.review outputs/<sensitivity_output> --saved-query sensitivity_rankings
.venv/bin/python -m sim.review outputs/<monte_carlo_output> --saved-query campaign_runs
.venv/bin/python -m sim.review outputs/<validation_output> --saved-query validation_benchmarks
```

To list named queries whose source tables exist in a particular store, use
`python -m sim.review outputs/my_run --list-saved-queries --json`. The result
includes the SQL selected for that store. Table presence does not guarantee
sample rows or compatible columns in a historical schema. Omit the run path
to see the full catalog.

Workflows can declare additional named queries in `review/saved_views.json`.
For example, a ground-station OD run can supply `ground_od_exclusions`.
Pass that name to `--saved-query` or request it in `oel.inspect_run.v1`
with `query_names`. Built-in names take precedence. Workflow-local queries
run only when requested and use the ordinary read-only query budget.

Saved query names are conveniences for common public agent tasks. When a result
matters, state either the saved query name or the SQL query used.
Each saved query carries machine-readable metadata in `sim.review.queries`:

- `source_tables`: the review tables the query reads,
- `maturity`: `supported`, `prototype`, or `experimental`,
- `allow_empty`: whether zero rows can be normal for that query.

Treat zero rows from a query with `allow_empty: false` as evidence to investigate
the scenario or review store before making a claim.

For maneuver interpretation, use `burn_command_summary` together with raw
`controller_decisions` and `thrust`. Configured `delta_v_m_s` is a request;
available acceleration, duration, gates, and saturation determine applied and
realized values. Retained active-thrust rows are sampled states, not continuous
interval endpoints, so do not infer burn duration by multiplying row count
without stating the discrete-time convention.

For first-run propagation, rendezvous, and mission-recovery workflows, start
with [`agent-capability-routing.md`](agent-capability-routing.md). It names the exact
configs, output directories, and saved queries that should be run before an
agent writes a custom SQL query.

## Common Review Columns

Use these column names when writing custom review-store queries. If a table is
missing, the scenario did not record that evidence path.

| Table | Common columns for agents |
| --- | --- |
| `run_metadata` | `scenario_name`, `duration_s`, `dt_s`, `samples`, `oel_version`, `review_schema_version` |
| `objects` | `object_id`, `object_type`, `role`, `mass_initial_kg`, `runtime_profile`, `flight_software_stack` |
| `object_state` | `sample_index`, `time_s`, `object_id`, position/velocity in the recorded `object_state_frame`, attitude quaternion/body rate, `mass_kg` |
| `object_belief` | `sample_index`, `time_s`, `object_id`, `component_index`, `component_name`, `value`, `units`, `coordinate_frame` |
| `object_propagation` | resolved propagator family/name, `ogp_regime`, `orbital_period_min`, native/output/history frames, transform, TLE epoch/age/warning |
| `object_state_frame` | `object_id`, `state_frame` |
| `frame_provenance` | resolved frame model, epoch/time-scale, EOP source, and transform provenance |
| `object_initialization` | object ID, initial-state form/source, frame, epoch, and initializer provenance |
| `object_state_covariance` | `sample_index`, `time_s`, `object_id`, `frame`, `component_order_json`, `units_json`, `covariance_json`, `mathematically_valid`, `calibrated`, `calibration_scope`, `source` |
| `object_state` attitude fields | `quat_w`, `quat_x`, `quat_y`, `quat_z`, `omega_x_rad_s`, `omega_y_rad_s`, `omega_z_rad_s` |
| `object_orbital_elements` | sampled radius/speed and classical elements plus circular/equatorial conditioning and conversion status |
| `attitude_error` | desired/actual quaternion components, shortest-arc quaternion error angle, and pointing-error alias |
| `relative_state` | `time_s`, `deputy_id`, `chief_id`, `r_radial_km`, `i_intrack_km`, `c_crosstrack_km`, `range_km`, `range_rate_km_s` |
| `thrust` | `time_s`, `object_id`, `burn_active`, `accel_norm_km_s2` |
| `planetary_thrust` | `object_id`, `sample_index`, `time_s`, `origin_center_id`, `inertial_axes`, `accel_x_inertial_km_s2`, `accel_y_inertial_km_s2`, `accel_z_inertial_km_s2`, `accel_norm_km_s2`, `burn_active` |
| `torque` | `sample_index`, `time_s`, `object_id`, `torque_x_body_n_m`, `torque_y_body_n_m`, `torque_z_body_n_m` |
| `controller_decisions` | `time_s`, `object_id`, controller/mission identities, requested/applied command norms, `burn_requested`, `burn_applied`, `saturated`, `deadline_missed` |
| `mission_modes` | `time_s`, `object_id`, `mission_strategy`, `mission_execution`, `mission_phase`, `executive_mode` |
| `mission_transitions` | `time_s`, `object_id`, `from_mode`, `to_mode`, `trigger`, `reason` |
| `command_gates` | `time_s`, `object_id`, burn state, alignment, fuel/actuator/deadline flags, `gate_reason` |
| `fsw_invocations` | `object_id`, `invocation_id`, `invocation_time_ns`, `stack_id`, `profile_id`, input/command/telemetry counts |
| `fsw_load_events` | object/load identity, schema, source/delivery clocks, acceptance, and status |
| `fsw_objectives` | object/invocation/objective identity, state, priority, and detail |
| `fsw_input_events` | packet identity, `invocation_id`, `kind`, source/delivery time, `schema` |
| `fsw_task_timing` | `object_id`, `invocation_id`, `task_id`, release time, modeled duration, budget, `deadline_missed` |
| `actuator_commands` | command identity, `actuator_id`, issue/not-before/expiry times, command schema |
| `actuator_command_receipts` | command identity, receive time, `disposition`, status codes |
| `actuator_realization` | command identity, realization interval, demand mode, `saturated`, mass flow, and requested/realized force and torque components |
| `actuator_device_state` | realization interval, device field name/unit, and typed numeric/text/JSON value |
| `fsw_diagnostic_fields` | diagnostic topic/time, field name/unit, and typed numeric/text/JSON value |
| `fsw_diagnostics` | raw diagnostic topic/time/schema/detail; prefer normalized fields for ordinary queries |
| `safety_requirement_evidence` | `object_id`, `invocation_id`, `requirement_id`, `satisfied`, `source`, detail |
| `fsw_snapshots` | `object_id`, `invocation_id`, stack identity and state hash; opaque restart state is `detail_gzip` at standard detail and `detail_json` at full detail |
| `ground_access` | `time_s`, `station_id`, `object_id`, `access`, `range_km`, `elevation_deg`, `reason` |
| `ground_access_windows` | sampled start/end/duration, range/elevation extrema, run-boundary censoring, and boundary semantics |
| `ground_segment_state` | `time_s`, `object_id`, `orbit_json`, `telemetry_json`, `tracking_json` |
| `ground_segment_contacts` | `time_s`, `station_id`, `object_id`, tracking/downlink/uplink flags, access reason, disabled services |
| `ground_segment_packets` | processing `time_s`, measurement/reception epochs, station/object, kind, disposition, `data_json` |
| `events` | `time_s`, `object_id`, `event_type`, `severity`, `message` |
| `metrics` | `metric_name`, `value`, `units`, `object_id`, `deputy_id`, `chief_id` |
| `mission_recovery_summary` | `object_id`, `goal`, `method`, `recovery_delta_v_m_s`, `recovery_time_s`, `propellant_kg`, `slot_recovery_time_s` |
| `mission_recovery_elements` | `object_id`, `state_label`, `a_km`, `ecc`, `inc_deg`, `raan_deg`, `argp_deg`, `true_anomaly_deg` |
| `mission_recovery_candidates` | `candidate_id`, `object_id`, `goal`, `source`, `planned_delta_v_m_s`, `planned_time_s`, `feasible`, `verified` |
| `mission_recovery_burns` | `candidate_id`, `burn_index`, `start_time_s`, `frame`, `axis`, `delta_v_m_s` |
| `mission_recovery_candidate_elements` | candidate ID plus resulting/target element and error details |
| `game_input_events` | typed operator input linked to the receiving invocation |
| `game_observer_samples` | observer policy, truth-assisted flag, and observer sample detail |
| `game_scoring_events` | scoring policy and truth-derived scoring events |
| `coverage_summary` / `coverage_samples` / `coverage_intervals` / `coverage_transitions` | coverage identity, sampled fractions, intervals, and transitions |
| `link_summary` / `link_samples` / `link_windows` / `link_transitions` | typed endpoint identity and terminal parent frames, sampled RF/geometric closure, censored windows, and transitions |
| `imaging_analyses` / `imaging_collections` / `imaging_point_observations` / `imaging_cell_observations` / `imaging_evaluated_points` / `imaging_ground_track` / `imaging_product_metadata` | derived EO/SAR product identity, collection intervals, literal-point metrics, sparse HEALPix-cell metrics, empty-point denominators, retained ground track, quality ratios, dispositions, model identity, and provenance; SAR rows also retain typed ground/slant resolution convention fields; query through [Earth-imaging coverage and review](imaging-coverage.md) |
| `artifacts` | `artifact_type`, `artifact_id`, `path` |
| `workflow_metadata` | `workflow_type`, `scenario_name`, `title`, `status`, `generated_utc`, `review_schema_version`, `source_config` |
| `workflow_artifacts` | `artifact_key`, `artifact_type`, `path` |
| `bench_runs` | `variant_name`, `case_name`, `passed`, `failure_count`, `output_dir` |
| `bench_leaderboard` | `kind`, `objective`, `metric`, `rank`, `variant_name`, `value`, `samples` |
| `bench_failures` | `variant_name`, `case_name`, `objective`, `metric`, `reason`, `failure_mode`, `suggestion` |
| `sensitivity_runs` | `run_id`, `status`, `parameter_path`, `parameter_value`, `output_dir` |
| `sensitivity_rankings` | `rank`, `parameter_path`, `metric_path`, `method`, `effect_size` |
| `campaign_runs` | `iteration`, `passed`, `closest_approach_km`, `duration_s`, `total_dv_m_s`, `output_dir` |
| `campaign_metrics` | `iteration`, `metric_name`, `metric_value` |
| `validation_benchmarks` | `benchmark_name`, `kind`, `passed`, `duration_s`, `output_dir` |

## Schema Discovery

Do not guess review-store column names. When a query fails or you need a table
you have not used before, inspect the saved schema or ask SQLite for one row:

```bash
.venv/bin/python -m sim.review outputs/<scenario_name> --query "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name" --json
.venv/bin/python -m sim.review outputs/<scenario_name> --query "SELECT * FROM object_state LIMIT 1" --json
```

You can also inspect the schema file saved with the run:

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path

schema = json.loads(Path("outputs/<scenario_name>/review/schema.json").read_text())
print(json.dumps(schema, indent=2))
PY
```

For Python workflows, use `ReviewWorkspace`:

```python
from sim.review import ReviewWorkspace

workspace = ReviewWorkspace.open("outputs/<scenario_name>")
print(workspace.tables())
print(workspace.query("SELECT * FROM object_state LIMIT 1").columns)
```

For first/final object-state checks, prefer this pattern over guessing field
names:

```bash
.venv/bin/python -m sim.review outputs/<scenario_name> --query "WITH bounds AS (SELECT object_id, MIN(sample_index) AS first_i, MAX(sample_index) AS last_i FROM object_state WHERE object_id = 'target' GROUP BY object_id) SELECT s.sample_index, s.time_s, s.object_id, s.pos_x_eci_km, s.pos_y_eci_km, s.pos_z_eci_km, s.vel_x_eci_km_s, s.vel_y_eci_km_s, s.vel_z_eci_km_s FROM object_state s JOIN bounds b ON s.object_id = b.object_id AND s.sample_index IN (b.first_i, b.last_i) ORDER BY s.sample_index"
```

## Questions by feature

| Question about the completed output | Saved query to start with |
| --- | --- |
| How low did the battery go? Which thermal node ran hottest? | `spacecraft_resource_extrema`, `spacecraft_thermal_node_extrema` |
| Which ground packets arrived, and how long after measurement? | `ground_segment_packet_timeline` |
| When did the docking interface see its largest recorded load? | `docking_peak_load` |
| Which exact impulses were applied? | `impulsive_maneuver_history` |
| Which rocket or atmospheric quantities have retained samples? | `rocket_metric_inventory`, `reentry_metric_inventory`, `aerodynamic_heating_summary` |
| What happened at touchdown and which landing checks failed? | `rocket_landing_contact_summary`, `rocket_landing_limit_failures`, `rocket_landing_leg_timeline` |
| Which observer/target estimates and measurements are present? | `knowledge_track_inventory`, `knowledge_measurement_inventory` |
| What own-state estimate did a spacecraft retain, and how did its orbital estimate compare with truth? | `onboard_belief_history`, `onboard_navigation_comparison` |
| Which body-axis torque components were applied at each step? | `applied_torque_history` |
| What object covariance uncertainty and provenance were recorded? | `object_covariance_summary`, `object_covariance_provenance` |
| How did relative-position uncertainty evolve for each pair? | `relative_covariance_summary`, `relative_covariance_history` |
| What closest-approach screening evidence was recorded? | `closest_approach_screening` |
| Which OD solutions or fit/holdout residuals are available? | `iod_hypotheses`, `ogp_od_summary`, `slr_od_residuals`, or `ground_od_residuals`, according to the store |

Use the object's ID, observer/target pair, station, or thermal node from the
result to narrow a follow-up query. Retained extrema describe sampled values.

In the two knowledge inventories, `samples` counts retained time steps for each
component. `samples_with_value` counts the steps with a recorded numeric value.
`first_value_time_s` and `last_value_time_s` are null if the component has no
values. A saved estimate can carry forward between updates. For sensor
acquisition counts, consult the run's detection summary when available.

`onboard_navigation_comparison` joins the saved belief to truth by object,
sample index, and time. It reports **belief minus truth** for position in km
and velocity in km/s when both records identify the same supported frame
(ECI, TEME or CR3BP rotating). Missing values and
incompatible frames give a null difference. The time is the history sample
time. A flight-software stack may hold its last published navigation estimate
across several samples.

`applied_torque_history` returns the three components in spacecraft body axes
in N m. For Earth satellite runs, a post-step row carries the actuator torque
averaged over the dynamics interval. If termination clips the final sample
time, its torque still describes the original dynamics step. A zero is a
recorded value. A null component has no recorded value. For torque by device or command, use
`actuator_realization`.

For an object-filtered docking slice, select both the probe and receiver.
For an access-chain window, select every spacecraft on that path, including
its relays. Fixed ground sites require no object selection. Read
`participant_object_ids_json` to see which spacecraft a row covers. The
whole-chain summary requires the spacecraft on every configured path.

For older stores, check the table inventory first. If onboard belief or applied
torque histories are absent, a run saved with `outputs.stats.save_history_npz`
can supply them in `master_run_history.npz`. Its embedded array manifest
identifies each object's history. When historical docking or access-chain
rows lack participant columns, object-scoped slices can recover them from
the normalized configuration and supporting evidence in the original store.
If that evidence is missing or inconsistent, use the full store or a
time-only slice to inspect the unbound rows.

## First Checks

Run metadata:

```bash
.venv/bin/python -m sim.review outputs/<scenario_name> --query "SELECT scenario_name, duration_s, dt_s, samples, oel_version, review_schema_version FROM run_metadata"
```

Active objects:

```bash
.venv/bin/python -m sim.review outputs/<scenario_name> --query "SELECT object_id, object_type, role, mass_initial_kg, runtime_profile, flight_software_stack FROM objects ORDER BY object_id"
```

Artifact inventory:

```bash
.venv/bin/python -m sim.review outputs/<scenario_name> --query "SELECT artifact_type, artifact_id, path FROM artifacts ORDER BY artifact_type, artifact_id"
```

Events:

```bash
.venv/bin/python -m sim.review outputs/<scenario_name> --query "SELECT time_s, object_id, event_type, severity, message FROM events ORDER BY time_s, event_id"
```

## Passive Propagation

Continuous OGP propagation and frame contract:

```bash
.venv/bin/python -m sim.review outputs/<scenario_name> --saved-query ogp_propagation_contract --json
```

For FSW diagnostics, begin with the bounded field inventory and then select a
specific `field_name`; avoid broad joins over full diagnostic envelopes:

```bash
.venv/bin/python -m sim.review outputs/<scenario_name> \
  --saved-query fsw_diagnostic_field_inventory --json
```

The OGP product's native/output frame and the canonical review-state frame are
separate fields. Do not infer continuous OGP behavior from a TLE alone; require
`propagation_method: general` and the expected `general_model` row.

Final object state:

```bash
.venv/bin/python -m sim.review outputs/<scenario_name> --query "SELECT object_id, time_s, pos_x_eci_km, pos_y_eci_km, pos_z_eci_km, vel_x_eci_km_s, vel_y_eci_km_s, vel_z_eci_km_s FROM object_state WHERE sample_index = (SELECT MAX(sample_index) FROM object_state) ORDER BY object_id"
```

First and last state for one object:

```bash
.venv/bin/python -m sim.review outputs/<scenario_name> --query "WITH bounds AS (SELECT MIN(sample_index) AS first_i, MAX(sample_index) AS last_i FROM object_state WHERE object_id = 'target') SELECT object_id, time_s, pos_x_eci_km, pos_y_eci_km, pos_z_eci_km, vel_x_eci_km_s, vel_y_eci_km_s, vel_z_eci_km_s FROM object_state, bounds WHERE object_id = 'target' AND sample_index IN (first_i, last_i) ORDER BY sample_index"
```

Replace `target` with the object ID from the `objects` table.

## Rendezvous And Relative Motion

Relative range summary from metrics:

```bash
.venv/bin/python -m sim.review outputs/<scenario_name> --query "SELECT metric_name, value, units, deputy_id, chief_id FROM metrics WHERE metric_name IN ('initial_range_km', 'final_range_km', 'closest_approach_km', 'closest_approach_time_s') ORDER BY metric_name"
```

Relative state samples:

```bash
.venv/bin/python -m sim.review outputs/<scenario_name> --query "SELECT time_s, deputy_id, chief_id, r_radial_km, i_intrack_km, c_crosstrack_km, range_km, range_rate_km_s FROM relative_state ORDER BY time_s LIMIT 20" --json
```

Closest approach from time history:

```bash
.venv/bin/python -m sim.review outputs/<scenario_name> --query "SELECT time_s, deputy_id, chief_id, range_km, range_rate_km_s FROM relative_state WHERE range_km IS NOT NULL ORDER BY range_km ASC LIMIT 1"
```

Final relative state:

```bash
.venv/bin/python -m sim.review outputs/<scenario_name> --query "SELECT time_s, deputy_id, chief_id, r_radial_km, i_intrack_km, c_crosstrack_km, range_km, range_rate_km_s FROM relative_state ORDER BY time_s DESC LIMIT 1"
```

Burn activity:

```bash
.venv/bin/python -m sim.review outputs/<scenario_name> --query "SELECT object_id, COUNT(*) AS active_samples, MAX(accel_norm_km_s2) AS max_accel_km_s2 FROM thrust WHERE burn_active = 1 GROUP BY object_id ORDER BY object_id"
```

Burn intervals from events:

```bash
.venv/bin/python -m sim.review outputs/<scenario_name> --query "SELECT time_s, object_id, event_type, message FROM events WHERE event_type IN ('burn_start', 'burn_end') ORDER BY time_s, event_id"
```

## Mission Recovery

Configured mission recovery summary:

```bash
.venv/bin/python -m sim.review outputs/<scenario_name> --saved-query mission_recovery_summary
```

Initial and final orbital elements used for recovery:

```bash
.venv/bin/python -m sim.review outputs/<scenario_name> --saved-query mission_recovery_elements
```

Planner candidate trade space:

```bash
.venv/bin/python -m sim.review outputs/<scenario_name> --saved-query mission_recovery_candidates
.venv/bin/python -m sim.review outputs/<scenario_name> --saved-query mission_recovery_burns
```

## Ground Access

Access samples by station and object:

```bash
.venv/bin/python -m sim.review outputs/<scenario_name> --query "SELECT station_id, object_id, COUNT(*) AS samples, SUM(access) AS access_samples, MIN(range_km) AS min_range_km, MAX(elevation_deg) AS max_elevation_deg FROM ground_access GROUP BY station_id, object_id ORDER BY station_id, object_id"
```

Access-window edge samples:

```bash
.venv/bin/python -m sim.review outputs/<scenario_name> --query "SELECT time_s, station_id, object_id, access, range_km, elevation_deg, reason FROM ground_access WHERE access = 1 ORDER BY station_id, object_id, time_s LIMIT 20" --json
```

No-access reasons:

```bash
.venv/bin/python -m sim.review outputs/<scenario_name> --query "SELECT station_id, object_id, reason, COUNT(*) AS samples FROM ground_access WHERE access = 0 GROUP BY station_id, object_id, reason ORDER BY station_id, object_id, samples DESC"
```

## Coverage And Directed Links

Coverage summary and sampled extrema:

```bash
python -m sim.review outputs/<scenario_name> --saved-query coverage_summary
```

Coverage transitions and their refinement dispositions:

```bash
python -m sim.review outputs/<scenario_name> --saved-query coverage_transition_summary
```

Directed-link availability, range, and margin:

```bash
python -m sim.review outputs/<scenario_name> --saved-query directed_link_summary
```

The `tx_object_id` and `rx_object_id` fields identify the configured endpoints,
including fixed sites. Read `tx_endpoint_kind` and `rx_endpoint_kind` from
`link_summary` for that analysis. For older stores without these columns,
consult the source configuration or directed-link artifact.

Directed-link windows:

```bash
python -m sim.review outputs/<scenario_name> --saved-query directed_link_windows --json
```

## Discover related products

Pass the completed scenario or the standalone producer's output directory.

```bash
python -m sim.review outputs/my_run --products
```

The JSON identifies discovered products, their manifests and the supported
inspection route for each. If `limit_reached` is true, inspect the relevant
product directory directly. Normal agent-task inspection and local MCP
`oel.inspect_run.v1` also return this inventory under `review.products`.
For a workflow, `recommended_review_order` preserves the producer's suggested
sequence. Use `--list-saved-queries` on that output to see the named queries
available in its database.
For a derived EO/SAR product, check how its recorded source identity compares
with the selected run. A declared artifact digest describes the producer's
receipt. Use the product's typed reader or verifier before citing its contents.
Scheduling, constellation design, orbit lifetime, spacecraft power and OD
workflows can each have a standalone output directory.

## Earth-imaging derived review

Earth-imaging products are separate, content-bound stores derived from a
settled trajectory. They are not tables in the source `review/run.sqlite`.
Use the typed imaging route for point selection and provenance-preserving
answers; see [Earth-imaging coverage and review](imaging-coverage.md) for
EO/SAR requests, map cells, temporal selectors, and validation boundaries.

## Attitude And Applied Commands

Angular-rate samples:

```bash
.venv/bin/python -m sim.review outputs/<scenario_name> --query "SELECT object_id, time_s, omega_x_rad_s, omega_y_rad_s, omega_z_rad_s FROM object_state ORDER BY object_id, time_s LIMIT 20"
```

First and final angular rates:

```bash
.venv/bin/python -m sim.review outputs/<scenario_name> --query "WITH bounds AS (SELECT object_id, MIN(sample_index) AS first_i, MAX(sample_index) AS last_i FROM object_state GROUP BY object_id) SELECT s.object_id, s.time_s, s.omega_x_rad_s, s.omega_y_rad_s, s.omega_z_rad_s FROM object_state s JOIN bounds b ON s.object_id = b.object_id AND s.sample_index IN (b.first_i, b.last_i) ORDER BY s.object_id, s.sample_index"
```

First and final quaternion plus angular rates:

```bash
.venv/bin/python -m sim.review outputs/<scenario_name> --saved-query attitude_state_first_last
```

Applied acceleration summary:

```bash
.venv/bin/python -m sim.review outputs/<scenario_name> --query "SELECT object_id, COUNT(*) AS samples, SUM(burn_active) AS active_samples, MAX(accel_norm_km_s2) AS max_accel_km_s2 FROM thrust GROUP BY object_id ORDER BY object_id"
```

For attitude-only scenarios, treat `thrust` as orbital-acceleration evidence;
it is not reaction-wheel torque, wheel speed, or full ADCS telemetry.

## Answering Rules

- State the query used when a result matters.
- Treat empty tables as evidence about what was not recorded, not as permission
  to invent a result.
- Use the recorded `deputy_id` and `chief_id` to select a pair from
  `relative_state`. A run can contain the primary pair and additional configured
  reference pairs.
- For single-object propagation, use `object_state`, `metrics`, and artifacts.
- For access questions, use `ground_access` plus the output reports when
  present.
- For coverage or link questions, use the matching summary plus sample,
  interval/window, and transition tables; report cadence, censoring, and
  refinement disposition with the result.
- For rendezvous success, compare final range, closest approach, range rate,
  time, delta-v or burn activity, and any user-provided safety constraints.

### Ground segment knowledge

For runs with `ground_segment.enabled: true`, `ground_segment_state` stores
`time_s`, `object_id`, `orbit_json`, `telemetry_json`, and `tracking_json`.
`ground_segment_contacts` records per-station/object tracking, downlink and uplink
availability. `ground_segment_packets` records processing (`time_s`), measurement
and reception epochs, packet kind, disposition, and data. These are ground
knowledge products, separate from `object_state` truth and onboard belief.
See [Ground segment](models/ground-segment.md) for model limits and timestamps.

```sql
SELECT time_s, station_id, object_id, measurement_time_s, received_time_s, kind, disposition
FROM ground_segment_packets ORDER BY time_s, station_id, object_id
```


## Planetary trajectories

For a non-Earth run, use the saved `object_final_state` or
`object_state_first_last` query. The planetary result identifies the central
body, origin and inertial axes alongside `x_inertial_km`,
`vx_inertial_km_s` and the other Cartesian components. For custom SQL,
use `planetary_state` and `planetary_environment`. The Earth's
`object_state` table stays empty for these runs.

Use `planetary_thrust_history` for each object's interval-averaged applied
acceleration in km/s². The time identifies the saved sample at the end of
the interval. The result includes the central body, origin ID and inertial
axes. A recorded zero vector denotes zero net acceleration over that interval.
An unavailable magnitude has a null activity flag.
For a typed scientific receipt from a current store, select
`accel_x_inertial_km_s2`, `accel_y_inertial_km_s2` or `accel_z_inertial_km_s2`.

For older stores the same query reads the legacy `thrust` components and
matches them to the planetary state at the same object, index and time and
to its recorded environment. Only frame-qualified samples are returned.
Use `planetary_burn_activity` for realized per-object delta-v. If an older
store lacks burn rows and the delta-v metric, consult `thrust_stats` in
the matching `master_run_summary.json`. See
[Planetary ONP](planetary-onp.md) for the sampling and frame conventions.

## Read typed scientific evidence

Use `sim.review.read_scientific_evidence(output_dir, request)` or the equivalent
CLI for registered quantities from a settled single-run review store:

```bash
python -m sim.review --scientific-schema
python -m sim.review outputs/my_run --scientific '{"operation":"nearest","object_id":"target","quantity_ids":["pos_x_eci_km"],"time_s":45,"tie":"earlier","max_separation_s":10}'
```

The local MCP tool `oel.review_scientific.v1` accepts the same request under
`request`, with the existing output path and data-handling fields. Capability
discovery exposes its versioned input contract. Each operation is read only.

| Operation | Selection and result |
|---|---|
| `describe` | Registered quantity definitions, units, recorded column availability, run and frame provenance |
| `exact` | One recorded time or sample index for the selected object |
| `nearest` | Nearest recorded time, declared earlier/later tie rule and optional separation limit |
| `bracket` | Recorded endpoints around the requested time, or one row for an exact match |
| `extremum` | Minimum or maximum over an inclusive saved-sample interval, with explicit tie rule and coverage counts |
| `difference` | Ordered subtraction at an exact saved time, with declared reference and output units |

The catalog covers Earth Cartesian position and velocity, radius and speed,
and planetary native inertial position, velocity and altitude. The resource
catalog also includes `resource_atmospheric_heat_rate_w_m2`,
`resource_atmospheric_heat_w`, `resource_atmospheric_heat_energy_j`, and
`resource_atmospheric_heat_load_j_m2` when the trajectory-to-thermal coupling
is recorded. Planetary
coordinates carry their recorded central body, origin and axes. Resource
quantities cover spacecraft temperature, battery state of charge and energy,
and demanded, served and unmet electrical load. Use a recorded time to select a spacecraft resource
sample. Its table has no sample index. Multiple quantities in one selection
must share a source table. A table with no rows is reported as
`column_present_no_rows`.

For tabular atmospheric-heating evidence, use the named saved queries
`spacecraft_atmospheric_heating_timeline` and
`spacecraft_atmospheric_heating_extrema`. They are additive: on an older
`spacecraft_resources` table that lacks the nullable atmospheric columns, the
queries preserve their result shape with null atmospheric fields while typed
scientific selection reports the individual quantity as unavailable.
When heating is routed to a named thermal face, select
`thermal_face_atmospheric_heat_w` or
`thermal_face_atmospheric_heat_energy_j` with that face's `component_id`.
An omitted object is resolved only for a single-object inventory. Differences
require a compatible quantity, object and UTC epoch. Frame-dependent quantities
also require matching recorded and supplied frame labels and models. The receipt
preserves the supplied reference and its attribution as caller-supplied evidence.

The result binds the recorded rows, schema and database identities, configuration
digest, operation parameters, and a content digest. `status: unavailable` carries
a blocker code, observed facts, and a possible next action. An unsaved exact
epoch can report neighbors without producing an interpolated value. Exact
no-match facts identify the checked object and time or sample index. A nearest
receipt reports both absolute separation and `sample_minus_requested_s`. A sampled
extremum describes the recorded interval, including its sample count. Query
resource limits and retrieval failures remain distinct from scientific absence.

The existing raw SQL and handoff interfaces retain their contracts. Typed
metadata applies to the registered quantities. Arbitrary SQL aliases do not
establish scientific meaning. Review provenance and reference attribution remain
separate from independent accuracy validation.

Use `sim.review.validate_review_sql(statement)` for the read-only statement
envelope before selecting a review store. The workspace still checks SQLite
syntax, table availability, and operation authorization during retrieval.

## Compare two observation selections

Run `oel review compare-observations left.json right.json` to produce a portable
JSON comparison. The same command is available as
`python -m sim.review compare-observations left.json right.json`. Each input
identifies its source and uses schema `oel.observation_treatment.v1`.

```json
{
  "schema": "oel.observation_treatment.v1",
  "source": "Fit A, optical selection file, revision 1",
  "id_namespace": "survey observation IDs, release 1",
  "counts": {"available": 2},
  "observations": [
    {"observation_id":"obs-a","partition":"fit","uncertainty":{"ra_sigma_arcsec":0.5},
     "weight":{"ra_inverse_variance_arcsec^-2":4},"catalog_correction":{"ra_bias_arcsec":0.1}},
    {"observation_id":"obs-b","partition":"holdout"}
  ]
}
```

Use `fit`, `holdout` or `excluded` once per unique observation ID. An inline
list enumerates all three partitions by default. If only some partitions have
known memberships, list those in `complete_partitions` and supply any other
known counts separately. For native Cartesian residuals, use
`"residual_csv":["fit_residuals.csv","holdout_residuals.csv"]` in place of
`observations`. Only the partitions present in those files are enumerated
unless explicitly declared. Confirm that identifiers are stable across fits
before assigning the same namespace. Fit-local row numbers can change on
reordering. For component-level data, group components under their stable
observation ID and give each treatment field a component, convention and unit.
Convert units to a common basis before comparing and identify the conversion
in the source description.

A count-only reference can contain just `schema`, `source` and
`"counts":{"fit":478}`. The report preserves each known count and ID, reports
right-minus-left deltas, and returns null for unknown overlap. For comparable
IDs it reports partition moves, IDs listed on only one side and changed
treatment values. Missing weights or corrections remain unknown. A documented
zero correction is a value. Differences describe data treatment and do not
by themselves establish their effect on a fitted parameter.
