# Engineering-confidence workflows

OEL v1.4.0 exposes one discovery route for the evidence produced by coupled
spacecraft studies. The route is read-only except for a separately approved
plot render. It does not execute a scenario, advance a resource state, or
authorize a mission action.

## Discover the route

Start with `oel.describe_capabilities.v1`, then read
`oel://analysis/workflows/v1` and `oel://agent/workflows/v1`. The active MCP
profile determines which inspection, comparison, query, and plot tools are
available. Discovery does not grant execution authority.

The v1.4.0 analysis routes are:

- `coupled_spacecraft_resources` inspects planned-versus-realized activities,
  battery and thermal histories, event diagnostics, and source identities.
- `engineering_requirements` inspects evaluated, unavailable, unsupported,
  failed, and inconclusive metrics together with their signed margins.
- `numerical_convergence` inspects refinement levels, effective steps, event
  matches, metric differences, tolerances, and incomplete levels.
- `vehicle_definitions` inspects evidence bound to a resolved vehicle
  definition. Vehicle authoring and validation remain local configuration
  workflows.
- `thermal_visualization` selects supported review recipes or plans a bounded
  read-only query for a custom plot.

Use `oel.inspect_study.v1`, `oel.replay_study.v1`, and
`oel.compare_studies.v1` for saved study bundles. Use `oel.query_review.v1`
for bounded read-only review-store queries. Use the OEL plot route for
review-store evidence. A plot is a presentation of recorded evidence and does
not establish model validity.

## Evidence boundaries

The coupled-resource assessment keeps the schedule, vehicle, trajectory,
attitude, initial resource state, and resource evidence content-bound. A
planned activity is not counted as completed until its declared service window
and completion rule are satisfied. Missing or unsupported inputs remain
inconclusive.

Requirements and margins distinguish an observed zero from a quantity that was
not evaluated. A missing thermal calculation cannot satisfy a temperature
limit. A margin does not establish independent physical validation.

Convergence results describe numerical stability over the tested refinement
levels. They do not provide a formal error bound or replace comparison against
an independent model or measurement.

Thermal plots preserve units, source identities, discontinuities, and missing
intervals. A bulk-node temperature must not be interpreted as a resolved
surface-temperature field. Visual inspection of a rendered artifact remains
part of the handoff.
