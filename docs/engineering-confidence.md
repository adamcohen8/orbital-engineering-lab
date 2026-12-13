# Engineering confidence

Which requirements did the spacecraft meet together, and what could change
that conclusion? OEL records the question, inputs, missing observations,
signed margins and supporting cases. The public local edition includes
campaign execution and statistical assessment. No license activation is needed.

## Start with a small investigation

Use an activated [source installation](installation.md) and fresh output
directories. The first command checks the trusted, bundled scenario. The example
validates its generated campaign before running. Only the run step executes
the simulation.

```bash
python run_simulation.py --config examples/engineering_confidence/computing.yaml --validate-only
python -m examples.engineering_confidence.study plan outputs/check --trials 2 --workers 1 --seed 3
oel study check-execution --confidence outputs/check/plan.json
python -m examples.engineering_confidence.study run outputs/check
python -m examples.engineering_confidence.study verify outputs/check
oel study assess outputs/check --output-dir outputs/report
oel study inspect --confidence outputs/report --format markdown
```

Save the returned `report_sha256` separately. Move the entire report directory
and run `oel study replay --confidence PATH --expected-sha256 DIGEST` to
verify it offline. The installed CLI can inspect portable reports without the
source examples. Preserve raw runs separately for reproducing the extraction.
Neither check independently validates a physical model.

The small case exercises the workflow. Two trials cannot demonstrate 99%
reliability at 95% one-sided confidence. The [full computing example](../examples/engineering_confidence/README.md)
uses a frozen population and 299 draws. A single case has one joint result
even if several limits fail. Missing outcomes stay visible in the denominator.

| Question | Workflow |
| --- | --- |
| Which assumption or requirement limits this design? | [Assess, compare and replay](../examples/engineering_confidence/assessment.md) |
| Where does a decision change with an input or numerical step? | [Boundary discovery and audit](../examples/engineering_confidence/boundaries.md) |
| Can the same method assess another mission? | [Flight, orbit determination and rendezvous](../examples/engineering_confidence/transfer.md) |
| What happens after delivery? | [Linked phases](../examples/engineering_confidence/mission.md) |
| How much storage fixes a failed requirement? | [Compute, resize and independently test](../examples/engineering_confidence/redesign.md) |
| When can a different deadline restore service? | [Scheduled imaging](../examples/engineering_confidence/imaging_recovery.md) |
| Where could the preferred design change? | [Decision reversals](../examples/engineering_confidence/reversals.md) |
| Which uncertainty merits a better measurement? | [Uncertainty budgets](../examples/engineering_confidence/budgets.md) |
| Which states survive a handoff? | [Continuity](mission-continuity.md) and [first contact](../examples/engineering_confidence/commissioning.md) |
| How do I visualize retained outcomes? | [Evidence figures](../examples/engineering_confidence/figures.md) |
| How do I verify offline reference inputs? | [Validation assets](validation-assets.md) |

Use `sim.analysis.confidence_access` for local Python inspection. The
`--confidence` commands are local CLI routes. Standard study bundles and
their existing MCP inspection contracts remain available separately.

## Discover the route

Start with `oel.describe_capabilities.v1`, then read
`oel://analysis/workflows/v1` and `oel://agent/workflows/v1`. The active MCP
profile determines which inspection, comparison, query, and plot tools are
available. Discovery does not grant execution authority.

The coupled engineering routes include these workflows.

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

## Local deterministic inspection

For a completed standard study bundle, these commands verify the saved inputs
and display the evidence without executing a scenario.

```bash
oel study inspect outputs/study
oel study margins outputs/study --format markdown
oel study replay outputs/study
oel study compare outputs/study outputs/alternative
```

Use `oel review outputs/run --query "SELECT scenario_name, duration_s, samples FROM run_metadata"`
for a completed run with a review store. Check the active profile before
selecting a workflow. Standard bundle verification establishes identity
and recorded findings within the study's assumptions.
