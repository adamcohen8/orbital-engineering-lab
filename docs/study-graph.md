# OEL study graphs

OEL study bundles retain a small directed graph of engineering capabilities.
Each step names one registered capability, and `depends_on` identifies retained
products that must be available before that step can be interpreted.

The public contract is implemented by `sim.analysis.study_graph`.
`validate_capability_graph` checks identifiers, cycles, and declared
capability compatibility. `validate_semantic_dependencies` checks that a
downstream evidence packet cites the exact semantic digest emitted by its
upstream dependency. These functions validate records and retained evidence.
They do not authorize or execute a study.

## Capability products

Registered capabilities declare input and output product kinds. A dependency
edge may also declare a digest binding. The public edges include mission
scheduling to spacecraft power, mission scheduling to scheduled resources, and
bounded atmospheric passes to atmospheric comparisons. A downstream packet
that declares any of these dependencies must include the upstream semantic
digest in its `source_product_sha256s` list.

New capabilities should register their product kinds and dependency rules with
the graph contract before they are added to a public planning catalog. This
keeps dependency validation in the generic graph layer instead of adding a
special case to the study lifecycle.

The `aero_pass` capability binds one validated atmospheric-pass case to an
`oel.aero_pass_evidence.v1` product. Its local adapter delegates propagation to
`sim.analysis.aero_mission`, then retains a scalar summary and time-indexed
samples with input, result, and sample digests. `aero_comparison` evaluates a
bounded list of cases and can depend on one or more `aero_pass` steps. Its
evidence records the exact upstream result digests used by the comparison.

The `scheduled_resources` capability evaluates one fixed mission schedule
through the coupled spacecraft resource owner. It requires exactly one
`mission_scheduling` parent and retains the schedule semantic digest alongside
the resource problem, trajectory/history and vehicle identities. The product
records planned, completed, interrupted and missed activities, requested and
served energy, resource extrema, and model limitations. It does not reschedule
work or grant operational authority.

## Outcomes

Evidence status and engineering disposition are separate concepts. A workflow
can execute correctly and establish a negative result, such as an infeasible
schedule or target, or an inconclusive result, such as a search window that
does not bracket closest approach.

`capability_outcome_class` maps retained evidence to one of
`workflow_success`, `negative_result`, or `inconclusive`. Targeting failure
packets retain the attempted execution, message, resources, and limitations so
that a failed search is reviewable evidence rather than an indistinguishable
runtime error. Existing successful v1 evidence remains unchanged.

Outcome classification is descriptive. It does not promote a result to a
validation claim, flight qualification, operational recommendation, or
execution authority.
