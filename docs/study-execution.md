# Execute and verify a local study

A [study graph](study-graph.md) describes dependencies. The local executor can
also run the registered domain analyses from inline, validated inputs,
including the bounded `aero_pass` and `aero_comparison` adapters.
Execution is explicit. Checking a plan or opening a saved result never runs
the solvers.

## Try the two-asset example

From an activated source installation, review the problem and its minimum
activity count, then run the check.

```bash
oel study execution-catalog
oel study check-execution examples/mission_scheduling/public_schedule_execution.json
```

Review the order and cost estimates. Set `DIGEST` to the returned
`execution_sha256`. This SHA-256 covers the canonical JSON document, including
the inputs, request, plan and claims. Any change requires a new check.

```bash
oel study execute examples/mission_scheduling/public_schedule_execution.json \
  --expected-sha256 "$DIGEST" --output-dir outputs/schedule-a
oel study verify-execution outputs/schedule-a
oel study recompute outputs/schedule-a --expected-sha256 "$DIGEST" \
  --output-dir outputs/schedule-b
```

The executor writes to a new directory after all steps produce admissible
evidence. It retains the inputs in `execution.json`, order and digests in
`receipt.json`, and the [lifecycle bundle](study-lifecycle.md) with domain
summaries in `study/`. The digest binds a choice of inputs. It confers no
authority to run a program or act on a vehicle.

- `verify-execution` checks recorded content, dependency bindings and
  assertions without rerunning solvers. Read `study.assertion_status_counts`
  separately from integrity. A verified record can contain a failed assertion.
- `recompute` runs the same inputs again, preserves both results, and reports
  changed records and evidence steps in `comparison`. It uses exact semantic
  digests, so a backend or implementation identity change can produce a
  difference even with close numerical results.
- A matching recomputation establishes reproducibility within that comparison.
  Independent model validation requires separate reference evidence.

## Inputs and supported composition

An `oel.local_study_execution.v1` document contains `schema_version`,
`request`, `plan`, `claims` and `inputs`. Its size limit is 16 MiB and
plans have at most twelve steps. Each step ID maps to exactly one input
object. Use the domain's normal `problem` object for trajectory targeting,
conjunction assessment, constellation design, orbit lifetime or mission
scheduling. Each can run independently. Targeting and conjunction also
enforce a local limit of 250,000 nominal propagation steps per problem.
The estimates are workload indicators. They do not predict elapsed time.

Spacecraft power takes `problem` and `history` objects. To consume a schedule,
add its step ID to the power step's `depends_on` and supply both
`schedule_epoch_jd_utc` and `activity_power_w` with nonnegative
`observation` and `downlink` loads in watts. The schedule uses elapsed
seconds. Its asserted epoch must equal the power epoch. The power owner
imports the selected activities and retains the producer digest. A failed
binding stops publication of the combined study. This is the supported
inter-step edge. Other domain outputs cannot be connected by arbitrary field
substitution.

An atmospheric pass takes `problem: {"config": {...}}` in an
`oel study execute` document. The configuration is validated by the OEL
atmospheric-mission owner. The resulting evidence contains a scalar summary,
time-indexed samples, resource estimates, and content digests. An atmospheric
comparison takes a bounded `problem.cases` list. It may depend on an
`aero_pass` step, in which case its evidence retains the upstream result digest
in `source_product_sha256s`.

Atmospheric comparison evidence keeps the transport schema
`oel.aero_comparison_evidence.v1`. New comparison results declare
`comparison_schema_version: oel.aero_comparison_result.v2` because an
unavailable baseline cannot be represented by a numeric zero. The v2 result
retains nullable savings fields, eligibility reasons and per-case identity
digests. Readers continue to accept legacy v1 comparison results under their
original numeric savings contract.

Scheduled resources takes a `problem` object and exactly one
`mission_scheduling` parent. The local adapter passes the parent product
directory to the coupled resource owner. The owner returns an
`oel.scheduled_resources_evidence.v1` packet containing planned activity
intervals, realized service, resource extrema, and the parent schedule
semantic digest. The fixed plan is assessed as supplied. This capability does
not reschedule activities or claim operational authority.

For a study that retains complete collection, link, scheduling and power
products, use the [orbit-bound source workflow](study-lifecycle.md).
No command in this executor accepts scripts, YAML simulation inputs or
user-selected Python callables.
