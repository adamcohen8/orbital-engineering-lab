# Numerical convergence evidence

`sim.analysis.convergence` compares the same deterministic engineering study
at a finite set of declared numerical resolutions. It supports ONP integration
steps, spacecraft-resource substeps, atmospheric mission `step_scale`, and
[retained-history spacing](history-refinement.md) through one content-bound contract.

Trusted execution adapters live in `sim.execution.refinement`:

```python
from sim.execution.refinement import (
    run_atmospheric_refinement,
    run_onp_refinement,
    run_thermal_refinement,
)

onp_result = run_onp_refinement(plan, scenario_config)
thermal_result = run_thermal_refinement(plan, scenario_config)
atmospheric_result = run_atmospheric_refinement(plan, atmospheric_case)
```

The ONP and thermal adapters call the existing `SimulationWorkspace` owner;
the atmospheric adapter calls `sim.analysis.aero_mission.run_case`. Levels are
validated serially before the first owner run. A retained record includes
`effective_resolution` (the honored solver/resource step, separate from output
sample spacing), stable event identities, solver-owner metadata, and a
`physical_base_sha256` digest. Resume evidence must carry the same physical
base digest; a changed vehicle, environment, controller, or initial state is
not a refinement of the original study. Atmospheric `step_scale` is
dimensionless, so an empty retained sample history reports an unavailable
effective step rather than pretending that the scale is seconds.

Execution adapters preflight every level against `resource_budget` before the
first solver call. Supported limits are `max_step_count` (total across levels),
`max_level_step_count`, `max_storage_bytes`, `max_level_storage_bytes`, and
`max_memory_bytes`. The preflight estimate is retained in each record's
`metadata.budget_estimate`; it includes solver steps, retained samples,
resource substeps, storage bytes, and peak level memory bytes. The adapters
also apply bounded defaults when a plan omits these limits.

The owner compares adjacent coarse-to-fine levels. Numeric metrics use

```
abs(fine - coarse) <= absolute_tolerance
                      + relative_tolerance * max(abs(fine), abs(coarse))
```

Discrete decision fields and event sequences must remain unchanged. A missing,
disabled, unsupported, or failed quantity remains unavailable. It cannot pass
an engineering requirement as a zero. A stable result requires every level to
complete and the declared number of successive pairs to pass. The minimum is
two successive pairs, so a three-level plan is the smallest plan that can
produce a stable result.

The result labels are:

- `converged` means the finite tested levels satisfy the declared limits.
- `unresolved` means all levels ran, but a metric still exceeds its limit or
  there were too few passing pairs.
- `decision_changed` means an event sequence or decision field changed.
- `incomplete` means a level or required metric was unavailable or failed.

These labels establish numerical verification over the tested levels. They do
not establish an asymptotic error bound, independent physical validation,
flight qualification, or operational authority. An observed order is retained
only as a diagnostic for suitable smooth numeric metrics.

## Python workflow

The trusted caller owns the solver and passes one callback. It receives a
mapping containing `label`, `value`, `controls`, `parameter`, and
`base_problem`. The callback returns `status`, `metrics`, optional `decision`,
`events`, and `effective_resolution`.

```python
from sim.analysis import ConvergencePlan, run_convergence, write_convergence_evidence

plan = ConvergencePlan.from_mapping({
    "schema_version": "oel.numerical_convergence_plan.v1",
    "study_id": "thermal-pulse-refinement",
    "parameter": "dt_s",
    "direction": "decreasing",
    "levels": [
        {"label": "coarse", "value": 2.0},
        {"label": "medium", "value": 1.0},
        {"label": "fine", "value": 0.5},
    ],
    "metrics": [
        {"name": "peak_temperature_k", "units": "K",
         "absolute_tolerance": 0.5, "relative_tolerance": 0.0},
        {"name": "accepted", "units": "unitless", "kind": "discrete"},
    ],
    "decision_fields": ["accepted"],
})

def run_one_level(level):
    result = run_existing_oel_study(
        step_s=level["value"],
        problem=level["base_problem"],
    )
    return {
        "metrics": {
            "peak_temperature_k": {"value": result.peak_temperature_k, "units": "K"},
            "accepted": result.accepted,
        },
        "decision": {"accepted": result.accepted},
        "events": result.events,
        "effective_resolution": result.effective_step_s,
    }

result = run_convergence(
    plan,
    run_one_level,
    checkpoint_path="outputs/thermal-refinement.checkpoint.json",
    output_path="outputs/thermal-refinement.json",
)
```

The checkpoint is plan-digest bound. Resume reuses completed levels only. A
failed or incomplete level is run again, while the packet retains its earlier
failure if the retry also fails.

## Read-only CLI routes

The CLI validates plans and inspects saved evidence without importing a solver
from a file. Solver execution remains in the trusted Python workflow.

```bash
python -m sim.convergence validate plan.json
python -m sim.convergence inspect outputs/thermal-refinement.json
python -m sim.convergence assess plan.json retained-records.json \
  --output outputs/thermal-refinement-from-records.json
python -m sim.convergence execute atmospheric plan.json case.json \
  --output outputs/atmospheric-refinement.json
```

`assess` is useful for a retained packet or a test fixture. It does not rerun
physics. `execute` is limited to the built-in ONP, thermal, and atmospheric
owners; a YAML or JSON ONP/thermal scenario additionally requires `--trusted` after
safe validation. Use `sim.analysis.replay_convergence_evidence` with a trusted
runner when authoritative replay is required.

## Evidence contract

The evidence packet retains the normalized plan and its digest, each level's
requested and effective resolution, solver status and diagnostics, metric
availability and units, decision fields, event sequences, adjacent pair
comparisons, margins, optional observed order, and a semantic result digest.
`verify_convergence_evidence` checks all of these without executing a solver.

Keep physical assumptions, solver identity, initial state, frame, epoch,
controller cadence, event rules, and output semantics fixed across levels. A
change to those assumptions belongs in a separate sensitivity or comparison
study. Refinement does not turn a numerical result into an independent model
validation claim.



For a metric with a numerical acceptance threshold, specify `limit` in the
same units. If the last nonzero change reaches the distance from the fine
result to that threshold, the pair needs further refinement. Compare event
times with `kind: event` and a declared tolerance in seconds. The evidence
also lists timing changes for matched events and the trend of successive
differences. Missing effective steps, incompatible physical inputs and
missing decision fields prevent a stable verdict.
