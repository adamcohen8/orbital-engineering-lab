# Retained-history refinement

`sim.execution.history_refinement` checks whether a fixed scheduled-resource
decision changes when the same ONP propagation is retained at different sample
spacings. The owner runs the validated scenario separately for every level.
Each run uses the same physical configuration and solver step. The resulting
ECI truth history is then reduced to exact producer samples at the requested
retention spacing. No state is interpolated or synthesized by the refinement
adapter.

Use the existing numerical-convergence contract for the plan. The parameter
must be `retained_history_spacing_s` and levels must decrease from coarse to
fine.

```python
from sim.execution.history_refinement import (
    run_scheduled_resource_history_refinement,
)

plan = {
    "schema_version": "oel.numerical_convergence_plan.v1",
    "study_id": "schedule-history",
    "parameter": "retained_history_spacing_s",
    "direction": "decreasing",
    "levels": [
        {"label": "coarse", "value": 20.0},
        {"label": "medium", "value": 10.0},
        {"label": "fine", "value": 5.0},
    ],
    "metrics": [
        {"name": "minimum_battery_soc", "units": "fraction", "absolute_tolerance": 1e-6},
        {"name": "data_delivered_bytes", "units": "bytes", "absolute_tolerance": 0.0},
    ],
    "decision_fields": ["feasibility", "completed_activity_count"],
}

result = run_scheduled_resource_history_refinement(
    plan,
    "configs/my_onp_case.yaml",
    schedule="outputs/my_schedule",
    resource_specs=resource_specs,
    activity_power_w={"observation": 120.0, "downlink": 60.0},
    asset_id="satellite",
)
```

The scenario must contain an absolute `simulator.initial_jd_utc`. The schedule
must identify the same asset and cover the retained history. The resource
assessment is the fixed-plan `assess_scheduled_resources` owner, so an
interrupted observation produces no image data and a downlink cannot credit
data that was not produced.

Every level records the requested spacing, the actual retained minimum and
maximum gap, the unchanged ONP solver step, physical base identity, schedule
identity, resource-problem identity, retained sample count and the resource
result digest. A requested spacing below the ONP solver step is reported as
unsupported. It is never presented as a finer numerical level. If the physical
scenario, schedule, resource model or asset identity changes between levels,
the convergence result is incomplete because the levels are incompatible.

The result establishes stability over the retained finite spacings and the
declared tolerances. It does not establish a propagation error bound, physical
model validation, or lifetime beyond the tested schedule and history.
