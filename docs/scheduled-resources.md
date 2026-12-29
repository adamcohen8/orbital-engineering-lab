# Scheduled spacecraft resources

`sim.analysis.scheduled_resources` evaluates one retained mission schedule
against the same deterministic spacecraft resource owner used by OEL's
simulation runtime. It consumes a verified schedule, a content-bound
`AnalysisHistory`, a validated `resource_specs` mapping, and one power load for
each supported activity kind.

```python
from sim.analysis.scheduled_resources import assess_scheduled_resources

result = assess_scheduled_resources(
    schedule="outputs/mission_schedule",
    history=history,
    resource_specs={"numeric_backend": "rust", "power": power, "thermal": thermal},
    activity_power_w={"observation": 180.0, "downlink": 120.0},
)
print(result.summary["feasibility"])
```

The evaluator preserves the planned activity windows and reports requested,
served and unmet energy for each activity. A complete observation receives its
declared data volume only when its entire service interval is supplied. An
interrupted observation produces no complete product. Downlink delivery is
limited to data produced by completed observations and to the realized
downlink service. When the schedule supplies a storage capacity, the recorder
must have room for the entire product at observation completion. A shortfall
marks the observation interrupted with reason `storage_capacity`. Its served
energy remains in the ledger, existing packets stay in place and no partial
product enters storage.

The resource owner splits intervals at activity boundaries, delivery deadlines,
retained history samples, trajectory discontinuities, control ticks and its
declared integration limits. Resource history rows retain battery, thermal and energy ledger values,
including initial-state extrema. The schedule is never modified and no
automatic rescheduling is performed. A top-level `power.load_schedule` is
rejected because its replacement semantics would be ambiguous with activity
demand; generated aggregate points include the declared baseline. An activity
may instead set `resource_load_id` (or its `load_id` alias) to a declared
zero-baseline `power.controlled_loads` entry, which gives thermal withholding a
named ledger and first limiting event/time. If an `AnalysisHistory` has no
attitude evidence, callers must opt into the explicit
`attitude_mode="identity"` assumption.

Observation delivery deadlines can be retained in each schedule activity as
`delivery_deadline_s`, or supplied by opportunity ID through
`delivery_deadlines_s`. A downlink after the deadline cannot recover the
missed product; the result retains the deadline, delivery time, and miss count.

The lifecycle adapter accepts a problem object containing `history`,
`resource_specs`, `activity_power_w`, and `asset_id`, and binds exactly one
mission-schedule parent. Its retained packet uses the
`oel.scheduled_resources_evidence.v1` schema. The packet is deterministic
evidence for the supplied model and interval. It does not establish payload
quality, hardware qualification, operational authority, or uncertainty.
The full result packet also retains schedule, history and resource-problem
semantic digests so replay can detect changed trajectory, environment or
resource inputs.


## Query a completed assessment

For a typed execution use `products/<step-id>/resources` inside the verified
execution directory. A standalone assessment uses the directory produced by
`write_scheduled_resource_artifacts`. Create a new index outside the assessment.

```bash
oel study resource-review outputs/study/products/scheduled-resources/resources --output-dir outputs/resource-review
python -m sim.review outputs/resource-review --query "SELECT activity_id, status, reason, served_energy_j, data_bytes FROM resource_activities ORDER BY time_s"
python -m sim.review outputs/resource-review --query "SELECT opportunity_id, delivered_bytes, fully_delivered, delivery_deadline_s FROM resource_deliveries"
```

The index records the source identities in `workflow_metadata`. For interrupted
activities inspect the recorded service durations and first limiting time in
`detail_json`. Actual start and end times are left blank when a full interval
cannot be established.
