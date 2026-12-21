# Did the forecast survive a new pass?

This experimental workflow compares archived or simulated measurements with
a prediction frozen before the measurements arrive. It keeps the original
errors when an analyst changes an explanation. A confirmation applies only to
the declared models, measurement operator, uncertainty and comparison gates.
These records cannot establish an operator's intent.

Run the [mapping example](../examples/tracking_od/forecast_revision.py) from
an installed source checkout or exported tree.

```sh
python -m examples.tracking_od.forecast_revision
```

```python
import runpy
from sim.orbint.forecast import verify_forecast

study = runpy.run_path("examples/tracking_od/forecast_revision.py")["generate"]()
issue = study["issued"]
assessment = study["assessment"]
print(issue["data"]["claim"])
print(assessment["data"]["status"], study["child"]["data"]["parent"])
print(study["fresh"]["data"]["status"])
for h in assessment["data"]["horizons"]:
    print(h["id"], h["coverage"], h["paired_score_differences"])
verify_forecast(issue, assessment, expected_sha256=issue["sha256"],
                assessment_sha256=assessment["sha256"])
```

The evaluator deliberately supplies ranges from the correction trajectory
during selection and the passive trajectory thereafter. This is an adversarial
change of data source. It does not represent a continuous spacecraft changing
orbits instantaneously. The example uses ONP, three synthetic navigation epochs,
fixed sites chosen from the nominal geometry and reduced geometric range.
The persistence control holds the Cartesian state fixed. It is a deliberately
weak control. The forecast conditions on the nominal filtered state, with
independent synthetic range errors. It does not propagate the navigation
covariance into these example ranges. For that uncertainty use joint draws
or propagated covariance in the [native comparison](native-comparison.md).

## Freeze the evidence in chronological order

1. Build a delivery snapshot with `sim.orbint.delivery.select_snapshot`.
   Pass the snapshot, its independently retained digest and the as-of state
   product to `sim.orbint.forecast_vintage.issue_forecast_vintage`. Include
   the state epoch, solution, covariance, source IDs, object, epoch and frame.
   Supply only available auxiliary and mission records with their IDs and
   availability times. A future weather forecast must be marked
   `as_issued=true`. Document any environmental range in context and encode
   its uncertainty in the native predictions. Keep actual later conditions
   and mission events outside this step.
2. Set each native candidate's `origin_sha256` with
   `sim.orbint.forecast_contract.forecast_origin(vintage_sha256, model, policy)`.
   The policy contains kind, description and parameters. Issue the selection
   and confirmation comparisons with the same declared policies and passive
   control. Use distinct source and measurement IDs, chronological arcs and
   independent calibration histories. Save the native files and external pins.
3. Call `sim.orbint.forecast.issue_forecast` with the documents in the
   example's `inputs` dictionary. Supply the selection observations and
   delivery time, the confirmation predictions and the plan. Declare the
   pass, cycle and long windows as disjoint intervals covering every accepted
   confirmation row once. Use an empty row list for an unavailable window.
   An inadequate selection, missing selection data or an unstable numerical
   decision blocks issue. With an ambiguous selection, an adequate candidate
   may be tested prospectively. Save the returned digest separately.
4. After the final window closes, wrap the pinned observations with
   `forecast_delivery` and call `assess_forecast`. A missing component blocks
   the joint decision. Available horizon evidence remains inspectable.
   A resolved rival or a failed adequacy check contradicts the claim on a
   complete, numerically stable arc. A tie leaves it unresolved. All policies
   remain in the original assessment even when a child retires one.
5. For a corrected archive version, supply the previous assessment digest
   as `supersedes` to `forecast_delivery` and use `correct_forecast` with the
   original issue and prior assessment. Keep both versions. For a new
   explanation use `revise_forecast` with the example's `revision_inputs`.
   It replays the original errors, records the decision and withdrawal,
   then accepts a new vintage and a fresh, future comparison. A child's
   result cannot retroactively confirm the parent.

Separate the evaluator and analyst in a real study. Digests check integrity
against trusted pins. They cannot authenticate a clock, discover hidden use
of later inputs upstream, or prove that declared independent histories are
independent. The example keeps both roles together for inspection.

## Inspect observations and consequences

The issue stores the joint predictions, the strongest selection rival, the
claim's falsifier and missing information. For ground ranges, the event is the
minimum sampled predictive mean within a window. Its engineering effect is the
shift in that minimum relative to passive motion. Use one consistent range
geometry per window. Ties use the earliest sample. Timing errors are observed
minus predicted, in seconds. Incomplete range coverage or a single epoch
withholds timing error. No interpolation or continuous closest approach is
implied. Other observables retain native diagnostics without a range event.

`sim.orbint.forecast_diagnostics.horizon_diagnostics` reports residuals,
joint score contrasts and marginal 95% predictive interval widths and
coverage. Keep units separate. The marginal intervals are conditional on
the issued Gaussian mixture. Overlapping forecasts from one history count
as one unit in `aggregate_histories`. Supply a list of history_id and
margin_nats pairs for one fixed contrast and horizon. A seeded percentile
bootstrap resamples history means. One history gets no uncertainty interval.

## Compare possible additional evidence

The example's plan contains the exact opportunity request. Set
`opportunities` to null when no such study is available. The offline
`forecast_opportunities.propose_opportunities` interface takes a pinned
native issue and range or range-rate pass definitions, including the network
constraints, costs, maximum number of passes, budget, seed and sample count.
The tracking-network owner checks feasibility. The scorer uses the native
joint covariance and shared draws across every selected row. No observation
is always available. Use small inventories for exhaustive subset comparisons.

With positive normalized `model_weights`, the objective estimates expected
information in nats by sampling each model and scoring its observations
against the weighted mixture. Without weights it maximizes the smallest
symmetric pairwise separation. The earliest useful set is the first to
finish above the information floor after a two-standard-error allowance.
Overlapping numerical margins give a tie. These are numerical screening
rules. They carry no empirical calibration claim.

`realized_opportunities` consumes the pinned proposal, issue and a separate
observation packet. It reports prior-predictive errors and score differences.
For weighted studies the information update is the divergence of conditional
model weights from the issued weights. Only a complete archive or separate
simulation can supply unobserved alternatives. Absent alternatives stay
unknown. This workflow neither schedules sensors nor ranks state or parameter
accuracy objectives.

## Replay and share

The read-only CLI accepts the same JSON documents and emits JSON on stdout.
Save each entry in the example input dictionaries as a separate file. The
pins files use the document argument names with SHA-256 values plus
`selection_available_s` for issue or `decision` for revision.

```sh
python -m sim.orbint issue-forecast vintage.json selection.json observed.json confirmation.json plan.json pins.json
python -m sim.orbint assess-forecast issued.json delivery.json --sha256 "$issue_pin" --delivery-sha256 "$delivery_pin"
python -m sim.orbint verify-forecast issued.json assessment.json --sha256 "$issue_pin" --assessment-sha256 "$assessment_pin"
python -m sim.orbint correct-forecast issued.json assessment.json correction.json --sha256 "$issue_pin" --assessment-sha256 "$assessment_pin" --delivery-sha256 "$correction_pin"
python -m sim.orbint revise-forecast issued.json assessment.json updated.json fresh.json revision.json revision-pins.json
```

`forecast_investigation.save_forecast_revision` adds verified experiment and
claim references to an existing investigation with the same object and
clock. Retain the sealed files with the investigation. The annotation stores
their identities and dispositions. Replay checks assessment arithmetic,
without refitting or rerunning the original dynamics.
