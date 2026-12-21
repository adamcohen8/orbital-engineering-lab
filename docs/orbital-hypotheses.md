# Which orbital policies explain the next two cycles?

A repeated correction can be consistent with several objectives. Fit the
earlier history once, let each policy choose its own future commands, then
score the predicted Cartesian measurements. A model can survive this test
without establishing the operator's intent.

## Try a mapping study

Run from a checkout or an exported source tree with OEL installed.
The [example](../examples/tracking_od/policy_study.py) uses an independent
synthetic generator. Only the discovery snapshot goes to the issuer.

```python
import runpy
from sim.orbint.hypotheses import (
    inspect_models, issue_models, verify_models, rank_models, confirm_models,
)

example = runpy.run_path("examples/tracking_od/policy_study.py")
study, early, selection, later = example["generate"]("precise_track")
assert inspect_models(early, study)["ready"]
issue = issue_models(early, study, expected_sha256=early["sha256"])
assert issue["data"]["status"] == "issued"
pin = issue["sha256"]
assert verify_models(early, study, issue, expected_sha256=pin)
ranking = rank_models(issue, selection, expected_sha256=pin, selection_sha256=selection["sha256"])
result = confirm_models(issue, ranking, later, expected_sha256=ranking["sha256"], later_sha256=later["sha256"])
print(result["data"]["summary"]["supported_mechanisms"])
```

The example trusts the local generator. For real inputs record each
snapshot digest independently at delivery and each output digest at
issuance. Pass these trusted values when scoring. Reading a digest back
from a replacement file cannot establish its identity. Use a trusted
[as-delivered snapshot](orbital-history.md) for each cutoff. The selection
snapshot must close before confirmation begins. All commands read JSON
documents and emit JSON on standard output.

```sh
python -m sim.orbint inspect-models early.json study.json
python -m sim.orbint issue-models early.json study.json --sha256 "$early_pin" > issue.json
python -m sim.orbint verify-models early.json study.json issue.json --sha256 "$issue_pin"
python -m sim.orbint rank-models issue.json selection.json --sha256 "$issue_pin" --selection-sha256 "$selection_pin" > ranking.json
python -m sim.orbint confirm-models issue.json ranking.json later.json --sha256 "$ranking_pin" --later-sha256 "$later_pin"
```

## Make a declaration

Use `example["declaration"](expanded=True)` for the complete vocabulary.
The study schema is `oel.orbint.policy_study.v1`. Supply a deterministic
sequence-discovery plan with behavior settings, two to 32 models, and
named navigation and vehicle contexts. Use an inclined EME2000 Earth orbit
with a 4,000–8,000 s period, integer-second clocks and an ONP-aligned
action grid spaced at least 600 s apart. The forecast lasts at most one day.
All decisions follow the fit cutoff. The fits and clocks must be supported
by the existing stationkeeping grid. Each model declares a label, mechanism,
parameter object, navigation and vehicle keys or null, and a nonnegative
study weight. Weights describe experimental design and never enter the
likelihood or covariance. Duplicate physical definitions share one forecast.

| Mechanism | What it predicts |
| --- | --- |
| `passive_drift`, `density_change` | Coast after the common fit, optionally multiplying the explicit atmospheric density from issue |
| `measurement_bias`, `catalog_discontinuity` | Shift reported position and velocity by six declared offsets in km and km/s. Equal shifts cannot distinguish the reporting causes |
| `unknown` | Reserve an abstention when all forecasts fail. It has no numeric prediction or vote |
| `single_correction`, `fixed_schedule` | Use the fitted cadence and quantized prograde magnitude once or repeatedly |
| `altitude`, `period`, `ground_track` | Learn a threshold from pre-correction features and pulse counts on the discovery arc |
| `local_solar_time` | Test both normal directions and coast for a bounded pulse magnitude. Reduce osculating ascending-node hour error relative to the enhanced Sun |
| `science_sequence` | Advance through finite phases at declared opportunity counts |
| `minimum_propellant`, `weighted_maintenance` | Enumerate admissible pulse counts against the fitted altitude target under a declared vehicle |

For a custom science sequence, append a data declaration using
`example["policy"]`. Modules, scripts, explicit future events and arbitrary
expressions are outside the contract. Unknown plain mechanism names return
a capability gap. Missing contexts and execution failures prevent promotion
of a surviving candidate.

```python
study["models"].append(example["policy"](
    "science_sequence", "survey", navigation="nominal", phases=[
        dict(mode="commissioning", opportunities=1),
        dict(mode="altitude_transition", target_km=408, opportunities=1),
        dict(mode="observation", latitude_deg=[-10, 10], opportunities=2),
        dict(mode="routine", opportunities=1),
    ],
))
```

A phase consumes its specified number of opportunities. Commissioning and
observation coast. Observation records whether the estimated geocentric
latitude is in bounds. Routine mode uses the fitted altitude rule.
After the last phase the policy coasts. Ensure the windows include enough
opportunities. Without a payload observable, observation and coasting can
be indistinguishable.

## Inspect the assumptions

Feedback uses simulated GNSS packets from each candidate trajectory.
Samples precede the command at a coincident tick. The delivery queue and
cold orbit navigator release only due packets. Declare cadence, latency,
dropped acquisition epochs, a six-component bias, maximum age, internal
density multiplier, and a reference version. Use `sample_hold` or
`onp_prediction` for older fixes. The latter coasts a delivered sample
under the onboard dynamics. These are deterministic simulated beliefs,
without independent onboard telemetry or stochastic navigation covariance.
The discovery calibration and repeat-track reference are loaded at issue.
A schedule decides on the clock alone. Its ideal prograde actuator resolves
direction after the decision.

`example["navigation_study"]()` varies beliefs on an identical policy.
`example["resource_study"]()` varies vehicle capacity and objective
settings. Vehicle fields describe engineering bounds available at each
opportunity. Power, temperature, per-pulse heating, serviceability and
pulse capacity are declared constraints. Propellant usage accumulates
using OEL's rocket equation. The trajectory uses the fitted spacecraft
model and ideal impulses. No thermal recovery or coupled power-system
forecast is implied. For observed subsystem histories see
[resource properties](resource-properties.md).

The minimum-fuel option enforces the altitude floor minus tolerance.
The weighted cost combines the fraction of initial propellant consumed by
an action and remaining altitude shortfall in km normalized by 1 km.
The finite domain includes zero through the configured maximum. Ties
retain all minimizing counts and execute the smallest. Insufficient budget
or an infeasible domain blocks a conclusion. Exhaustive enumeration applies
only at this opportunity. It gives no mission-wide optimality guarantee.

## Read a verdict

Review the issue's `models`, `common_fit`, `discovery_history` and
`search.data.issued.data.forecasts`. Each forecast contains calibration,
decisions, command epochs, predicted samples and the joint covariance.
Uncertainty conditions on these frozen actions. Per-model study weights
do not resolve ties. `pairwise` reports distinct epochs by comparing the
squared measurement difference against the sum of both forecast covariance
blocks. A distance over one is a descriptive resolution threshold. The
joint distance retains cross-epoch correlations. Close pairs are reported
individually to avoid assuming transitivity.

Read both marginal checks separately. Confirmation requires the same
adequate, separated winner in both windows. An unresolved close pair
also blocks a unique conclusion. The windows share a discovery fit, so
do not sum their scores as independent tests. `vehicle_sensitivity`
separates changes in score order from reversals that pass the adequacy
floor. It compares objective pairs within matching navigation contexts.
A quiet pass, an unmodeled mechanism, missing measurements and a failed
policy have different outcomes. None of them establishes cause or intent.

For a different sensor or correlated check arc, see
[native observation comparison](native-comparison.md). The projection
uses the saved policy states and joint errors at exact forecast epochs.
