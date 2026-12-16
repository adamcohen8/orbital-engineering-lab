# Tracking forecast qualification

`sim.estimation.forecast_qualification` defines the evidence boundary for an
orbit-determination forecast. It scores saved state forecasts at frozen issue
times and horizons, separately for filtered, smoothed, and predicted products.
The estimator is not called during scoring, so a second analyst can reproduce
the verdict from the retained records.

## Freeze the question first

Create a `ForecastProtocol` before evaluation. It records the orbit regime,
arc duration, sensor mix, force products, noise sources, prior, causal issue
time policy, forecast horizons, sampling unit, minimum independent-member
count, significance allocation, missing-data policy, coordinate labels and
physical accuracy requirements. The default independent-member floor is 100.
Repeated timestamps from one arc do not satisfy that floor.

For a declared standardized mean-bias effect, set `power_target` and
`power_effect_size`. The protocol then raises the member gate using a
two-sided normal approximation after the family-wise alpha allocation. This
is a pre-study sample-size gate, not a post-hoc assertion that an under-sized
campaign had the requested power; the report retains both the historical floor
and the effective required count.

Each requirement targets one mode and one declared horizon. A requirement can
bound vector RMS, position or velocity RMS, bias norm, an error-norm quantile,
NEES, and covariance-ellipsoid coverage. Margins are returned in the same
units as the supplied states. Horizons with no records remain `unavailable`;
they are never interpolated or silently counted as passing.

```python
from sim.estimation.forecast_qualification import (
    ForecastProtocol,
    ForecastRequirement,
    qualify_forecast_records,
)

protocol = ForecastProtocol(
    regime="LEO/GNSS",
    arc_duration_s=7200.0,
    sensor_mix=("GNSS code",),
    force_products=("declared force model",),
    noise_sources=("receiver noise",),
    prior="declared prior and covariance",
    issue_time_policy="causal cutoff",
    horizons_s=(600.0, 3600.0),
    sampling_unit="one complete independent arc",
    requirements=(
        ForecastRequirement(
            mode="predicted",
            horizon_s=600.0,
            vector_rms_max=0.25,
            coverage_probability=0.95,
            coverage_min=0.90,
        ),
    ),
)
report = qualify_forecast_records(saved_records, protocol)
```

The state and estimate covariance are required in every record. The accepted
aliases are `estimate`/`forecast_state`, `truth`/`truth_state`, and
`estimate_covariance`/`forecast_covariance`. Records also require a unique
`member_id` at each mode and horizon. The truth is exact only when the
evidence class says so; it is not automatically an independent physical
reference.

## Evidence classes and claims

Pass/fail is reported per mode and horizon. The top-level verdict can be
`passed`, `failed`, `partial`, or `unavailable`.

| Evidence class | Defensible conclusion |
| --- | --- |
| `known_synthetic_truth` | Consistency for the declared synthetic simulation population |
| `independent_numerical_implementation` | Agreement under matched conventions and tested inputs |
| `untouched_measurements` | Predictive performance in observation space, not state accuracy |
| `separately_generated_orbit_product` | Agreement with the supplied product and its conventions |
| `independent_state_reference` | Empirical state consistency only when reference covariance and dependence are characterized |

For an independent state reference, set
`reference_uncertainty_required=True` and supply `reference_covariance` for
every member. The effective error covariance is

```text
P_error = P_estimate + P_reference - C_estimate,reference
          - C_estimate,referenceᵀ
```

The joint estimate/reference covariance is checked for positive
semidefiniteness. Unknown shared-data dependence therefore produces
`unavailable`, not an unjustified empirical accuracy claim.

The report includes NEES, ellipsoid containment, component RMS, vector RMS,
bias, error quantiles, eligibility, signed requirement margins, and a
descriptive within-arc whitened lag-one diagnostic. Raw temporal correlation
is not a full whiteness gate without the joint prediction covariance.

`qualify_innovation_records` provides the companion untouched-measurement
route. It groups innovations into independent arcs, requires at least three
samples per arc, and reuses the production NIS and whiteness calculation.

## Offline reconstruction

Persist the records and `protocol.to_dict()` together with the protocol digest.
Then replay them without an estimator:

```python
from sim.estimation.forecast_qualification import reconstruct_forecast_report

replayed = reconstruct_forecast_report(saved_packet)
```

The record digest, protocol digest, evidence class and complete group reports
are retained in the result. A changed protocol digest is rejected. Malformed
rows, duplicate independent IDs, covariance shape errors, unknown horizons,
non-finite values, and missing required fields fail closed rather than being
discarded as outliers.

## Statistical controls

The public worked example is a deterministic statistical control:

```bash
python examples/tracking_od/forecast_qualification.py outputs/forecast_qualification
```

It demonstrates a nominal covariance and intentionally reports failures for
reported covariance scales of 0.25 and 4.0. The generated Gaussian records
are not trajectories and cannot validate a force model, measurement model,
real receiver, station, or external orbit product. Replace them with saved
records from the relevant OEL filter and independent holdout workflow before
making a mission claim.

This protocol preserves the distinction between a fit, a causal forecast, a
synthetic consistency check, observation-space prediction, and empirical state
accuracy. Untested horizon intervals and unavailable reference evidence remain
open for the release qualification record.
