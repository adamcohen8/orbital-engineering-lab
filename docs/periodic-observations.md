# Native cislunar observation comparisons

`sim.orbint.periodic_observations` is the O5 boundary for cislunar structure
inference. The structure fitter produces Cartesian predictions in the
Earth–Moon barycentric rotating frame. This module projects those predictions
into a declared scalar observation schedule and scores a sealed confirmation
arc against every frozen candidate, including the free Cartesian state.

The schedule contains one explicit observer state for each epoch, a row for
each native component, a full positive-definite covariance in row order, and a
matched-fidelity declaration. The first supported components are `range_km`
and `range_rate_km_s`. Range rate is the radial component of relative velocity
in the declared rotating frame. The operator never treats a range as a
three-dimensional position.

```python
from sim.estimation.augmented_dynamics import canonical_digest
from sim.orbint.periodic_observations import (
    compare_periodic_observations,
    issue_periodic_observation_predictions,
    make_periodic_observations,
)

schedule_pin = canonical_digest(schedule)
issue = issue_periodic_observation_predictions(
    fit, schedule, fit["sha256"], schedule_pin
)
observations = make_periodic_observations(
    schedule,
    delivered_values_by_measurement_id,
    schedule_pin,
)
result = compare_periodic_observations(
    issue, observations, issue["sha256"], observations["sha256"]
)
```

The issued packet records the complete candidate set and the exact native
operator. Comparison requires the issued arc identity, fidelity, and exact
measurement order so every residual stays aligned with its covariance row.
A candidate with a Cartesian prediction covariance gets that
uncertainty projected through the range Jacobian and added to the measurement
covariance. If the fit has no state covariance, the result says that its score
is conditional on the candidate state. Every candidate uses the same native
schedule and measurement covariance family, while candidate-specific state
uncertainty remains visible in its score.

Issuance stays `review_required` unless a fitted `free` Cartesian candidate and
at least one structural candidate both produce valid native predictions. This
keeps the structural result tied to the requested free-state forecast control.

The result reports normalized whole-arc Gaussian scores, NIS and upper-tail
adequacy, alternatives inside the declared score margin, and the signed gain
over the free-state candidate. `best_tested` records the highest score even if
that candidate fails absolute adequacy. `best_adequate` records the highest
scoring candidate that passes the tail gate. `strongest_structure` is the
highest-scoring constrained candidate, and the signed gain always compares it
with free Cartesian OD. `supported_within_model_set` means the best tested
candidate is adequate and the adequate set has one member. `ambiguous`,
`free_state_preferred`, and `no_supported_hypothesis` remain valid outcomes.
None of these dispositions establish recurrence outside the tested horizon or
operator intent.

This is a deterministic public-core synthetic comparison. It does not yet
qualify external ephemeris histories, light-time corrections, station clock
models, or a multi-trajectory blind population. Those must be added as
separate fidelity owners before a scientific qualification claim.
