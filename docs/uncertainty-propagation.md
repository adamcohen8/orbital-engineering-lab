# Shared uncertainty propagation

`sim.estimation.uncertainty_propagation` is the v1.7 typed boundary for
carrying uncertainty from measurements and models into a forecast.  It is an
adapter, not a second dynamics or estimator implementation.  The numerical
owners remain:

- `forecast_verification.joint_innovation_covariance` for a linear joint
  measurement covariance;
- `forecast_verification.joint_innovation_covariance_from_initial_partials`
  when derivatives already include propagation from the fit epoch;
- `nonlinear_covariance` for STM, scaled unscented, and seeded Monte Carlo
  state transport;
- `predictive_distribution` for Gaussian and supported multivariate Student-t
  predictive scoring; and
- `process_noise_calibration` for physically named process-noise models and
  disjoint training/confirmation calibration.

## Source ledger

Create an `UncertaintySource` for each contribution.  Its `source_id` is the
identity used for anti-double-counting, while `kind`, `scope`, `treatment`,
`distribution`, `provenance`, and `dependencies` explain what it means.  The
covariance can be one matrix or a stack of one matrix per process epoch.
Supported treatments are `estimated`, `assumed`, `alternative`, and
`numerical`; they are labels, not automatic probability weights.

```python
from sim.estimation.uncertainty_propagation import (
    UncertaintyLedger, UncertaintySource, propagate_linear_uncertainty,
)

ledger = UncertaintyLedger((
    UncertaintySource(
        "fit-state", "state", state_covariance,
        scope="initial_state", treatment="estimated", provenance="OD fit v3",
    ),
    UncertaintySource(
        "process", "environment", process_covariance_by_epoch,
        scope="process", treatment="assumed", provenance="calibration profile",
    ),
    UncertaintySource(
        "station-clock", "measurement", measurement_covariance,
        scope="measurement", treatment="assumed", provenance="clock calibration",
    ),
))

forecast = propagate_linear_uncertainty(
    transitions=transitions, measurement_partials=partials, ledger=ledger,
    initial_source_ids=["fit-state"],
    process_source_ids=["process"],
    measurement_source_ids=["station-clock"],
)
```

Each source may be assigned to only one role in an operation.  Supplying a raw
covariance together with source IDs for that role raises a `ValueError`; this
prevents a sampled bias, clock term, or process profile from being counted
both inside an assembled covariance and again as a separate source.  Use
`ledger.block_covariance()` for differently sized state/parameter blocks and
declare cross terms with `CrossCovariance`.  A cross term is validated through
the full joint positive-semidefinite block.

## Linear and nonlinear transport

`propagate_linear_uncertainty()` preserves temporal measurement correlations
and delegates projection to the forecast-verification owner.  Use
`propagate_from_initial_partials()` when every measurement partial is already
differentiated with respect to the fit state.  That path records
`transport_already_in_partials` and does not apply another transition.

`forecast_nonlinear_uncertainty()` selects `stm`, `unscented`, or
`monte_carlo` and returns the maintained `NonlinearCovarianceForecast` with
source IDs and the ledger digest attached to its metadata.
`compare_nonlinear_uncertainty()` retains the independent seeded Monte Carlo
comparison and holdout checks.  STM results are local approximations; a
threshold crossing, reset, or multimodal hypothesis should use the bounded
nonlinear or ensemble path and retain the comparison as evidence.

## Predictive laws and evidence

`score_uncertainty_prediction()` delegates the Gaussian baseline and the
supported multivariate Student-t law.  The Student-t scale is shared across
the full innovation block; it is not a collection of independent component
tails.  The result retains the base quadratic form, the selected law, and a
score digest.

`build_uncertainty_packet()` records the ledger, forecast, score, metadata,
and a SHA-256 digest.  `verify_uncertainty_packet()` only checks that digest;
it does not execute a scenario or establish empirical calibration.

Process-noise calibration remains a separate operation.  Use
`calibrate_process_noise()` with disjoint training and confirmation arcs and
bind the resulting `process_noise_profile_digest()` before using the profile
on a fresh evaluation history.  A sensitivity sweep or a wide interval is not
evidence of a calibrated probability.  Report an unqualified interval when
independent coverage, weak geometry, deep-space behavior, or reference
dependence has not been demonstrated.

## Paired decisions

`sim.estimation.uncertainty_ensemble.compare_draws` accepts a source ledger,
sampled and analytic source IDs, and a dictionary mapping stable draw IDs to
complete vectors. Use a single coordinate order with units and upper limits
for all epochs, objects and hypotheses. An unweighted grid reports extrema.
Provide normalized nonnegative weights and their basis for a conditional
probability of any exceedance. Every stochastic source must already be in
each draw. Omitted analytic contributions and unweighted alternatives block
probability reporting. Coordinate-wise numerical bounds give lower and upper
exceedance probabilities under the assumed weights. This does not calibrate
the weights or estimate the numerical error.
