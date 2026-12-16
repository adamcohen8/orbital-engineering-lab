# Covariance degradation and recovery

`sim.estimation.covariance_degradation` is the v1.6.0 owner for a bounded
tracking-OD degradation study. It keeps the truth propagation, estimator
propagation, measurements, covariance history, holdout forecast, and
physical-limit result in one inspectable packet. The owner is diagnostic: an
arc or a small campaign is not a covariance qualification or an operational
accuracy claim.

## Study contract

`CovarianceDegradationCase` declares the failure envelope rather than hiding
it in a scenario fixture:

* `outage_intervals` suppress all observations in explicit half-open time
  intervals;
* `station_failure_intervals` suppress observations for named stations;
* `clock_failure_start_s`, `clock_bias_s`, and `clock_drift_s_per_s` apply an
  explicit timestamp bias to the truth measurement after the failure epoch;
* `maneuver_time_s` and `maneuver_delta_v_km_s` declare the commanded impulse;
  `maneuver_execution_covariance_km2_s2` and
  `maneuver_state_cross_covariance` retain execution-error uncertainty and its
  state cross terms in OEL's augmented state;
* `force_truth_model` and `force_estimator_model` select the native two-body
  or J2 OEL propagation path, so model mismatch is visible in the report; and
* `position_limit_m`, `covariance_3sigma_limit_m`, and
  `recovery_consecutive_samples` define the physical breach/recovery rule.

The cross covariance is validated when the case is built and again against
the supplied initial state covariance before an augmented run. This prevents
an invalid joint prior from being silently projected into a usable-looking
filter.

## Native propagation and OD

`run_covariance_degradation` propagates a separately generated truth arc with
OEL's `OrbitPropagator`. A maneuver case uses OEL's
`AugmentedONPDynamics` and its named execution-error slots. The estimator
uses the same OEL propagation family selected by the case, or a deliberately
different family for force-model mismatch. Measurements are normalized by
`ingest_observations` and processed by OEL's sequential EKF/RTS owner through
an explicit Cartesian measurement model. The model is full ECI position and
velocity for this study; it is not a shortcut for a production station
measurement model.

Unavailable rows remain in the observation ledger with
`measurement_available: false`, station/outage flags, and a clock offset.
Their update is predict-only through an exact zero-information dummy
measurement: the measurement Jacobian and residual are zero and the dummy
unit covariance leaves the state and covariance unchanged. This preserves the
normal propagation path without allowing a finite ``large R`` approximation to
leak information at machine precision. The rows are marked
`measurement_update_mode: predict_only_zero_information` and are not counted
as successful measurements in `availability_summary`.

The report retains both `filtered_state`/`filtered_covariance` and
`smoothed_state`/`smoothed_covariance` for every fit row. The holdout begins
strictly after the last fit epoch. Its filtered and smoothed terminal states
are forecast with OEL's public sequential covariance-prediction owner and the
same estimator process-noise configuration; the forecast STM is evaluated
from the state at the start of each interval. Truth holdout rows are generated
independently of the estimator and the report stores realized position error
beside predicted three-sigma position uncertainty.

## Breach and recovery

For each of the filtered and smoothed tracks, a row breaches when either the
realized position error exceeds `position_limit_m` or the largest principal
position three-sigma value exceeds `covariance_3sigma_limit_m`. The packet
records the first tested breach, the first run of the required number of
consecutive non-breached samples, the status (`never_breached`, `recovered`,
or `never_recovered`), and the final tested epoch. Fit and holdout rows are
included, so a case that never recovers remains visibly unresolved instead of
being dropped.

## Example

The public-safe example runs nominal, outage/station/clock degradation, force
model mismatch, and maneuver/cross-covariance cases with deterministic native
truth and measurement draws:

```bash
source .venv/bin/activate
python examples/tracking_od/covariance_degradation.py
```

To retain a private receipt for review, pass an empty or absent destination:

```bash
python examples/tracking_od/covariance_degradation.py \
  --output-dir CODEX.local/v160-covariance/degradation
```

The example does not invent actual errors. It propagates the truth with OEL,
runs the OEL estimator, and scores a separate future holdout. A receipt is
diagnostic evidence only; population coverage, station calibration, clock
performance, force-model adequacy, and recovery guarantees remain open until
an independent qualification campaign is completed.

Execution error occupies three velocity-correction slots in the joint prior.
The impulse maps their covariance and state correlations into velocity once.
The augmented propagator carries the same declared white acceleration
spectral density through the event. The maneuver study rejects a Cartesian
random-walk policy because its augmented dynamics require white acceleration.
