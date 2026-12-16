# Reviewing orbit uncertainty

Use this review to see how the estimated uncertainty grows, whether a
measurement geometry constrains all fitted parameters, and whether later
observations land where the forecast says they should. Run a deterministic
receiver example in a writable directory with the installed Python active.

```sh
OEL_ROOT=$(python -c 'from sim.installation.resources import resource_path; print(resource_path("docs", "tracking-od.md").parents[1])')
python "$OEL_ROOT/examples/tracking_od/covariance_diagnostics.py" outputs/receiver.json
python -m sim.review.od diagnose-covariance outputs/receiver.json --text
python -m sim.review.od diagnose-covariance outputs/receiver.json > outputs/review.json
```

The intentionally quiet synthetic observations illustrate a small-error
warning. The design describes the four unknowns of one GPS code fix.
The orbital fit has its own observability and clock model. Only the first
withheld epoch supplies measurement errors. Forecast states from the same
fit share errors.

The CLI also accepts an intact [OD review](tracking-review.md) forecast.
It checks the digest before using the marginal state samples. You will
see elapsed time and growth relative to the first supplied estimate.
Marginal residuals cannot reconstruct the joint innovation covariance.

## The inline packet

Call `sim.estimation.covariance_diagnostics.diagnose(packet)` from Python
or send the packet inline to `oel.diagnose_od_covariance.v1` through local
MCP with the applicable handling declaration. The diagnostic reads data
only. The JSON report includes the packet digest, detailed numerical
results, warnings and limits. For a two-component range example, use

```json
{
  "schema": "oel.od_covariance.v1",
  "object_id": "Synthetic range receiver",
  "innovations": [{
    "arc_id": "day-1",
    "day": "2025-06-10",
    "horizon_s": 60,
    "sample_ids": ["range-1", "range-2"],
    "innovations": [1.0, 2.0],
    "joint_covariance": [[2.0, 1.0], [1.0, 3.0]]
  }]
}
```

The joint statistic is 1.4 for two components. Its ratio to dimension is
0.7. A single block cannot establish coverage. An unusually small ratio
can arise from an overly broad forecast, shared data or a quiet sample.
A large ratio can reflect bias, a missing source of uncertainty, incorrect
correlations or an outlying measurement. Review the individual errors
and data selection before changing a model.

At least one of the following sections is required.

* **innovations** contains one vector per held-out observation block.
  Supply a unique arc ID, distinct ordered component IDs within that
  block, signed observed-minus-predicted errors and the full positive
  definite prediction-error covariance in compatible units. Include
  cross-time correlations when several observations share a fit. Keep
  different forecasting policies and horizons separate. A day is required
  for a trained model. The tool cannot verify that data were withheld.
* **forecast** is a time-ordered list from `CartesianEstimate.to_dict()`
  in one Earth-centered inertial EME2000 or J2000 frame, in km and km/s.
  Set `forecast_origin_s` on the packet to the issue time in the same
  elapsed seconds. The report gives the square root of each position
  or velocity covariance trace in SI units and the three directional
  standard deviations projected on radial, transverse and normal axes.
  These velocity components are inertial differences on the local axes.
  The position trace does not define a probability radius.
* **whitened_design** is the finite measurement Jacobian after whitening
  by the measurement covariance factor. Exclude prior rows and retain
  every fitted parameter column. The report gives column norms, singular
  values and numerical rank after column normalization. Full local rank
  does not imply a small uncertainty or global uniqueness.
* **reference** accepts a six-state comparison packet described below.

The reported probability regions test each complete vector. Their
thresholds depend on dimension. Tails and aggregate probabilities assume
the stated distribution. Coverage and aggregate dispersion also assume
independence across blocks. A warning uses a two-sided 1% level across
individual blocks by Bonferroni adjustment, separately across the three
coverage levels, and for aggregate radial dispersion. These are review
flags. Use a [frozen protocol](tracking-forecast.md) with a sampling and
power plan for a qualification decision.

## Applying a frozen measurement model

All coefficients are caller-supplied. Fit them to separate development
data. Retain the source, sensor, units and calibration period with the
study. The review requires observation dates after the model's last
training date.

For GNSS code, the optional top-level `receiver` contains `training_end`
as an ISO date and `parameters` from
`GNSSSignalQualityModel.to_mapping()`. Supply an `s2w_dbhz` dictionary
on each innovation block keyed by its GPS signal IDs, with values in dB-Hz.
Use metres for code errors and square metres for covariance. The review scales the full
baseline covariance, adds a shared receiver variance to every code/code
entry and adds a band-specific variance to each code diagonal. S2W is
reported at receipt. The result is conditional on that observed quality.
Use a preselected sample and the all-signal model in review.

To change the actual fit, pass a model explicitly to
`sim.estimation.gnss_od.recover(..., signal_quality_model=model)`.
This changes acquisition and update weighting. It needs its own validation.
Do not apply the same calibration again to the resulting forecast.

For a multivariate Student t prediction, add an optional top-level
`model` with `nu` greater than two, positive `shape_multiplier` and
`training_end` as an ISO date. For example, a shape multiplier of 0.8
and ten degrees of freedom preserve the original covariance. For base
covariance S and multiplier a, the predicted covariance is
aνS/(ν−2). The squared error in the base metric follows a times the
dimension d times an F(d,ν) variable. The diagnostic uses that law for
joint regions. The reported NIS uses the actual covariance. The aggregate
radial check maps the individual probabilities to chi-square quantiles
before summing. One random scale applies to a whole block.

## Six-state comparisons

Build a `StateReferenceContract` with the Earth inertial axes, origin,
epoch anchor and scale, source identifier, SHA-256, independence basis
and cross-covariance convention. Use `contract.to_dict()` and keep the
digest from a trusted source. A standalone reference section contains
`contract`, optional `contract_sha256` and `records`. Every record
repeats the contract's frame, origin, time, source, independence basis,
state order and units. Supply distinct `member_id`, `independent_unit_id`
and `arc_id`, elapsed `epoch_s`, positive `horizon_s`, `estimate`,
`reference`, `estimate_covariance`, `reference_covariance` and
`estimate_reference_cross_covariance`. All records must use one horizon.
Use native Cartesian km and km/s and their covariance products.

For a single paired forecast, supply `reference` with `contract` and
`record` alongside the trajectory and `forecast_origin_s`. The record
must match the epoch, forecast lead, metadata, state and covariance.
The effective error covariance is the sum of the two covariances minus
the cross block and its transpose. A zero cross block needs explicit
justification. Unknown dependence prevents an independent-state claim.
The report cannot authenticate provider data or prove independence from
identifiers. Keep position-only orbit agreement and observation-space
calibration separate from state accuracy.


### Checking position and velocity together

For each fixed lead the population report includes separate position and
velocity NEES, each using its marginal covariance. The full six-state score
includes the position–velocity block. A second check whitens each six-state
error by its own lower Cholesky factor and tests all six component energies
and all 15 off-diagonal pairs. This can detect incorrect coupling even when
the total NEES is unchanged. The pair statistic is the cosine between two
columns of whitened errors, with zero as the specified mean. Under independent
zero-mean Gaussian errors its square follows Beta(1/2, (n−1)/2).

The shape check divides the specified significance level by 23 tests
(two marginal energies, six whitened energies and 15 pairs) and the declared
family count. It supplements the separate coverage and bias tests. One pair
of states produces a single score. Population consistency depends on the
declared independent units and the reference contract.

### Curved forecast errors

An elongated orbital distribution can bend away from a Cartesian
ellipsoid. A small difference in the overall position RMS can coexist
with a large error in a tightly constrained combination of position and
velocity. Use the local curvilinear score alongside the Cartesian score
when a reference is available.

```python
from sim.estimation import curvilinear_forecast_error

error, covariance = curvilinear_forecast_error(
    estimate, reference, effective_error_covariance
)
```

Supply simultaneous inertial Cartesian states in km and km/s. Include
reference uncertainty and dependence in the effective error covariance.
The forecast defines the radial, in-track and cross-track (RIC) directions.
The function returns the negative of the reference's curvilinear offset
from the forecast. The last three entries are rates in the rotating
fixed-plane frame. They differ from the inertial velocity differences
projected into RTN in the growth table. The covariance is the local
linear projection at the forecast. No scale factors are fitted.

This chart requires a positive definite covariance, a reference on the
forward hemisphere, and local three-sigma position widths below the
forecast radius. It cannot describe phase wrapping. An unavailable
curvilinear score leaves the Cartesian assessment in place. Agreement
under one coordinate convention does not establish agreement in another.

## Separating force error from forecast uncertainty

A systematic error in acceleration can move the center of a forecast. White
acceleration noise increases its spread. Use different tests for the two
effects. Report physical RMS alongside normalized errors and containment.
A larger covariance can improve containment while the trajectory gets worse.

### Empirical acceleration in a moving frame

For a fixed-step, six-state `AugmentedONPDynamics` with no events or
controls, use radial, transverse and normal (RTN) components. Supply
`state` in km and km/s. The transverse direction follows the orbital
plane and is perpendicular to the radius. A positive component points
along increasing orbital angle.

```python
import numpy as np

# orbit is the configured six-state AugmentedONPDynamics.
forecast, phi, G, kernels = orbit.predict_rtn_response(state, time_s, duration_s)
# q is a length-three vector of independent white densities in km²/s³.
# B is the 3×3 covariance of an unknown constant RTN acceleration in km²/s⁴.
Q = np.einsum("i,ijk->jk", q, kernels)
P = phi @ initial_covariance @ phi.T + Q + G @ B @ G.T
# For a nonzero estimated mean acceleration, reintegrate with that term.
adjusted = orbit.with_rtn_acceleration(mean_acceleration_km_s2)
corrected_state = adjusted.propagate_mean(state, time_s, duration_s)
```

The expression for `P` assumes independent initial, white and constant
errors. The unit kernels replace the ordinary prediction noise. Adding
both would double-count that uncertainty. Recompute the response on
`adjusted` to linearize about the corrected trajectory. The empirical term
can represent several missing effects and does not identify a physical
drag coefficient.

When joining intervals, propagate the earlier sensitivity before adding
the next one, `G = phi2 @ G1 + G2`. Form the constant-error covariance only
after this composition. For independent increments use
`Q = phi2 @ Q1 @ phi2.T + Q2`. The constant and white terms have different
time dependencies. Check step refinement and compare the linear correction
against direct ONP propagation before relying on a long forecast.

### Forecast intervals with missing laser observations

Where the pooled SLR solver is available, `SlrPooledCovariance` accepts an
optional positive `forecast_process_multiplier`. Its default is one and is
omitted from legacy calibration records. It scales the full covariance
from the independent acceleration increments after the final fitted range.
The fitted orbit, fit-time process noise, station errors, sampling terms
and range predictions stay fixed. Include every date used to estimate
the multiplier in the calibration training boundary, including the dates
of later ranges used for tuning. Confirm on subsequent dates.

For different numbers of ranges on different dates, call
`calibrate_process_noise(..., variable_joint_blocks=True)` with one
`CalibrationArc` per date. Pass one row containing that date's innovation
vector, with its full covariance and component matrices. Use the retained
forecast uncertainty as the baseline and the projected post-fit process
term as the component to fit. The report preserves each block dimension.
Mixed dimensions have no common vector of whitened coordinate means.
An improvement in predictive likelihood alone does not establish coverage.
