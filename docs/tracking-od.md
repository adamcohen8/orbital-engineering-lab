# Tracking orbit determination

Use the [v1.6.0 guide](tracking-qualification.md) to choose a study and
interpret its validation limits. For a first fit, follow the
[tracking walkthrough](tracking-operations.md#reproduce-a-tracking-study).

Run `python -m sim.review.od examples` to locate the installed examples and
guides. Start with [reviewing an issued forecast](tracking-review.md) for
a complete example of validating, fitting, filtering, smoothing and comparing
orbit estimates. The individual workflows have different evidence limits.
To hand a study to another engineer, follow the
[executable study guide](executable-receipts.md) to package the YAML and inputs
and verify the regenerated review store.

| Task | Entry point | Evidence boundary |
| --- | --- | --- |
| Initialize from sparse optical directions | [Optical recovery](tracking-optical-recovery.md) | Score future directions separately and retain competing solutions |
| Combine spacecraft, state and clock parameters | [Joint estimation](tracking-joint-estimator.md) | Explicit state layout, measurement model, event and process assumptions |
| Predict a signal between moving endpoints | [Deep-space tracking](tracking-deep-space.md) | Specify common time, frame, turnaround, integration and corrections |
| Estimate a Mars orbit | [Mars tracking](tracking-mars-od.md) and [MRO admission](tracking-mro.md) | Distinguish synthetic estimation and archive decoding |
| Recover a Sun-centered trajectory | [Heliocentric estimation](tracking-heliocentric.md) | Preserve alternative branches and per-sample encounter times |
| Estimate a cislunar pair | [Circular dynamics](tracking-cr3bp-dynamics.md), [joint recovery](tracking-cislunar.md) and [model comparison](tracking-cislunar-model-comparison.md) | Separate relative from absolute observability and model mismatch from estimation error |
| Change origin and preserve uncertainty | [Estimate handoff](tracking-estimate-handoff.md) and [six-phase continuity study](tracking-earth-mars.md) | Separate coordinate continuity, estimator restart, and trajectory accuracy |
| Review forecast uncertainty and observability | [Covariance diagnostics](tracking-covariance-review.md) | Check joint measurement coverage separately from state accuracy |
| Score forecast errors by horizon | [Endpoint and interval metrics](tracking-forecast-verification.md), [qualification](tracking-forecast.md) | Repeated epochs on one trajectory belong to the same sampling unit |
| Compare uncertainty to realized errors | [Independent OD trials](tracking-od-trials.md) and [coverage tests](tracking-covariance-coverage.md) | Score each horizon separately and distinguish synthetic truth from reference agreement |
| Calibrate process noise | [Stochastic models](tracking-process-noise.md) | Fit on development arcs, then freeze the profile for independent confirmation |
| Refit a GNSS receiver with calibrated ONP process noise | [Precision GNSS](tracking-process-noise.md#precision-gnss-receiver-forecasts) | Keep the profile frozen and score untouched future epochs |
| Propagate nonlinear uncertainty | [Cislunar comparison](tracking-nonlinear-covariance.md) | Compare the transition matrix and sigma points to independent simulated outcomes |
| Measure tracking loss and recovery | [Outage and mismatch tests](tracking-covariance-degradation.md) | Track error and formal uncertainty through each event |
| Select tracking passes | [Network design](tracking-network.md) | Confirm a frozen choice against fresh data before recommending an outage limit |
| Evaluate an imaging decision | [Filtered handoff](tracking-imaging-handoff.md) | Distinguish physical visibility and pointing based on available knowledge |

## CCSDS TDM

OEL provides a bounded public workflow that turns one CCSDS Tracking Data
Message (TDM) into normalized measurements, a batch orbit solution, and
separate fit and holdout evidence. It is an inspectable engineering workflow,
not a general TDM implementation or operational orbit-determination system.

## Quickstart

Inspect the supplied TDM before estimation:

```bash
python -m sim.tracking_od inspect-tdm \
  examples/tracking_od/public_reduced_geometric_azel_range.tdm
```

Exercise deterministic semantic parsing and canonical serialization:

```bash
python -m sim.tracking_od roundtrip-tdm \
  examples/tracking_od/public_reduced_geometric_azel_range.tdm \
  /tmp/oel-canonical.tdm
```

Fit the declared arc and predict the retained holdout:

```bash
python -m sim.tracking_od fit \
  examples/tracking_od/public_reduced_geometric_azel_range.tdm \
  examples/tracking_od/public_tdm_fit_holdout_problem.json \
  --output-dir outputs/public_tdm_fit_holdout
```

The command writes `tracking_od_evidence.json` in the output directory and
prints the evidence with its path. The packet binds the problem, source TDM,
normalized dataset, estimator result, holdout prediction ledger, and
generated artifacts by digest.

## Precision Cartesian OD with ECOM2

The experimental precision Cartesian OD workflow uses the Python API in
`sim.tracking_od` to fit Earth-centered observations with ONP. Build the native orbit extension from
[this source tree](native-source-build.md) so the extension advertises
`ONP_ECOM2_VERSION = 1`.

Construct a `PrecisionOrbitModel` with `radiation_model="ecom2"`, an
absolute UTC Julian date, a trusted normalized gravity table in HPOP-style
GGM03 row format, and a trusted EOP file covering the arc. Pass forward sample
times in seconds and EME2000 positions in km to `fit_precision_orbit`. It
also accepts EME2000 velocities in km/s. The fit estimates the initial state
and seven solar radiation pressure coefficients from those observations.
Use `predict_precision_orbit` to forecast from the fitted state and fixed
coefficients. For direct prediction with known coefficients, pass them to
`PrecisionOrbitPredictor.predict` as `ecom_coefficients_km_s2` and set the
cannonball SRP parameter to zero. Supply the coefficients in the order
`D0, Y0, B0, D2c, D2s, B1c, B1s`, in km/s² at one astronomical unit.

Reproduce the force parity and synthetic fit checks from a source checkout:

```bash
python -m pytest sim/tests/test_ecom.py sim/tests/test_precision_od.py
```

The synthetic tests check force arithmetic, recovery, and fixed-coefficient
prediction. Empirical accuracy for a given spacecraft depends on its tracking
data, fitted arc, and force inputs. See the [published ECOM2 model
description](https://doi.org/10.1007/s00190-020-01342-2).

## Supported Public Profile

The `oel.ccsds-tdm-kvn.v0.1` parser accepts a deliberately narrow subset of
CCSDS 503.0-B-2 Technical Corrigendum 1:

- TDM version 2.0 KVN with printable ASCII and bounded input size;
- UTC epochs and sequential `PATH = 2,1` segments;
- one station as `PARTICIPANT_1` and one tracked object as `PARTICIPANT_2`;
- `ANGLE_TYPE = AZEL`, where `ANGLE_1` is azimuth and `ANGLE_2` is elevation
  in degrees; and
- unambiguous one-way `RANGE` with `RANGE_UNITS = km` and
  `RANGE_MODULUS = 0`.

The reduced-geometric profile accepts only receive-referenced timetags when
`TIMETAG_REF` is present, only `DATA_QUALITY = VALIDATED` when data quality is
declared, and only `CORRECTIONS_APPLIED = YES` when correction disposition is
declared. `CORRECTION_*`, transmit-referenced timetags, raw/degraded quality,
extra participants, duplicate keyword/timetag pairs, and non-chronological
data records fail closed.

The workflow requires the problem file to declare
`measurement_semantics = "reduced_geometric"`. This is an analyst assertion
that range and angles are already compatible with OEL's instantaneous
geometric measurement model. Parsing does not silently treat raw radiometric
observables as geometric values.

For this reduced profile, TDM XML, Doppler, frequency, phase, RA/Dec and other angle conventions,
multi-way or ambiguous range, light-time and media corrections, clock or
transponder calibration, association, and custody fail closed or remain out of
scope. Unsupported metadata and observable keywords are rejected rather than
discarded.

## Problem Contract

`oel.tracking_od_problem.v1` requires:

- one tracked `object_id` matching TDM `PARTICIPANT_2`;
- one or more WGS84 station locations matching TDM `PARTICIPANT_1` values;
- a six-component ECI Cartesian initial state in km and km/s;
- an explicit UTC initial-state epoch that exactly matches the first retained
  measurement, `initial_state_frame = "ECI"`, and
  `frame_model = "simple_gmst"`;
- positive angle and range standard deviations;
- explicit, positive fit and holdout durations; and
- bounded two-body propagation, with optional J2, plus declared least-squares
  settings.

The problem schema is closed and type-strict: unknown fields, string-valued
booleans, and other implicit JSON coercions are rejected. The public workflow
limits a problem to seven days and 200 estimator function evaluations. It uses
the existing OEL ground batch least-squares estimator; the TDM layer is an
interchange and evidence boundary, not a second estimator.

## Evidence And Interpretation

The output directory contains:

- `canonical_input.tdm`, preserving supported semantics in canonical KVN;
- `normalized_tracking_dataset.json`, with source keywords, station metadata,
  component uncertainties, and content identity;
- the estimator JSON and Markdown reports, residual CSV and plot, fitted state
  packet, and read-only review database; and
- `tracking_od_evidence.json`, with artifact receipts, solver convergence,
  covariance, quality gates, fit metrics, and holdout metrics.

The holdout ledger is produced by fresh OEL dynamics propagation of the fitted
state at withheld epochs. Holdout measurement residuals are the primary
predictive evidence. They are not state-error truth unless an independent
truth trajectory is also available, and the returned local covariance is not
a calibrated predicted-orbit-accuracy claim.

Calendar and ordinal CCSDS epochs use the shared OEL frame/time parser. The
normalizer retains a TAI-second epoch identity before scalar Julian-date
conversion so distinct microsecond records remain distinct. Fit uses the exact
declared boundary (`time_s <= fit_duration_s`); any later record is holdout.
Evidence binds the state epoch, ECI label, resolved frame model, and frame
provenance alongside the covariance.

## Validation Without Paid Services

The public acceptance suite does not require STK, ODTK, or another paid
service. It validates each layer separately:

1. Parser fixtures exercise the CCSDS KVN structure, units, epoch bounds,
   comments, canonical round-trip, source digest, malformed records, and
   fail-closed unsupported observables.
2. Independent geometry checks use ERFA GMST plus separately implemented
   WGS84/ENU equations and an analytic circular orbit. These checks do not call
   the estimator's measurement-prediction path.
3. A deterministic synthetic TDM starts from a perturbed prior and must recover
   the known state while keeping fit and untouched holdout rows distinct.
4. Boundary tests prove that microsecond epoch identity is retained and that a
   record after the exact fit boundary cannot enter the fitted objective.
5. Existing estimator tests cover residual ledgers, observability, covariance,
   rejection behavior, and non-convergent or invalid inputs.
6. The generated public export reruns the workflow so omitted private modules
   or accidental boundary dependencies fail before release.

These checks establish the bounded parser, measurement geometry, estimator
integration, evidence provenance, and exported installation. They do not
validate raw radiometric reduction, operational calibration, or general TDM
coverage.

## Reduced ground and optical tracking

The experimental local tracking workflow takes reduced ground azimuth, elevation,
range and range-rate or optical right ascension and declination observations.
Declare the measurement units, epoch, frame, prior state and covariance, and
the fit and holdout windows. The EKF and RTS smoother use the fit observations.
The workflow predicts the held-out observations and records residuals, innovation
statistics, covariance, and source receipts.

```bash
python -m sim.pro_tracking_od validate examples/tracking_od/synthetic_optical_holdout.json
python -m sim.pro_tracking_od run examples/tracking_od/synthetic_optical_holdout.json --output-dir outputs/synthetic_optical_od
python -m sim.pro_tracking_od replay outputs/synthetic_optical_od
```

The same command exposes `validate-continuous`, `batch-continuous`,
`run-continuous`, and `replay-continuous`. This experimental workflow uses
the `oel.tracking_od_continuous.v1` problem contract and one trusted passive
ONP scenario. It supports declared augmented parameters, frozen holdout
evaluation, and appending new closed epochs with the same model and retained
history. Use `--help` for the command arguments. For relative state
measurements, the Python entry point is
`SimulationWorkspace.run_integrated_relative_od`.

The precision OD Python package exposes formal covariance forecasts and
precision SLR measurement models. These workflows require the caller's
source-bound observations, station data, and model inputs. Use the synthetic
cases below to check the published numerical and replay contracts.

### Inspect a measurement before an update

For the continuous Earth workflow, use
`sim.tracking_data.prepare_reduced_tdm_rows` for the reduced AZ/EL and
range profile or `sim.pro_tracking_od.slr_inputs.prepare_slr_rows` for CRD
normal points. Supply the returned `rows` as `measurements`, retain the
`source` receipt in `sources` and use the matching initial epoch. Each
normalized row carries a digest. Regenerate rows from the source after an
input change. File and record digests detect changes to retained inputs.
They do not establish who supplied them.

Given a continuous OD problem, inspect the first simultaneous group at the
initial state using the same model that the batch and sequential solvers use.

```python
from sim.pro_tracking_od.continuous import validate_problem

rows, groups, dynamics, model, duplicates = validate_problem(problem)
state = problem["initial_state"]
evaluation = model.evaluate(groups[0], state)
print(evaluation["order"], evaluation["innovation"])
print(evaluation["records"][0]["corrections"])
predicted_native = model.simulate(groups[0], state)
```

- `simulate` returns noiseless native values for the supplied observation
  template. `inspect(row, state)` retains rejected input and a reason.
  Estimation rejects invalid input. Use the [radio model](#radio-range-and-integrated-doppler)
  for finite counts. Carrier phase requires a dedicated model. Neither enters as a geometric rate.
- Innovations are observed minus predicted. Azimuth and right ascension
  differences wrap in degrees. Positive geometric range rate means receding.
  A positive clock offset advances the observation epoch. A positive range
  bias increases the prediction. The correction ledger identifies modeled,
  previously applied and unmodeled effects. Missing source metadata stays
  unknown.
- Laser fits use one-way equivalent km. Multiply by `2/c` with `c` in km/s
  to obtain round-trip seconds. For diagonal unit scaling `D`, the native
  Jacobian is `D H` and covariance is `D R Dᵀ`, including cross terms.
  See `order`, `native_order` and `parameter_order` before using matrices.
  Rows at a common epoch need a joint covariance or explicit independence.
- Successful batch reports contain `measurement_evidence.fit`. Continuous
  reports contain `measurement_evidence.prior` with the update decision.
  Both separate `measurement_evidence.holdout` from fitted data.
- Split estimation arcs at UTC leap seconds. Reduced TDM normalization
  retains elapsed SI time across a leap, but scalar UTC Julian dates cannot
  represent the leap instant. Ground and laser paths crossing a declared
  dynamics discontinuity are rejected. Radio counts can include known impulses.

Run `python -m pytest -q sim/tests/test_tracking_measurement_evidence.py`
for both synthetic migrations. The short laser case uses a deliberately
broad uncertainty floor and has weak geometry. It tests numerical continuity
only.

## Combining measurements and diagnosing errors

Run the synthetic Earth example with Python from the repository root.

```sh
python examples/tracking_od/mixed_tracking.py mixed.json
python -m pytest -q sim/tests/test_mixed_tracking.py
```

The example combines two optical sites, ground range and elevation,
laser flight times and GPS code for one spacecraft. The laser and GPS
epochs alternate. The station starts with 25 m of range bias, growing
at 0.08 m/s. The GPS receiver starts with a 120 m clock bias growing
at 0.05 m/s. The simple Earth rotation, fixed synthetic transmitters
and unmodeled laser corrections limit this to a numerical control.

Use `mixed_problem("position")` to solve the receiver position separately
at each GPS epoch. Pass either problem to `fit_tracking_batch` or
`run_continuous_tracking_od`. Supply the six Cartesian components at
the initial UTC epoch, followed by the parameter values in declared
order. The sequential filter requires an initial covariance. Batch uses
it for scaling and adds it to the objective only with
`batch_policy.use_initial_prior=true`. A local fit needs a viable starting
orbit. Use the existing angles or range initial orbit determination
routes when their geometry permits, or an independent orbit prior.
The dedicated laser acquisition route consumes a disjoint, unedited
prefix. A prior can stabilize an underdetermined fit. Check data rank
and parameter correlations before interpreting the resulting estimate.
Tracking uses a relative singular-value threshold of 1e-8 on the
scaled finite-difference Jacobian for both batch rank and covariance.
The filter also applies an absolute floor of 0.001 in prior-sigma units.

### Time, dependence and selection

Use a common inertial frame and elapsed SI seconds. Equal tags form a
single update in lexicographic measurement ID order, then component
order. Supply `epoch_covariances` in fit units in this order for the
complete block before any edits. Otherwise declare
`independent_measurements=true` for conditionally independent row errors.
A supplied block takes precedence. Row removal takes a principal
submatrix. Each weight multiplier w scales the corresponding covariance
row and column by 1/sqrt(w). Shared clocks, station offsets and their
initial cross-covariances carry dependence across epochs. Avoid adding
the same effect to both the state and the observation covariance.

For mixed GNSS, use `precise_input` from `sim.estimation.mixed_gnss` to
freeze a precise product in `gnss_product`. Use a normalized GPS-time
`observations` epoch as `receiver_epoch` on each `kind="gnss"` row.
Declare `station_id` for the receiver, clock-corrected tags, and one
`mode` per epoch. In `code` mode, GPS and Galileo code uses receiver
clock bias in meters and a Galileo offset for mixed systems. In
`position` mode OEL recomputes the position and its full ECEF covariance
from those codes. Reused receiver tags or source records fail validation.
A separate PV row needs an explicit `independent_of_gnss=true` declaration.
This path is retrospective. Use the dedicated GNSS workflow for
broadcast products, phase arcs and clock resets.

The optional `editing` policy is fixed before fitting. For example,

```json
{
  "rules": [
    {"id":"fault", "match":{"quality":"bad"}, "action":"reject", "reason":"invalid return"},
    {"id":"check", "match":{"station_id":"C","pass_id":"early"}, "action":"predict_only", "reason":"check withheld site"},
    {"id":"cloud", "match":{"signal_id":"optical","start_s":80,"stop_s":100}, "action":"downweight", "weight":0.25, "reason":"twice the angular sigma"}
  ],
  "elevation":{"minimum_sine":0.2, "exponent":1, "components":["range_km"]}
}
```

The first rule matching all fields wins. Time endpoints are inclusive.
Selectors also accept `measurement_id` and `kind`. Use explicit named
`quality`, `pass_id` and `signal_id` labels for custom categories.
Default signals use the observable, measurement kind or GNSS mode and
code pair. Unmatched rows default to `keep`. Use `exclude` to omit a row
by design and `reject` for a quality failure. Both retain the decision.
`predict_only` scores a row without updating the state or inserting a
fit integration boundary. No rule can promote a holdout row. Ground
sigma scales by the inverse of the floored absolute sine of observed
elevation raised to the given exponent. Missing elevation leaves
sigma unchanged. The sequential innovation gate acts on the entire
retained epoch. Batch robust loss acts on whitened components in order.
Set `batch_policy.robust_loss` and `robust_f_scale` before fitting.
Combining robust loss with a parameter prior is unsupported.

### Parameters and diagnosis

Bind each measurement parameter to a station or receiver. Use
`range_bias` (km), `range_drift` (km/s), `clock_offset` (s),
`clock_drift` (s/s), `ra_bias` or `dec_bias` (degrees),
`gnss_clock` or `inter_system_bias` (m), and `gnss_drift` (m/s).
Range and optical terms may also specify a `pass_id`. A drift integrates
into a matching nondecaying offset. Its initial value refers to the
state epoch, even if the pass begins later. Sequential OD supports
`constant`, `random_walk` and `gauss_markov` models with continuous
spectral density and, for the latter, a positive correlation time.
Batch supports deterministic offsets and rates. With `estimate=false`
the filter carries the uncertainty and cross-covariances as a consider
state. Batch fixes the corresponding initial value.

For source-bound CRD normal points, `bind_slr_session_noise` in
`sim.pro_tracking_od.slr_inputs` converts an offset-only `SlrSessionNoise`
policy into independent mean noise and a shared parameter per fit
session. Explicitly enable the initial prior for nonzero session sigma.
Use the precision laser workflow for session drift or separate forecast
sessions.

Inspect `tracking_audit.rows` for each distinct ID and
`duplicate_rows_ignored` for repeated deliveries. The audit retains
original and effective sigmas, relative weights, decisions and residuals.
Fit and holdout summaries group by station, pass, signal and elevation.
The first discrepancy marks a joint gate failure or a component reaching
three marginal sigmas. Filter innovations use the full predicted
measurement variance. Batch residuals use measurement noise alone.
Robust weights are reported separately because whitening can mix sensors.

Use `compare_tracking_refits(problem, fix=["bias_A"], withhold=["C"],
toggle_prior=True)` from `sim.pro_tracking_od.batch` to repeat the fit
with one change at a time. Inline radio counts also support
`interval_offsets_s=[-1]`. The comparison uses the same original fit
rows, including directions predicted at the withheld station. Compare
marginal RMS, orbit shifts and data rank. A better score alone cannot
identify a physical cause. Rank deficiency or near-perfect correlation
withholds attribution. No trial is automatically applied.

## Maneuver tracking and solution revisions

The optional `maneuver_control` object enables command-aware Earth OD
under the existing continuous problem schema. Without this object the
passive append rules still apply. The scenario supplies the force model
and a passive flight-software stack. Only the supplied command history
drives the maneuver terms. No controller or fuel model runs.

Generate a two-station synthetic arc and save the first solution.

```sh
python examples/tracking_od/maneuver_tracking.py arc.json
python -m sim.pro_tracking_od validate-continuous arc.json
python -m sim.pro_tracking_od run-continuous arc.json --output-dir arc-history > initial.json
python -m sim.pro_tracking_od issued-continuous arc-history --index 0 > issued.json
```

The example includes two impulses, two successive acceleration commands
during a gap from 75 s to 150 s, and four withheld epochs. It generates
observations using direct ONP propagation with the executed commands.
The estimator starts with nominal commands and uncertain corrections.
Use a new output directory per independent study.

### Command and state conventions

```json
{
  "schema": "oel.tracking_maneuvers.v1",
  "lag_epochs": 2,
  "commands": [
    {"id":"first", "time_s":60, "delta_v_eci_km_s":[0,0.001,0],
     "correction_slots":["first_x","first_y","first_z"]},
    {"id":"finite", "time_s":91, "segments":[
      {"duration_s":12, "acceleration_eci_km_s2":[0.00001,0,-0.00002]},
      {"duration_s":22, "acceleration_eci_km_s2":[0,0.00002,0.00001]}
    ]}
  ]
}
```

- Use elapsed seconds and ordered, nonoverlapping commands. Each impulse
  adds its ECI velocity change before measuring at the same epoch.
  Finite segments hold the supplied ECI acceleration on half-open
  intervals. ONP steps split at the boundaries even during a data gap.
  Place all impulses in `commands` when this mode is active.
- For an estimated correction declare three unique `execution_error`
  parameters in km/s, their initial values, steps and full covariance.
  List the names in ECI x, y, z order. An impulse applies the entire
  correction at its epoch. A finite burn distributes the vector uniformly
  over the full burn duration as an additive acceleration. Each slot
  becomes eligible for updates at command start and remains available
  afterward. Check data rank and weak parameters before interpreting it.
- For independent, unestimated execution noise on an impulse, the
  sequential filter accepts a 3 by 3 `disturbance_covariance_km2_s2`.
  The velocity jump maps the correction cross terms before adding this
  covariance. Avoid counting the same uncertainty twice. A light-time
  path crossing such a stochastic jump requires a separate model.
- Reserve station or signal states in the initial augmented vector. Their
  `active_from_s` is inclusive and `retire_s` exclusive. A `signal_id`
  binds a slot to an explicit matching row label. Initial values and
  covariance describe the dormant slots. Dynamics and updates for that
  sensor state pause outside its window. Use distinct names for new arcs.
  All slots retain their original indices and covariance cross terms.
  Changing the state dimension requires a new initialization.
- Omit `lag_epochs` for fixed-interval RTS smoothing. Integers from 0 to
  256 limit the number of subsequent fit epochs used at each target.
  Zero returns the filtered estimates. Read `smoothed_through_s` before
  using a reconstruction. Modeled jumps and finite commands preserve
  the transition. Legacy parameter changes create reported segment
  breaks where the backward pass stops.

### Correcting a previous solution

For new data after the closed watermark use `run-continuous --append`.
To correct an earlier observation or edit, supply the **complete** revised
problem, including every retained observation and any changed joint
covariance. Missing rows are deletions. The manifest digest printed by
`issued-continuous` identifies the parent. For example, with the first
solution above, revise a quality decision and verify its replay.

```python
import json
from pathlib import Path
from sim.pro_tracking_od.continuous import revise_continuous_tracking_od
from sim.pro_tracking_od.revisions import issued_solution

parent = json.loads(Path("issued.json").read_text())
problem = parent["problem"]
problem["editing"] = {"rules": [
    {"id":"review", "match":{"measurement_id":"A-150"},
     "action":"predict_only", "reason":"check first return after tracking gap"}
]}
revise_continuous_tracking_od(problem, "arc-history",
    parent_sha256=parent["manifest_sha256"], reason="review first return")
print(issued_solution("arc-history")["manifest"]["revision_plan"])
```

The equivalent CLI accepts `revise-continuous corrected.json --output-dir
arc-history --parent-sha256 DIGEST --reason "review first return"`.
Use `python -m sim.pro_tracking_od replay-continuous arc-history
--output-dir arc-check` for a clean chronological replay.

Resolve the continuous review store's `sequential_od_run.report_json`
relative to the directory containing `run.sqlite`. It points to the
revision's verified result and moves with the saved revision.

Each child verifies its parent and reuses forward filter memory strictly
before the earliest affected epoch. The stored problem binds the edit
rules, source identities and original observations. Checkpoints include
the command queue, state and covariance, rejection history and innovation
scores. Revisions rebuild smoothing and forecasts. Read the older
revision by index to recover its forecast as issued. A stale parent,
changed state basis or model identity, or conflicting duplicate fails
validation. A reviewed command change can reuse the same slots. For
clock-shifted or light-time data such a change conservatively restarts
at the initial epoch.

### Diagnosing an unexplained change

Innovation flags in `maneuver_control.anomalies` are evidence of a
discrepancy. They never insert a maneuver. To screen a single possible
additional event, use a deterministic, data-only fit and a reduced ground
range station. For example, generate the unreported impulse control and
compare it with a quiet arc, a station range step and a clock step.

```python
import runpy
from sim.estimation.orbit_od_maneuvers import compare_tracking_events

example = runpy.run_path("examples/tracking_od/maneuver_tracking.py")
make_arc = example["maneuver_problem"]
arc = make_arc(fault="impulse")
print(compare_tracking_events(arc, times_s=[165, 180, 195], station_id="A"))
```

For a saved problem use `events-continuous problem.json --station-id A
--times-s 165 180 195`. Use 2 to 24 ordered candidate times inside the fit.
The screening score adds a complexity penalty to the whitened residual
sum of squares. Each fitted parameter, including the grid time, costs
the natural logarithm of the scalar data count. The comparison requires
identifiable fits, a passing 99.9% residual consistency check for the best
fit, and a score separation of at least six by default. Otherwise the
answer is unresolved. Vector covariance is conditional on the selected
grid time. These choices are synthetic screening controls. They cannot
establish a continuous event epoch or a physical cause.

A reviewed event may enter a child revision with `origin="inferred"`.
For synthetic tests, `score_tracking_event` reports false alarms, missed
events, timing and ECI vector errors, and time to three consecutive
accepted updates without warnings. Recovery measured on a revised
history is retrospective. It cannot establish when the original analyst
would have recognized the event.

## Radio range and integrated Doppler

The continuous Earth estimator accepts receive-tagged one-way, coherent
two-way and three-way radio observations. The last uses different transmitting
and receiving stations. Run a synthetic three-site pass in the public tree.

```bash
python -m examples.tracking_od.radio_pass outputs/radio
python -m sim.pro_tracking_od run-continuous outputs/radio/coherent.json --output-dir outputs/radio/filter
python -m sim.pro_tracking_od replay-continuous outputs/radio/filter --output-dir outputs/radio/replay
```

The first command writes two complete problems and batch reports. The
one-way case estimates a receiver clock correction with the six orbit
components. The coherent case includes a frequency step, a linear ramp,
a known velocity impulse, and withheld predictions. Its final printed
control substitutes the geometric rate at the end of a 20 s count.
Compare the Hz discrepancies to see why that substitution matters.
Use fresh destinations for the continuous run and replay.

### Input conventions

Use the `observation` function in
[radio_pass.py](../examples/tracking_od/radio_pass.py) as a row template.
Supply `kind="radio"`, `measurement_contract="oel.radio.v1"`,
`epoch_event="receive"`, a unique measurement ID, elapsed receiver
`time_s`, ordered participant IDs, receiving `station_id`, `observed`,
`sigma` and a single-element `units` list. The same row goes to
`TrackingMeasurementModel` for simulation, inspection, batch residuals,
filter updates and prediction. Declare the following in `link`.

- `receiver` and, for a coherent return, `uplink` have an ID,
  `position_km` at the problem epoch, constant `velocity_km_s` in that
  frame, `frame` and `clock_correction_s`. Use `ECEF` for terrestrial
  coordinates under simple GMST or `inertial` for motion in the declared
  solution axes. Sites on the same two-way link must match. ECEF legs
  below the local geocentric horizon at an evaluated endpoint are rejected.
  This does not check uninterrupted visibility across a count.
- A clock correction is added to the clock reading to recover coordinate
  time. A positive estimated `clock_offset` adds to this correction.
  One-way transmission uses `spacecraft_clock_correction_s` and a null
  uplink. Coherent links use a null spacecraft clock correction,
  `transponder_delay_s` between reception and retransmission, and a
  positive downlink-to-uplink frequency ratio `turnaround_ratio`.
  Set delay to zero and ratio to one for one-way data.
- Each of `downlink_delay` and `uplink_delay` specifies fixed extra
  `hardware_s` and `media_s` on its leg. Set absent uplink delay to null.
  Explicit zeros assert an ideal path. All modeled delays enter the
  transmit-time iteration. Supply calibrated effective delays appropriate
  to each observable. Do not include corrections already applied to data.

For `observable="range"`, use km or s. Multiply the difference of receive
and transmit clock readings by `path_scale` (1 for full path, 0.5 for
one-way equivalent on a return link). Multiply by light speed for km.
An estimated receiver `range_bias` adds km after scaling.

For `observable="doppler"`, use cycles or Hz. Declare a positive
`integration_interval_s` ending at the tag, a constant receiver
`reference_frequency_hz`, and `signal.sign` as
`received_minus_reference` or `reference_minus_received`. Supply
contiguous `signal.ramps` with transmitter-clock `start_s`, `stop_s`,
`start_hz` and `rate_hz_s`. Frequency may step at a boundary. Phase must
be continuous. The transmitter interval must be fully covered.

For received minus reference, the count is the turnaround ratio times
the integrated transmit frequency between the two solved transmit tags,
less the reference frequency times the receiver duration. The implementation
cancels the common carrier before summing the linear ramp integrals.
Divide the signed fractional cycles by receiver duration for Hz.
`range_rate_km_s` remains a separate reduced geometric observable.

Inspect each evidence record's `events` for the receive and transmit times,
leg positions, geometric lengths, delays, clock corrections and count
intervals. The `corrections` and `dependencies` fields retain the model
inputs. A known impulse uses an event such as
`{"time_s":136,"parameters":{},"delta_v_eci_km_s":[0,0.001,0]}`.
The state at the impulse is post-burn. ONP splits propagation at the
event and reverses the jump when tracing back to a transmit time. The
endpoint phase difference includes the intervening motion without
assuming constant velocity. This assumes uninterrupted coherent lock.
Split data at unknown jumps, phase resets and UTC leaps. Parameter changes
inside the path and withheld counts straddling the fit boundary fail closed.

### Native TDM import

Use `sim.pro_tracking_od.radio_inputs.radio_tdm_rows` for one explicitly
selected [CCSDS TDM 2.0](https://ccsds.org/Pubs/503x0b2c1.pdf) KVN segment.
Pass the source path, zero-based `segment_index`, problem `epoch_utc`,
spacecraft `target`, `link` and `sigma`. Add the returned rows to
`measurements` and the file receipt to `sources`. Keep the first
measurement at elapsed zero. The adapter retains both cumulative readings
for a count, native indices, metadata and file and row digests.

| Field | Accepted subset |
| --- | --- |
| Common | UTC, SEQUENTIAL, RECEIVE, DATA_QUALITY RAW, CORRECTIONS_APPLIED NO, optional TRACK_ID |
| PATH | 1,2 for downlink, 1,2,1 for two-way or 1,2,3 for three-way with corresponding PARTICIPANT_n names |
| RANGE | Homogeneous segment, RANGE_UNITS km or s, RANGE_MODE CONSTANT for one-way or COHERENT for returns. Supply path_scale and sigma in source units |
| DOPPLER_COUNT | Homogeneous cumulative integer readings, nondecreasing, explicit DOPPLER_COUNT_BIAS and nonzero DOPPLER_COUNT_SCALE, DOPPLER_COUNT_ROLLOVER NO. Supply signal, reference_frequency_hz and sigma in converted Hz |

Adjacent readings produce one interval each. Subtract the count bias
from the counter difference per second and divide by the count scale.
The very first counter sample may precede the state epoch. No rollover,
ambiguous range, implicit delay metadata, XML, `DOPPLER_INTEGRATED`
in velocity units or other keywords are silently converted. The broader
data IO parser can preserve records outside this profile.

Radio intervals use deterministic force parameters, affine transmitter
and receiver clock corrections and declared fixed path corrections.
OEL evaluates both count endpoints with the same clock model.
Atmospheric and relativistic delays, instrument calibration and arbitrary
inter-epoch measurement correlation require separate treatment. If adjacent
differenced counters share noise, establish a suitable noise model before
interpreting formal covariance. Use matched clock, frequency and signal
conventions when comparing with another estimator.

## Spaceborne GNSS receiver OD

This experimental Python workflow estimates a spacecraft orbit from GPS
L1/L2, GPS L1/L5 or Galileo E1/E5a code and optional carrier phase. It also accepts
both constellations on a GPS time axis. Run the fixed-transmitter control
from the source tree with the installed runtime.

```bash
python -m examples.tracking_od.spaceborne_gnss outputs/gnss.json
python -m pytest -q sim/tests/test_spaceborne_gnss.py
```

The example generates RINEX observations of a moving ONP receiver. Its
aligned rotating axes, fixed transmitters and known clock offsets isolate
sign, geometry and timing errors. Its accuracy does not describe flight data.

For a receiver study, supply the following inputs to the Python owners.

1. Read RINEX with `sim.data_io.rinex.read_rinex`. Call
   `sim.estimation.gnss_measurements.observations` with a `SignalPair`
   for each selected system, a source identifier, the source corrections
   and the receiver clock convention. Use native code in meters and phase
   in cycles. Enter per-frequency standard deviations and biases in meters.
   The model subtracts those biases before combination. Select signals
   compatible with the clock datum or supply known differential biases.
   The default zero biases assert that no further adjustment is needed.
   GPS L1/L5 supports I, Q or combined X tracking on L5. A clock referenced
   to GPS L1/L2 can require inter-signal corrections for L1/L5. Supply the
   applicable biases before claiming absolute code accuracy.
   Reversed or duplicated bands, ambiguous tags and missing pairs require
   review. The receiver tags must already use GPS time.
   For a lunar receiver, pass `cislunar=True` to `observations` or directly
   to `gnss_measurements.path`. This raises the geometric light-time bound
   from one second to two seconds and keeps the iterative transmit-time
   and Earth-rotation corrections. The receiver position must still be
   geocentric in receive-time terrestrial axes. Verify transmitter and
   clock coverage at emission, signal visibility and the receiver time
   convention separately. This option alone supplies neither a lunar
   force model nor a signal acquisition or occultation model.
2. Choose a product from `sim.estimation.gnss_products`.
   `Precise` takes GPS-tagged ITRF trajectories from `read_sp3`, the
   terrestrial realization, orbit cadence and a declaration of whether
   periodic relativity is in the clock. Supply matching
   `read_rinex_clocks(path, time_system="GPS")` data and clock cadence
   or use embedded clocks. Local nine-point interpolation requires
   continuous support. Clock interpolation requires two finite neighbors.
   Precise results are retrospective. `Broadcast` takes navigation records,
   a receipt and a GPS-second cutoff. It selects GPS LNAV or GPS-aligned
   Galileo F/NAV by transmission time plus declared message duration,
   default 30 s. The latest message must be healthy and within validity
   at transmission. No subsequent message can enter the forecast. Archive
   time does not prove as-flown availability. TGD/BGD is retained for review
   and is not reapplied to the matching ionosphere-free pair.
3. Set optional epoch `receiver_offset_m` and per-signal
   `transmitter_offset_m` vectors in terrestrial meters from the product
   reference points to the effective antennas at reception and transmission.
   Default zero means coincident reference points. Supply an ECI six-state
   `AugmentedONPDynamics` at the first tag, using the existing
   `dynamics_from_scenario` owner if appropriate. Provide a function mapping
   elapsed seconds to a compatible inertial-to-terrestrial rotation. The
   caller owns frame realization, Earth orientation and time alignment.
4. Call `sim.estimation.gnss_od.recover(rows, product, orbit, rotation_at,
   fit_count=n, systems=("G", "E"), mode="phase")`. Use `("G",)` or
   `("E",)` for one system. Choose `code`, `phase`, or `positions` for
   a baseline from the same epoch-wise weighted code solutions. Every
   fit epoch requires full-rank code geometry, at least four satellites
   for a single system or five spanning both systems for an additional
   Galileo-minus-GPS clock bias. A supplied `prior_eci` in km and km/s
   seeds the batch. It contributes no independent statistical information.
   Without it, code positions and ONP endpoint shooting seed the orbit.

The first six epochs by default feed only the batch. Subsequent fit epochs
feed the EKF and RTS smoother. Clock bias increases range and drift evolves
the bias. Uncorrected receiver tags use a first-order position shift over
at most 10 ms. Light time, transmitter clock, periodic relativity and
rotation during flight enter each prediction. The EKF uses a line-of-sight
linearization that neglects changes in transmitter state during a small
light-time perturbation. First-order ionosphere cancels in the combination.
This space-to-space profile assumes no neutral atmosphere, occultation,
phase windup or antenna variation correction is needed beyond supplied
calibrations. Screen affected observations first.

Use `ionosphere_free` for a full two-frequency covariance transform.
The RINEX adapter assumes independent frequency errors of equal variance
within each observable type. The phase model assigns one float ambiguity
per continuous pair. Each new arc resets its satellite slot and removes
cross-covariances. The first phase-minus-code value centers a diffuse
prior. Add the slot value to that origin to recover the ambiguity in meters.
Native count changes are diagnostics only. Missing phase, half cycles,
loss of lock, gaps, clock resets and geometry-free jumps break continuity.
Set `max_gap_s`, `clock_jump_m` and `slip_m` for the receiver and sampling.
Small or cancelling slips can escape detection. Integer fixing is outside
this profile. A reset within the acquisition batch requires a fresh prefix.

Inspect `batch`, `acquisition`, `measurements`, `events`, `excluded` and
`records` for rank, convergence, native signals, range terms, gating and
state covariance. Gating rejects the whole epoch, so phase can reduce
code availability. Check accepted counts before interpreting a forecast.
The suffix after `fit_count` is propagated only from the terminal filtered
state and covariance. Its code innovations and normalized innovation
squared are diagnostics. No holdout is used to estimate a new ambiguity.
Compare the same input epochs in all three modes and audit product gaps.

## Satellite laser ranging

### Acquire a visible synthetic arc from a template TLE

Run the following from the public source tree with the installed runtime.
Use fresh output directories.

```bash
python -m examples.tracking_od.visible_laser outputs/visible_laser
python -m sim.pro_tracking_od replay-continuous outputs/visible_laser --output-dir outputs/visible_laser_replay
```

This control starts about 11.87 km from the synthetic truth. The CRD file
contains two simultaneous, independent normal points at each of 14 bounce
epochs. Ten synthetic sites rotate through the arc. All modeled transmit
and receive elevations must clear 10°. The initial four epochs supply
eight ranges for a six-state batch fit. The EKF consumes only the next
four epochs. Both the state and its full covariance propagate to the
first EKF tag. The last six epochs are predictions only.

Inspect `revision-000000/result.json`. The `slr_acquisition` section contains
the batch fit and filter handoff. Filter counts and identifiability describe
the subsequent updates. `slr_visibility` covers the complete arc.
The standalone `batch-continuous` comparator still fits all fit epochs.

To opt in on an Earth continuous OD problem, set both fields.

```json
{
  "slr_min_elevation_deg": 10.0,
  "slr_acquisition": {"epochs": 4, "max_condition_number": 1000.0}
}
```

The prefix must contain more than six laser measurements over at least
three distinct epochs, leaving at least three later fit epochs. Acquisition
supports deterministic six-state ONP without declared events. The initial
covariance sets parameter scales for the batch solver. The estimate and
formal covariance use only the prefix measurements. Acquisition requires
convergence, full rank, a positive definite covariance, the stated scaled
Jacobian condition limit and a chi-square check on whitened residuals
using the configured gate probability. The elevation mask applies to both
legs, including points whose media corrections were already applied.
Without a mask the continuous workflow retains historical numerical
behavior and flags below-horizon results for review. Laser runs with fewer
than three accepted filter epochs also require review.

The fixture uses OGP initialization, a +0.1° mean-anomaly perturbation for
truth, ONP with J2, simple GMST, and 80 ps Gaussian timing errors (seed 160).
The 50 ps floor leaves the 80 ps uncertainty unchanged. Truth uses a 1 s
step and estimation uses 5 s. This matched-model exercise tests recovery
and data separation. It cannot establish real station or orbit accuracy.

### Legacy numerical control

The original `synthetic_crd_v2.np2` fixture places the template spacecraft
below the WETL horizon at every epoch. Retain it for numerical regression
and rejection tests only. Use the visible arc above for acquisition.

The experimental laser ranging workflow reads a single ILRS CRD v2 normal
point stream and a problem file with station coordinates, a template TLE,
and explicit fit, validation, and holdout windows. It fits OGP mean elements
on the fit window and runs a sequential estimator with the supplied covariance
and process noise. Validation and holdout residuals are scored separately.

From the public source release, use the installed OEL environment and the
supplied synthetic example. Use a new directory for each run.

```bash
python -m sim.pro_slr_od validate examples/tracking_od/synthetic_problem.json
python -m sim.pro_slr_od run examples/tracking_od/synthetic_problem.json --output-dir outputs/synthetic_slr_od
python -m sim.pro_slr_od replay outputs/synthetic_slr_od
```

Validation should report eight fit, three validation, and three holdout
observations. Inspect the solver disposition and the separate residual metrics
in `pro_slr_od_summary.json`. Replay verifies the artifact inventory and reruns
the same problem. The synthetic normal points exercise the measurement,
estimation, and replay workflow. Real tracking accuracy requires independent
observations and a reviewed measurement and force model.

The module name and evidence schema retain their original identifiers for
compatibility. The local workflow runs without offline license activation.

## Offline release validation

From the public source release, use a clean wheel install with pytest and
the matching native orbit wheel. The full managed profile already includes
pytest. The suite exercises the precision force demo, Python and Rust force
parity, the attributed Harris–Priester table, synthetic tracking and relative
OD, ECOM2 fit and forecast, and laser ranging with withheld observations.
The referenced tests declare the scenario inputs, frames, units, and pass
criteria. They generate outputs locally from the supplied synthetic inputs.

```bash
python -I tools/verify_offline_validation.py --junitxml offline-validation.xml
```

## Standalone Cartesian estimates

The Python profile below consumes independent six-component Cartesian
observations with known positive definite covariance. Specify a physical
origin and epoch through the dynamics adapter. The separate TDM and Earth
tracking commands above retain their existing input contracts.

| Dynamics adapter | Cartesian input axes and origin | Batch | Sequential | Output |
| --- | --- | --- | --- | --- |
| EarthONP | Earth EME2000, GCRF or TEME | Yes | EKF, UKF and RTS | Earth EME2000 |
| PlanetaryONP with Mars | Mars J2000 or prepared gravity frame | Yes | EKF, UKF and RTS | Mars J2000 |
| PlanetaryONP with Moon | Moon J2000 or prepared gravity frame | Yes | EKF, UKF and RTS | Moon J2000 |
| PlanetaryONP with Sun | Sun J2000 or prepared gravity frame | Yes | EKF, UKF and RTS | Sun J2000 |
| CircularEarthMoon | Ideal rotating or inertial, barycenter or either primary | Yes | EKF, UKF and RTS | Ideal rotating barycenter |
| These Cartesian adapters, raw radio, GNSS, optical or laser | Outside this profile | No | No | None |

Each solution carries position in km, velocity in km/s and full 6 by 6
covariance in the same order. Batch returns the estimate at the prior epoch
and solver diagnostics for the **increment** from the prior. Filter histories
include the initial prior, updates, smoothed estimates and native innovations.
A simple synthetic interface check follows.

```python
import numpy as np
from sim.estimation import CartesianEstimate, EarthONP, filter_cartesian, fit_cartesian

model = EarthONP("2015-01-01T00:00:00Z", 120)
x = np.array([7000., 50., 20., -.3, 7.5, 0.])
p = np.diag([.01] * 3 + [1e-8] * 3)
prior = CartesianEstimate(model.frame(0), x + np.sqrt(p.diagonal()), p)
data = [CartesianEstimate(model.frame(t), model.propagate(x, 0, t), p / 100)
        for t in (15, 30, 60)]
posterior, diagnostics = fit_cartesian(model, prior, data)
history = filter_cartesian(model, prior, data, estimator="ukf")
record = history.smoothed[0].to_dict()
```

Earth uses passive two-body RK4. A legacy ECI vector requires explicit
EME2000 and UTC confirmation with `from_legacy_eci`. For Mars, Moon and Sun pass
a validated planetary scenario and object ID to `PlanetaryONP(cfg, object_id)`.
It uses the native force plan, scheduled burn cuts and time conversion.
Attitude coupling is excluded. Use `CircularEarthMoon(duration_s, system=...)`
for a dimensional ideal model with its own reference phase and scale.
Never attach a physical UTC epoch to the ideal model. The sampled-state
radius checks do not search for intervening impacts.

Use `model.convert(estimate, model.frame(t, axes=...))` at the same epoch.
Orientation, clock, frame parameters and ephemerides are conditioned on fixed
inputs. Cartesian covariance uses the velocity transport terms. The native
transition and named sensitivities from `model.arc(prior, epochs_s)` share
the initial epoch. Earth GM, planetary mass, Cd and Cr, and circular system
parameters accept explicit symmetric perturbation sizes through `parameters`.
Filter process noise is zero by default. An explicit SequentialProcessNoise
adds discrete covariance in native coordinates at each update. Batch assumes
deterministic dynamics. ODLayout transports joint covariances with constant
shared parameters. It does not fit a constellation.

The separate `sim.estimation.od_geometry` functions predict ideal signal events
from caller-supplied geometric endpoints on one common clock. Use continuous
coverage over the entire light path. Range is total path length excluding
turnaround. Integrated Doppler is mean received minus reference frequency in
Hz, with continuous phase across piecewise constant segments. The occultation
test uses linear center motion per leg. No operational clock, media, relativistic,
antenna or instrument corrections are supplied. These predictions are outside
the Cartesian solvers. Run `sim/tests/test_cartesian_od.py` and
`sim/tests/test_od_geometry.py` for executable examples and rejection tests.

Use `model.metadata()` for the integrator and model inputs and
`model.transform_transition(step, start_frame, end_frame)` to re-express a
native transition at both epochs. Keep circular scale derivatives in native
coordinates. For signal events, `circular_endpoint` binds an estimate revision
to inertial axes in the same ideal system. `planetary_endpoint` requires a
fixed geometric SSB ephemeris for the physical center named `NAIF:499` or
`NAIF:10`. It inverts the planetary time mapping and adds the origin state.
Supply initial-state partials in native order. Rebuild endpoints after each
revision. The Cartesian filters accept chronological data only.

The default planetary signal clock uses the force plan's approximate time
mapping. For CSPICE convention parity use
`with spice_signal_clock(kernels) as (clock, receipts):` from
`sim.estimation.od_geometry` and pass `clock=clock` to `planetary_endpoint`.
List all local kernels explicitly, including an LSK. Build and evaluate the
endpoint inside that context and retain the kernel receipts. This changes
the event mapping only. Internal force sampling still uses the native clock.
Clock round-trip agreement alone cannot establish tracking accuracy.
