# Native measurement forecasts

`sim.estimation.measurement_signals` provides read-only, held-out-safe adapters
for four physical measurement paths.  The adapters are intended for ORBINT
investigations and ordinary engineering studies that need to ask “what would
this sensor have reported?” without fitting a state or inspecting the measured
answer.

The adapters call the existing physical owners.  They do not implement a
second light-time, clock, product, or geometry model:

| Profile | Public entry point | Supported observable | Physical owner |
| --- | --- | --- | --- |
| `camera` | `predict_camera_signal` | receive-time camera angles | `sim.estimation.deep_space_tracking.predict_camera_bearing` |
| `radio` | `predict_radio_signal` | receive-tagged range or integrated Doppler | `sim.estimation.radiometric.predict_radio` |
| `laser` | `predict_laser_signal` | passive-reflector two-way time of flight and range | `sim.slr_tracking.predict_slr_two_way_time_of_flight_s` |
| `gnss_code` | `predict_gnss_code` | ionosphere-free dual-frequency code | `sim.estimation.gnss_measurements.code_block` |

Every result has schema `oel.measurement_prediction.signals.v1`, a profile,
an identity digest, predicted values with units, and a correction/timing
ledger.  A request may contain an observed value to preserve an existing row
contract, but the observed value is removed before prediction and is omitted
from the result.  The digest also excludes native/observed measurement fields,
so changing a held-out value cannot change a forecast identity.

## Radio

Pass a normalized `oel.radio.v1` row and an inertial spacecraft-position
callable:

```python
from sim.estimation.measurement_signals import predict_radio_signal

packet = predict_radio_signal(
    row,
    spacecraft_position_km=lambda time_s: state_at(time_s)[:3],
    epoch_jd_utc=initial_jd_utc,
)
```

Both range (`units=["km"]` or `["s"]`) and integrated Doppler
(`units=["Hz"]` or `["cycles"]`) use the authoritative retarded-time solution,
declared delays, station clocks, ramps, turnaround ratio and event checks.
`clock_adjustments`, `clock_drifts`, `range_bias_km` and dynamics `events` are
optional explicit model inputs.  ECEF station rows require an absolute UTC
epoch.  The current radio owner supports the simple GMST station-frame path;
unsupported frame products must be rejected rather than silently reduced.

## Laser

Pass a request containing `epoch_jd_utc` (or the normalized row’s
`time_jd_utc`), `epoch_event` (CRD events 0, 1 or 2), and `station_ecef_km`
(or `station_metadata.ecef_km`), together with exactly one state provider:

```python
from sim.estimation.measurement_signals import predict_laser_signal

packet = predict_laser_signal(request, state_at_jd_utc=state_at_jd_utc)
```

The result contains the predicted two-way time of flight in seconds and the
equivalent two-way range in kilometres.  Relative-time providers use
`epoch_offset_s`; the adapter passes through the owner’s epoch event, clock
offset, aggregate one-way range correction, Earth-Shapiro parameter,
frame/EOP selection, iteration limit and tolerance.  `hpop_like` requires an
EOP path.  This profile is for passive-reflector two-way SLR/laser geometry;
normal-point fitting, reflector calibration and active transponder models are
outside this adapter.

## GNSS code

Pass one normalized epoch from `gnss_measurements.observations`, an existing
`Precise` or `Broadcast` product, receiver ECEF metres and receiver clock
metres:

```python
from sim.estimation.measurement_signals import predict_gnss_code

packet = predict_gnss_code(epoch, product, receiver_ecef_m, receiver_clock_m)
```

For prediction before observation, declare the GPS `tag`, boolean
`receiver_clock_applied`, and `signals` with one `sv` and a two-entry
`code_bias_m` per transmitter. Declare antenna offsets where appropriate.
Supply the schedule independently of observed signal availability. The adapter
discards the observation file identity, clock hints, lock flags and measured
values before computing the path. Changing the schedule changes the forecast.

Use a short product ID or digest as the ephemeris receipt. Structured
records and paths are rejected before propagation.

The product remains responsible for ephemeris/clock availability, issue times,
cutoffs, light time, Earth rotation and transmitter corrections.  The adapter
returns each predicted SV code, line of sight and correction ledger, plus
explicitly rejected unavailable SVs when `allow_missing=True`.  Native RINEX
code, phase and lock fields are never returned.  Phase, carrier ambiguity,
receiver acquisition and a navigation solution are separate workflows and are
not implied by this profile.

## Dispatch and limitations

`predict_signal(request, **providers)` dispatches `profile` (or `kind`) to one
of the four adapters.  Providers are caller-owned and must be backed by a
validated OEL trajectory or product; this module does not interpolate an
unknown state, estimate parameters, search hypotheses, score intent, or
declare observability.  A missing timing convention, unavailable product,
unsupported frame, invalid ramp, non-convergent light-time solve or ambiguous
request is a hard error.

The supplied tests compare each adapter with its physical owner, alter native
measurement values to verify forecast independence, exercise relative and
absolute laser timing, and cover unsupported/ambiguous requests.  They are
synthetic controls, not qualification of a real sensor, mission data set or
deep-space GNSS product.

## Camera bearings

Use `predict_signal(request, target=target, observer=observer)` with two
`DeepSpaceEndpoint` objects in a common inertial representation. Supply
`profile="camera"`, `receive_s`, `available_s` (pointing availability),
`issue_cutoff_s` and `rotation`. Its three orthonormal right-handed rows
map the inertial direction into the camera frame at reception. The
astrometric model returns azimuth and elevation in radians and the retarded
signal path. Pixel calibration, detection probability and field of view
remain outside this profile. The caller supplies compatible endpoint
histories available at issue. The packet digest covers the result. Retain
separate identities for callable state providers and their input data.

## Offline observation fusion

Run `python examples/tracking_od/observation_fusion.py` for a complete synthetic
cooperative test. The fixture uses an independent two-body integration with
a finer step, ideal position and optical samples, and a declared synthetic
Cartesian prior. It demonstrates units and custody. It cannot validate flight
accuracy. The public launcher accepts `oel fusion ACTION INPUT.json` and the
source route is `python -m sim.estimation.fusion_interface ACTION INPUT.json`.
Each action reads a local document up to 64 MiB. Use trusted, independently
verified input metadata. No online acquisition, scheduling or publication occurs.

| Action | Input and purpose |
| --- | --- |
| calibrate | standards plus before_s for a weighted two-axis pointing offset from earlier standards |
| normalize | raw, calibration, epoch_utc and cutoff_s for one reviewed optical reduction |
| freeze | records and cutoff_s for visible revisions and unresolved alternatives |
| audit | records carrying role, id, parents and ancestry_complete for dependency review |
| angles | rows for one body, returning all physical Gauss roots of the first, middle and last distinct epochs |
| issue | A problem as shown in the example. Save the result and keep its sha256 separately |
| score | issue, expected_sha256 and observations in the exact frozen schedule order |
| remove | A problem, preserving forecast opportunities while removing one station or sensor at a time |
| trials | problem and design for targeted or exhaustive ORBINT forecasts |
| select | issue, expected_sha256 and observations of selection passes only |
| confirm | issue, expected_sha256, selection, selection_sha256 and confirmation observations only |
| evaluate | cases with case_id, issue, issue_sha256, report, report_sha256 and known truth |
| samples | problem, sensor and zero-based component for a cutoff-safe scientific sample packet |

### Measurement preparation

`oel data --offline optical inspect` supports `--extended` with `--ledger`
for timing, plate quality, reduction and optional photometry. Preserve the
archive receipt, supply actual elapsed availability and original parent IDs,
and attach a reviewed per-exposure calibration. See
[the direction fixture](../sim/tests/test_observation_fusion.py) for fields.
The normalized direction is geometric ECI. The caller supplies the documented
frame and media angle correction, exposure timing, clock drift, angular rate,
site uncertainty modes, association review, correction version and a calibrated
pointing solution. The estimator does not infer a plate solution or atmospheric
correction. Supply either an already verified inertial observer or terrestrial
station_ecef_km, station_velocity_km_s, site_epoch_s, eop_time_s and a pinned
eop sample (dut1_s, xp_arcsec, yp_arcsec, dat_s). In the second case OEL
applies its IAU76/80 rotation at the corrected epoch. Keep raw frames, observer
positions, error budgets and registration evidence in the private study.
Missing uncertainty, unreviewed identities and singular polar coordinates
require review. Photometry never changes the geometric weight.

The `oel.observation_fusion.v1` problem orders one or two objects at a common
ECI epoch in km and km/s. Use seconds from epoch for time_s and available_s.
Each measurement has id, revision, object, sensor, units, station, night,
pass_id, values, covariance, shared, parents, ancestry_complete and association
(independent or catalog_assisted). Use globally scoped station-night and pass
identities. The parents list contains transitive original **measurement**
identities, separate from the source-file digest. Repeated parents would count
the same measurement twice. Shared maps a common unit-normal error ID to a
sensitivity vector in native units. Covariance is the remaining independent
block. Common modes contribute outer products across rows, including both bodies.

Schedule only the future sensor geometry, IDs, units, uncertainties, lineage
and required calibration. Omit values, availability, revision, association,
ancestry_complete and source records. Keep full passes, station nights and
shared errors disjoint across training and evaluation. Score with exactly
id, values and available_s per scheduled row. Do not include any later
information in the configuration or identity strings. Pins detect changes
after issue. They cannot establish the date or honesty of external metadata.

Supported profiles are Cartesian position (km), optical RA and Dec (degrees
with observer_eci_km), integrated radio Doppler (Hz), passive two-way laser
time of flight (s), and GNSS ionosphere-free code (m). Use the native signal
requests above with calibration bindings in
[the prediction owner](../sim/estimation/fusion_measurements.py). Radio and
laser require continuous ONP coverage, simple station rotation and no
maneuver across interpolation. A laser epoch_offset_s is relative to the
problem epoch_jd_utc. For GNSS use Python with
`sim.estimation.fusion_prediction.bind_gnss_product(product, available_s=...)`
and a single visible signal per row. The receipt must match calibration.orbits.
Supply receiver clock, corrections, frame and antenna conventions.
No untrusted product import or clock recovery occurs in this adapter.

### Estimation and confirmation

The catalog can contain a common-epoch state or a history of object, id,
available_s and two checksummed TLE lines per record. The latest eligible
TLE per body is evaluated with OGP. ONP starts at the same epoch and reports
transition differences. Optional catalog.batch carries position_sigma_km and
velocity_sigma_km_s for a separate fit of OGP mean elements to one TEME state
per catalog epoch. Neither propagated samples nor that alternative fit receive
independent weight. Supply prior covariance, parents, ancestry_complete,
epoch_utc and available_s. Unknown or shared ancestry restricts the prior to
initialization. With no independent seed, require a unique angles-only solution
for each participant. Catalog-assisted identification withholds the independent arm.

Fit the initial Cartesian state with configurable ONP forces and a joint
whitened residual. The 2048-component limit is per block. Inspect data-only
rank and condition number, residuals, the local state and covariance,
the chief-dependent relative projection, and the sequential check at the same
linearization. The sequential check is a local consistency test. It is not
a nonlinear flight filter. Forces, clocks and calibration are supplied or
varied as hypotheses. Only state components are adjusted. An eight-sigma
whitened conflict with the prior blocks that combined solution. These are
engineering guardrails, not a calibrated false-alarm probability.

See the trial design and negative controls in
[the fusion tests](../sim/tests/test_observation_fusion.py). Include a passive
control, explicit trial budget, margin_nats and confirmation_passes. Targeted
mode accepts individual candidates. Exhaustive mode forms the product of
bodies, times_s and vectors_km_s alongside the same controls. Compare
impulses, force alternatives, predeclared burns, initial-state errors,
association swaps, sensor offsets, first-order clock shifts and the existing
HCW feedback policy. For feedback, supply origin_s at or after issue, mean
motion and acceleration bound, and optionally navigation bias and update times.
The relative controller is conditional on its HCW assumptions. The observation
recommendation is a forecast separation heuristic for supplied opportunities.
A missing candidate, a close tie or poor predictive adequacy prevents decisive
selection. Confirmation checks the frozen family winners and reports switches.
Only labeled controls support detection and magnitude error summaries.
The report never claims intent or a general fusion improvement.
