# Deep-space tracking observations

`sim.estimation.deep_space_tracking` is the shared physical-observation
layer for Earth, Mars, heliocentric, cislunar, and transfer OD.  It is an
observation adapter, not a propagator: each endpoint supplies a six-state at
an explicit epoch in one common inertial frame and time scale.  The endpoint
`origin` records whether that state represents SSB, Sun, Earth, Mars, EMB, or
a spacecraft; it does not silently translate coordinates.

The minimum construction is:

```python
from sim.estimation.deep_space_tracking import (
    endpoint_from_callable,
    predict_deep_space_range,
    predict_optical_observation,
)

probe = endpoint_from_callable(
    "probe", probe_state_at, coverage_s=(-86400.0, 86400.0),
    origin="Sun", frame="SSB/J2000/TDB", time_scale="TDB",
)
earth = endpoint_from_callable(
    "Earth", earth_state_at, coverage_s=(-86400.0, 86400.0),
    origin="Earth", frame="SSB/J2000/TDB", time_scale="TDB",
)
range_row = predict_deep_space_range([probe, earth], receive_s=3600.0)
optical_row = predict_optical_observation(
    [probe, earth], receive_s=3600.0, representation="apparent"
)
```

The endpoint provider must cover every solved transmit, turnaround, receive,
and count-boundary event.  `validate_deep_space_endpoints` rejects mixed
frames or time scales.  A `SignalEndpoint` from `sim.estimation.od_geometry`
can be adapted with `DeepSpaceEndpoint.from_signal_endpoint`; physical
planetary adapters should first use `planetary_endpoint` and retain the
ephemeris/time-scale receipt with the study.

## Radio paths

`predict_deep_space_observation` accepts two or more endpoints in signal
order.  Two endpoints are one-way; three endpoints support an independent
uplink/relay/downlink path, and a sequence of relay turnaround delays can be
provided for longer paths.  Each leg is solved with retarded light time and
retains transmitter and receiver epochs, geometric distance, line of sight,
and implicit event-time derivatives.  The result has:

- `kind="range"`, in km, with `path.partials_km` for named endpoint state
  parameters;
- `kind="range_rate"`, in km/s, differentiated with respect to the final
  receive epoch through every relay event; and
- `kind="doppler"`, in Hz, using a carrier frequency and transponder ratio.

`integrate_deep_space_doppler` integrates a count interval across contiguous
piecewise-constant frequency segments.  Segment times are receive/count
epochs, so a count change is never treated as a phase reset.  Missing segment
coverage and missing state coverage are errors.

Segments may also be `(start_s, stop_s, start_hz, rate_hz_s)` linear ramps.
Their phase is integrated analytically and the endpoint frequency is required
to stay positive.  `predict_sequential_range` provides a receive-tagged range
value with an explicit one-way or two-way path scale, code delay, and range
bias.  It leaves the geometric path and its correction receipt attached to
the returned observation.

For a transmitter-clock ramp, pass `frequency_epoch="transmit"`.  OEL solves
the first-leg transmit epochs at both count boundaries and integrates the
physical ramp over that interval.  The carrier-sized integral, nominal count,
and endpoint range change use compensated arithmetic, so the small ramp excess
is retained when the TDB elapsed epoch is large.  The returned count remains
the receive-tagged average in Hz and the `cycles_difference` field is the
signed excess count.

An absolute-epoch ephemeris callback can use
`sample_ephemeris_state(state_at, origin_tdb_s, offset_s)` when a local
signal-event offset is smaller than one binary64 ulp of its absolute TDB
epoch.  The helper evaluates the callback at the representable summed epoch,
then restores the lost position increment from the returned velocity using the
exact two-sum residual.  It leaves velocity unchanged and assumes the state is
smooth over that residual.  It does not provide an acceleration model, change
the endpoint frame or time scale, or relax endpoint coverage checks.  Use it as
an explicit opt-in wrapper for providers with first-order local accuracy.

Time-varying media or hardware corrections can be attached with
`LegDelayCorrection(name, callback, source=...)`.  The callback receives the
transmitter/receiver names, solved transmit and receive epochs, and both
six-states, and returns a signed delay in seconds.  Positive values delay the
signal; negative values are valid phase advances or signed media corrections.
The correction is re-evaluated inside the retarded light-time solve on every
leg and its name/source are retained in `path.dynamic_delay`.  A non-finite
value or a correction that makes the solved light time non-positive fails
closed.  Endpoint-state partials remain geometric unless the correction owner
also supplies a derivative model; the sequential-range adapter applies its
declared path scale to km partials and converts them to RU partials when
requested.

For DSN sequential range, construct a `DsnRangeUnitCalibration` with the
configured round-trip seconds per RU and an explicit source note.  The RU
period is intentionally not inferred from a nominal carrier: band/code
configuration belongs to the tracking-data calibration.  Supplying
`range_modulus_ru` returns the wrapped observable (zero records the DSN
unambiguous convention); leaving
`ambiguity_count=None` marks it `ambiguous` in metadata.  Supplying an integer
branch returns `resolved` RU while preserving raw and wrapped values,
calibration source, band, frequency, and modulus in the observation receipt.
Without a DSN calibration, the legacy sequential-range result remains in km.

## Correction provenance

Every call can carry a `CorrectionLedger` (or a mapping accepted by
`CorrectionLedger.from_mapping`).  The mapping must state all five families:
`clock`, `transponder`, `propagation`, `relativistic`, and `plasma`.  Every
family is `applied`, `preapplied`, or `excluded`; an unlabelled scalar, missing
family, duplicate family, or non-zero pre-applied delay is rejected.  Applied
clock offsets move the physical receive event, transponder delays move relay
events, and applied propagation/relativistic/plasma delays enter each light-
time leg.  The default `None` is equivalent to an explicit all-excluded
ledger, so an ideal geometric study remains reproducible without implying a
precision media model.

`ShapiroBody` and `shapiro_delay_s` add a first-order point-mass relativistic
signal delay when the ledger's `relativistic` term is explicitly `applied`.
Body states are evaluated at the leg endpoints and the correction is included
in the retarded light-time solve.  This remains a point-mass signal model and
does not replace a mission's media, clock, or planetary relativistic model.

`with_phase_center` wraps an endpoint with a fixed inertial or body-frame
station/spacecraft phase-center offset.  A body-frame correction requires an
explicit attitude rotation, and a rotation-rate callback may supply the
corresponding velocity offset.  The original endpoint is unchanged and the
wrapper records its source in the endpoint receipt.

## Optical coordinate products

`predict_optical_observation` returns retarded RA/Dec and a unit direction.
`representation="astrometric"` is the geometric retarded direction;
`representation="apparent"` adds first-order observer aberration and is
tagged separately.  The two products must not be mixed in a residual vector.

`predict_surface_topocentric` converts the same direction with an explicit
east/north/up basis, while `predict_camera_bearing` uses an explicit camera
rotation and has a separate `kind`.  These products intentionally do not
pretend that a surface angle is an inertial astrometric direction or that a
camera bearing is a station topocentric angle.

## Occultation and validation limits

Pass `DeepSpaceOccultor(center_endpoint, radius_km)` to any radio or optical
prediction.  The line of sight is checked on each leg using the supplied
center states and endpoint event epochs; an occulted path raises a deliberate
error rather than returning an apparently valid measurement.  This is a
geometric spherical-body gate, not a terrain, atmosphere, diffraction,
antenna, or weather model.

The focused regression suite is:

```bash
PYTHONPATH="$PWD:$PWD/../../../CODEX.local/audit-v140-dec12/env311/lib/python3.11/site-packages" \
  OPENBLAS_NUM_THREADS=1 .venv/bin/pytest -q sim/tests/test_deep_space_tracking.py
```

The tests cover a three-endpoint moving path, implicit event/range-rate
derivatives, count-frequency changes and large-epoch ramp precision, signed
dynamic corrections and failure handling, DSN RU wrapping/branch resolution,
endpoint and occultor coverage, correction-ledger rejection, and distinct
astrometric, apparent, surface-topocentric, and camera-frame products.  They
are synthetic geometry checks and do not establish real spacecraft, station,
ephemeris, media, or instrument accuracy.

## Fit a synthetic pass and predict later counts

From a source checkout run

```sh
python -m examples.tracking_od.deep_space_doppler --output outputs/doppler/receipt.json
```

The example estimates one Cartesian component from 12 minutes of simulated
two-way range and coherent Doppler. It propagates the estimate for the next
12 minutes and reports the normalized residuals. The station positions are
fixed, the transmitter has one continuous ramp, and the measurement errors
are deterministic. The example projects the fitted parameter variance
through each observation partial before adding the declared measurement
variance. The reported coverage is marginal. Samples share the same estimated
state, so they cannot be counted as independent trials.

## Moving to flight observations

1. Read the [supported TNF formats](tracking-tnf.md) or TRK-2-18 records
   with `sim.estimation.mro_odf`. Check both ends of each count interval,
   station IDs, link direction, frequency reference and receiver quality.
   Keep invalid records in the audit trail. Do not split overlapping files
   into estimation and prediction sets by file name.
2. Declare station and spacecraft states in the same frame and clock.
   Apply [media corrections](tracking-deep-space-media.md) at the actual
   station event on each leg. Check group versus phase signs and any
   processing already applied to the data. Use a physical transmitter
   schedule for uplink ramp histories.
3. Check predicted counts with a supplied trajectory first. For a free
   solution use [planetary ONP](planetary-onp.md), with explicit
   [surface forces](planetary-force-models.md) and
   [small-force history](tracking-small-forces.md) where justified. Keep
   any reconstruction unavailable at forecast time out of the forecast.
4. Freeze a fit, prediction and uncertainty model before inspecting the
   later observations. Evaluate [process and maneuver uncertainty](deep-space-covariance.md)
   on separate arcs. Compare states as well as radio residuals with the
   [navigation comparison API](tracking-benchmark.md). Shared tracking or
   common ephemerides limit the independence of an external orbit solution.

These are separate Python interfaces. The example does not ingest a mission
archive or supply a station clock, a spacecraft attitude history, instrument
calibration or operational acceptance thresholds.

## Station clocks for coherent counts

For a physical uplink schedule, pass `frequency_epoch="transmit"` and
`station_clocks=StationClockPair(receive_offset_s, transmit_offset_s, source)`
to `integrate_deep_space_doppler`. Both callbacks return coordinate time
minus station time in seconds relative to a common origin. The receiver
callback takes a receiver clock tag. The transmitter callback takes a solved
coordinate epoch. This distinction avoids applying the receiver clock to
both ends of a three-way link.

Use receiver tags for the count boundaries and optional availability time.
Supply frequency segments in transmitter time. Declare the clock correction
as applied with zero static offset in the ledger. The solver maps the
receive epochs, solves all legs, and maps the solved transmitter epochs
before phase integration. It subtracts the reference count in receiver
seconds. The Doppler sign is received minus reference. The result retains
the original count tags, coordinate-time paths and a
`station_clock_receipt` with both pairs of offsets and their source. A
clock discontinuity inside a count requires an explicit split. Use local
epochs when the endpoint or clock model loses precision at a large epoch.
