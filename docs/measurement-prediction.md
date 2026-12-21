# Native measurement prediction

`sim.estimation.measurement_prediction` provides the shared, as-issued
measurement prediction boundary for ORBINT investigations and engineering
clients. It is deliberately a prediction adapter, not a second orbit
determination implementation: all geometry, frames, time handling, correction
ledgers, covariance units, angular wrapping, and finite-difference derivatives
remain owned by `TrackingMeasurementModel`.

## Interface

```python
from sim.estimation.measurement_prediction import predict_measurements

packet = predict_measurements(
    model,
    trajectory,
    requests,
    issue_cutoff_s=0.0,
    include_jacobian=True,
)
```

`model` is an installed `TrackingMeasurementModel`. `trajectory` is either a
validated `sim.data_io.contracts.Trajectory` or a mapping exposing:

```text
object_id: nonempty spacecraft identifier
center: optional physical center, retained in the trajectory digest
frame: named inertial frame, for example EME2000 or GCRF
times_s: finite, strictly increasing retained sample times
states: one six-component Cartesian [x, y, z, vx, vy, vz] state per sample
metadata: optional JSON-safe provenance
```

The adapter does not silently interpolate. A request must match a retained
sample (within the documented serialization tolerance of `1e-9` seconds), or
the trajectory must provide an explicit caller-owned `state_at(time_s)`
provider. A state provider must return a finite six-component state. No generic
`ECI`, `ECEF`, or `J2000` alias is accepted as a trajectory frame, and a row's
declared inertial frame must match the trajectory frame.

Each request is a normalized owner row with a unique `measurement_id`, finite
`time_s`, and one supported native `kind`:

* `ground`: reduced geometric azimuth/elevation/range or range-rate rows. The
  row must retain its station, `time_jd_utc`, UTC time system, component order,
  covariance, and reduced-geometry declaration.
* `optical`: reduced geometric right ascension/declination with an explicit
  moving `observer_eci_km`, absolute UTC epoch, and angular covariance.
* `pv`: Cartesian position or position/velocity controls with a covariance.

Requests may also contain `available_s`, a boolean `mask`, and an optional
`partition` (`fit`, `holdout`, `excluded`, or `unassigned`). The
`MeasurementPredictionRequest` helper creates the scheduling portion of a row;
sensor-specific observer fields remain in the normalized mapping so the owner
contract stays explicit.

A missed pass is represented explicitly with `mask: false` and, optionally,
`mask_reason: "missed_pass"`; it is not converted into a synthetic geometry
sample. For controlled sensor studies, pass `simulate_sensor=True` and an
explicit integer `sensor_seed`. The packet then includes a reproducible
`simulated` native sample drawn from the owner's covariance, separately from
the noiseless `predicted` value. Row-specific child streams make a sample
stable when another row is reordered or masked. Sensor simulation is not an
observation and is never used in the prediction call.

## As-of and held-out behavior

With `issue_cutoff_s` set, a request is predicted only when `available_s` is
known and no later than the cutoff. Unknown availability is conservative and is
returned as `status: "unavailable"`. A false request mask is returned as
`status: "masked"`. These rows never resolve a trajectory state or invoke the
measurement owner.

For a row that is predicted, the adapter deep-copies the request and replaces
all observed fields with zero values of the same shape before calling the
owner. It preserves observer geometry, station metadata, UTC epoch, units,
covariance, corrections and timing declarations. Thus an observation that is
held out, changed after an issue cutoff, or accidentally supplied by a caller
cannot change the predicted value. The original measured values, source
records, innovations, source digests and record digests are not emitted in the
packet. The packet contains safe provenance (measurement ID, source format,
station/participants, frame/time system, model owner and trajectory/model
digests) but is not an observation archive.

## Result packet

The returned object has schema `oel.measurement_prediction.v1` and is
canonicalized in `(time_s, measurement_id)` order:

```text
schema, object_id, frame, issue_cutoff_s, interpolation: "none"
model: owner, dynamics identity, frame/correction settings, sha256
trajectory_sha256
rows: measurement_id, time_s, kind, mask, status, availability/partition
      valid, predicted, covariance, components, units, correction terms,
      safe provenance including request/model/trajectory digests (or a reason
      for masked/unavailable rows)
      optional jacobian, parameter_order, parameter_units
summary: requested/predicted/masked/unavailable counts
sha256: canonical digest of all preceding packet fields
```

Native prediction and covariance values are already in the owner's declared
units. Angular values retain the owner's wrapped-component convention. A
Jacobian is included only when `include_jacobian=True`; its columns and units
are explicitly returned in the declared dynamics order. A packet can be
reproduced by retaining the same trajectory samples, normalized request rows,
owner identity and cutoff. The packet digest is recomputed after every call and
can be independently checked with `canonical_digest`.

## Physical validation and limitations

The adapter fails closed on malformed frames, epochs, masks, dimensions,
covariances, owner rows, and states. `TrackingMeasurementModel` then performs
the physical checks, including UTC and absolute-JD consistency, station/observer
geometry, correction dispositions, positive-definite measurement covariance,
angular wrapping, and derivative finiteness. It does not fit an orbit, score a
hypothesis, propagate covariance, or infer intent.

The initial public core intentionally covers ground, optical and Cartesian
rows. Laser/SLR, raw radio and GNSS predictions have distinct native contracts
and use their dedicated adapters before being integrated into a broader
measurement-prediction workflow. Augmented sensor parameters likewise require a
trajectory that explicitly carries the declared state slots; a six-state
trajectory is rejected rather than silently dropping those parameters.

## Verification

`sim/tests/test_measurement_prediction.py` checks:

1. reduced public ground rows reproduce the authoritative prediction with
   `time_jd_utc`, units, covariance and optional derivatives;
2. moving-observer optical rows and Cartesian controls use the same owner;
3. masks and an as-of cutoff prevent unavailable rows from invoking physics;
4. a declared missed pass stays masked, while seeded sensor samples remain
   separate and reproducible;
5. changing measured values cannot change the predicted packet, and the
   returned SHA-256 is independently rehashed;
6. validated `Trajectory` objects, named frames, exact retained states and
   boolean masks are fail-closed.

Run the focused check from an activated OEL environment with:

```bash
python -m pytest -q sim/tests/test_measurement_prediction.py
```
