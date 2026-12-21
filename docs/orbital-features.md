# ORBINT orbital feature time series

`sim.orbint.orbital_features.orbital_features(request)` turns an explicitly
sampled, Earth-centred EME2000 state history into a JSON-compatible feature
packet. It analyses the supplied rows. It does not propagate, smooth, or
silently fill missing samples.

## Request

The required fields follow.

```json
{
  "epoch_utc": "2024-01-01T00:00:00Z",
  "times_s": [0, 60, 120],
  "states": [[x, y, z, vx, vy, vz], ...],
  "frame": "EME2000"
}
```

Positions are in km and velocities in km/s. `times_s` are elapsed seconds
from `epoch_utc`, finite and strictly increasing. `covariances`, when present,
is an `N x 6 x 6` symmetric positive-semidefinite state covariance in those
units. `reference_states` is an optional second `N x 6` history.

Optional `frame_context` is passed to OEL's frame owner (for example
`{"model": "iau76_80_eop", "eop_path": "..."}`). The `options` object may
set `circular_eccentricity_threshold`,
`equatorial_inclination_threshold_deg`, `gap_factor`, and
`smoothing_window_s` (the latter is recorded as provenance. This API does not
apply smoothing). A repeat error is computed only when an explicit target is
provided:

```json
"options": {
  "repeat_target": {"orbits": 15, "longitude_shift_deg": 0}
}
```

The result compares an interpolated, unwrapped ground-longitude shift over
the requested orbital phase separation with that target. Insufficient arc
coverage is returned as `null`, never extrapolated.

## Result and conventions

The result contains the original `epoch_utc`, `times_s`, and `states`, plus
`features` arrays for:

- osculating semi-major axis, eccentricity, inclination, RAAN, argument of
  periapsis, true anomaly, and period.
- altitude above the documented spherical Earth radius.
- nonsingular `argument_of_latitude_deg`, `true_longitude_deg`, and
  `longitude_of_periapsis_deg` where classical elements are undefined.
- geocentric ground-track latitude/longitude/altitude and local solar time.
- ascending node-crossing longitude in the Earth-fixed frame.
- `ground_track_repeat_error_deg` when its explicit target is observable.

All quantities are row-aligned. `reference_signed_departures` contains actual
minus reference values for the same features. Angular differences use the
shortest signed degree (or hour-angle) wrap. `uncertainty` contains finite
difference state-Jacobian propagation for the core element features when
covariances are supplied. The uncertainty packet does not cover ground-track,
local-solar-time, node-longitude, repeat-error, or reference-departure
features.

The `validity` object records near-circular and near-equatorial masks, detected
time gaps, and repeat-error availability. Classical `raan_deg`,
`argument_of_periapsis_deg`, and `true_anomaly_deg` are `null` at configured
singularities instead of presenting arbitrary precision. This is intentional:
downstream hypothesis tests should use the corresponding nonsingular feature.

Metadata declares the osculating/two-body element convention, reference
surface, enhanced analytic Sun plus apparent sidereal solar-time convention,
frame context, smoothing provenance, thresholds, and repeat-error definition.
The packet also includes a SHA-256 digest over all result fields except the
digest itself for evidence-chain binding.

## Example

```python
from sim.orbint.orbital_features import orbital_features

packet = orbital_features({
    "epoch_utc": "2024-01-01T00:00:00Z",
    "times_s": [0.0, 60.0, 120.0],
    "states": [[7000.0, 0.0, 0.0, 0.0, 7.546, 1.0]] * 3,
    "frame": "EME2000",
})
```

The returned object can be serialized directly with `json.dumps` and passed
to the ORBINT hypothesis, visualization, and evidence workflows.

The crossing longitude is defined only on the right endpoint of a measured
south-to-north equator crossing. Read the corresponding interpolated time in
`ascending_crossing_times_s`. Interpolation uses sampled latitude and wrapped
longitude. Gaps and intervals of at least half a period suppress interpolation.
The altitude summary weights each supplied sample equally, so changing cadence
can change its percentiles.
