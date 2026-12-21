# Earth-observation structure diagnostics

`sim.orbint.ground_structure` is a typed, data-only adapter for the first
Earth-observation structure check in ORBINT. It consumes an EME2000 Cartesian
history in kilometres and kilometres per second and delegates feature
calculation to `sim.orbint.orbital_features`.

The catalogue route is `inspect_ground_structure_library`. It describes three
candidate families without treating any family as an observation.

- `repeat_ground_track` uses the existing circular repeat approximation and,
  when an orbital-phase pair is present, reports the supplied repeat closure
  error.
- `nodal_behavior` fits an unwrapped RAAN trend and compares it with the
  first-order J2 secular rate for the median osculating elements.
- `local_solar_time` reports a circular mean and dispersion using the declared
  orbital-features solar-time convention. A target local hour is optional.

The compute request has this shape.

```json
{
  "schema": "oel.orbint.ground_structure_request.v1",
  "history": {
    "schema": "oel.orbint.history.v1",
    "epoch_utc": "2024-01-01T00:00:00Z",
    "times_s": [0, 600, 1200],
    "states": [[7000, 0, 0, 0, 7.5, 1], [6999, 80, 10, -0.1, 7.5, 1], [6990, 160, 20, -0.2, 7.5, 1]],
    "frame": "EME2000"
  },
  "candidate": {
    "repeat_ground_track": {
      "max_days": 30,
      "orbits": 1,
      "longitude_shift_deg": 0,
      "tolerance_deg": 1
    },
    "nodal_behavior": {
      "model": "j2_secular",
      "target_rate_deg_day": -4.2,
      "tolerance_deg_day": 0.5
    },
    "local_solar_time": {"target_h": 10, "tolerance_h": 0.25}
  }
}
```

`fit_ground_structure` returns a sealed `oel.orbint.ground_structure_fit.v1`
document. It contains the structure definition, source and feature digests,
the complete feature packet, model-specific status, units, assumptions and
limitations. A missing phase pair leaves repeat-track support descriptive or
unavailable. Near-equatorial histories leave RAAN undefined through the
canonical feature mask.

`compare_ground_structure` accepts the sealed fit and a later history whose
first epoch is after the discovery cutoff. It returns a sealed
`oel.orbint.ground_structure_comparison.v1` continuation check. The check
reuses the frozen conventions and reports consistency by family. It is not a
forecast engine and it does not establish a controller, maintenance event or
operator intent.

The adapter inherits `orbital_features` limits. Ground-track conversion uses
the supplied frame context. If no EOP model is supplied, OEL reports its
simple-GMST warning and the result should be treated as a development
diagnostic. Core feature uncertainty is retained by the source feature
owner. Ground-track, node and solar-time uncertainty are not silently
invented.

The minimal runnable example is
`examples/tracking_od/ground_structure.py`.
