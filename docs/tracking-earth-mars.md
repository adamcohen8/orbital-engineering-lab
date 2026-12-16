# Earth-to-Mars OD continuity control

`sim.estimation.earth_mars_transfer` is a small public integration study for
the v1.6.0 continuity work.  It is a study driver, not another physics
engine: Earth propagation uses `EarthONP`, Sun and Mars propagation use the
native `PlanetaryONP`, and filtering uses `sim.estimation.cartesian_od`.

The fixture has six explicit phases: Earth parking orbit, trans-Mars
injection, heliocentric cruise, Mars approach, Mars orbit insertion and a
Mars science arc.  The Sun-to-Mars boundary is exported and verified through
`sim.interchange.planetary_handoff`; the estimate covariance is carried with
the same fixed-epoch translation.  The insertion burn uses the native Mars
propagator schedule and its STM to map the covariance through the finite
burn.  A deterministic synthetic state-observation stream keeps the example
reproducible without implying radio, optical or GNSS sensor qualification.

Run the short case from a source checkout or installed package:

```bash
python examples/tracking_od/earth_mars_transfer.py --output outputs/earth_mars_transfer.json
```

The `--long` case runs the same event graph over 30 days.  It is an
origin-switch consistency pilot, not a realistic Earth-to-Mars flight-time
transfer, Mars landing prediction or encounter-accuracy result.  The
physically connected transfer and insertion control is a separate opt-in
example:

```bash
python examples/tracking_od/earth_mars_physical_transfer.py \
  --output outputs/earth_mars_physical_transfer.json
```

That control uses the native Earth escape leg, targets a moving Mars state
with a native Sun-centred ONP shooting correction, and applies a finite native
Mars propulsion burn.  It reaches a bound Mars orbit in the checked-in
synthetic planetary ephemeris.  The physical control is a dynamics and event
continuity demonstration.  It does not qualify a flight transfer, tracking
sensor, ephemeris accuracy or operational insertion plan.  The public
ephemeris resource
`examples/tracking_od/earth_mars_synthetic_2026.json` is an explicitly
epoch-shifted synthetic control because the packaged UTC leap-second table
does not cover the real 2036 encounter fixture.  A full-duration mission
requires a future-UTC time product, a real or separately qualified
Earth/Mars ephemeris, trajectory design and independent tracking data.

The last science-orbit state row is withheld from filtering and scored only
against the issued forecast.  `--mode checkpointed` reconstructs the
state/covariance product at the cruise boundary.  `--mode revised` assimilates
a deliberately late cruise row and emits a comparison event while preserving
the as-issued history.  `run_earth_mars_transfer` reports negative controls
for a wrong center, a poorly timed switch, a missing covariance block, an
unavailable observation and an omitted maneuver; these controls are
diagnostics and do not close an external accuracy claim.

Evidence limits are deliberate: truth and OD share the selected numerical
force owners and synthetic center table, there is no independent orbit
solution, and the state observations bypass physical light-time and sensor
calibration models.  Treat the result as a reproducible continuity and
restart control until X2/X5 measurements, an independent ephemeris and a
qualified full-duration transfer are available.

The phase names describe the intended mission sequence. In both timing
controls the spacecraft remains far from Mars when the coordinates change.
Inspect `mars_center_distance_at_switch_km`. Re-expressing the state in
Mars-centered coordinates and applying a finite acceleration does not
establish arrival, capture or a science orbit. The 30-day pilot keeps the
600 s departure and 1,200 s Earth-to-Sun switch fixed and uses a broader
prior and a declared white-acceleration process covariance. Its sampled
ephemeris preserves the daily spacing of the first 32 rows in the public
planetary encounter table and shifts all timestamps by one constant offset.
Compare integration and restart consistency within each fixture only.
