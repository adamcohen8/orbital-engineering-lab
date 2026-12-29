# Sun-centered orbit determination

The public Sun-centered OD adapter in `sim.estimation.heliocentric_od` wraps
the native `PlanetaryONP` force plan. It keeps the spacecraft state in
`NAIF:10/J2000` and requires every tracking endpoint to declare the same
`NAIF:10/J2000/TT` geometric frame, explicit `JDUTC:<scenario epoch>` anchor,
state units (`km,km/s`), coverage and correction disposition.
Endpoint states are supplied by the analyst; the adapter does not infer an
Earth station, camera attitude or ephemeris from a label.

The adapter supports:

- a scaled batch fit of reduced optical right ascension/declination, one-way
  range, instantaneous geometric Doppler and explicitly bounded integrated
  Doppler counts;
- optional iterative retarded spacecraft events for range and Doppler;
- deterministic sparse-angle range/range-rate branches, retaining each branch
  and scoring its later directions; and
- continuous closest-approach refinement with local covariance and nonlinear
  covariance samples propagated to each sample's own event time.

`evaluate_range_hypotheses` uses two instantaneous optical directions
(`light_time=False`) to initialize each branch at the first receive epoch.
Supply at least one more direction at a later epoch. These scoring directions
may use light time. Only observations
after both initialization epochs contribute to the chi-square, maximum
normalized error and acceptance decision. The result includes every branch.

The example is reproducible from a source checkout:

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD:$PWD/../../../CODEX.local/audit-v140-dec12/env311/lib/python3.11/site-packages"
python examples/tracking_od/heliocentric_sparse_encounter.py
python -m pytest -q sim/tests/test_heliocentric_od.py
```

The test controls include an independent analytic circular two-body check,
moving-endpoint light-time and Doppler checks, a mixed observation fit,
multiple sparse-angle branches, a continuous encounter search, per-sample
event times, and negative frame/correction/timing cases. The circular check
is a numerical consistency control, not a multi-body accuracy qualification.

## Measurement and timing contract

Optical rows contain geometric RA/Dec in radians. Range is one-way geometric
kilometres. Doppler is received-minus-reference Hz using
`-carrier_hz * range_rate / c`; the light-time iteration is recomputed for
each prediction. Integrated Doppler rows declare both count endpoints and use
the phase-continuous constant-carrier geometric difference in retarded ranges;
they are not an instantaneous range-rate substitute. Optical rows are
instantaneous unless `light_time=True` is explicitly selected. The endpoint clock is an ideal common TT-relative
elapsed-second clock anchored by the planetary scenario. No relativistic,
aberration, media, plasma, antenna, instrument, clock, or transponder
correction is applied. Applying a source correction twice is outside this
adapter's contract.

The returned covariance is conditional on the declared prior, force plan,
endpoint states and correction choices. A nonlinear sample with a closest
approach outside `encounter_radius_km` is retained with status
`no_encounter`; it is not dropped from the branch ledger. If a sample cannot
be propagated or the encounter window has no interior minimum, the status and
reason remain visible. The encounter search is bounded by the supplied
trajectory segment and does not claim a global event outside that coverage.

## Qualification boundary

The synthetic controls establish native propagator agreement and the
estimator's frame, timing and branch semantics. They do not close the v1.6
external heliocentric evidence gates: independent GMAT/Tudat trajectories,
SPICE geometric checks, real optical or radio records, station/attitude
calibration, long-arc precision time conversion, or nongravitational
asteroid/comet activity. A mission study must supply those inputs, freeze a
fit/holdout split, score optical-only, radio-only and combined solutions, and
report force, endpoint, timing and measurement uncertainty separately.
