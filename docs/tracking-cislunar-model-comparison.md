# Cislunar model comparison

`sim.estimation.cislunar_model_comparison` provides the X4 comparison
protocol for an ideal Earth–Moon CR3BP estimate and an ephemeris-backed OEL
numerical propagation (ONP) reference.

The physical path uses the existing `OrbitPropagator` with Earth point-mass,
Moon direct-minus-indirect and optional Sun direct-minus-indirect accelerations.
The ephemeris is supplied explicitly as Earth-centered inertial position and
velocity states.  `CislunarEphemeris.synthetic` is a public smoke-test fixture;
it is not a lunar ephemeris qualification or a claim about operational
accuracy.

At one declared epoch, `FrozenCircularAlignment.from_ephemeris` constructs a
right-handed basis from the Earth–Moon separation and relative angular
momentum.  It uses the declared CR3BP distance, mass ratio and mean motion,
maps the physical spacecraft state into the rotating barycentric frame, and
never re-aligns later epochs.  Scores are transformed back to the same
barycentric inertial frame before comparison.

`run_cislunar_model_matrix` evaluates four cases with the same epochs, prior,
availability mask and observation seed:

* physical truth / physical forecast (matched ephemeris control),
* physical truth / circular forecast (dynamics mismatch),
* circular truth / circular forecast (matched CR3BP control), and
* circular truth / physical forecast (reverse mismatch control).

The independent crosslink generator returns instantaneous range and range rate
with explicit sigmas.  A fit-through epoch separates residuals from the
holdout; future observations are not used to create the forecast.  Each report
contains state-error RMS, P95, maximum, first requirement crossing, last
passing sample, fit/holdout normalized residuals, and a machine-readable record
of the frozen alignment and observation controls.  A missed holdout remains in
the report.

## Fit and score a shared observation packet

Use the same noisy crosslinks, availability mask, absolute fixes, initial
estimate and covariance in both fits. Supply two consecutive Cartesian
six-vectors in the frozen rotating frame (km and km/s). The ONP adapter
propagates in Earth-centered inertial axes and maps back for measurement
prediction. The fit estimates twelve state components with clocks disabled.

```python
from sim.estimation.cislunar_model_comparison import (
    cislunar_ephemeris_fit_model, fit_shared_crosslink_forecast,
)

physical = cislunar_ephemeris_fit_model(
    ephemeris, alignment, adaptive_atol=1e-12, adaptive_rtol=1e-11
)
reports = [
    fit_shared_crosslink_forecast(
        model=model, observations=links, absolute_tracking=fixes,
        prior_state_native=prior, prior_covariance=covariance,
        fit_through_s=cutoff, require_absolute_observability=True,
    )
    for model in (circular, physical)
]
```

For synthetic controls, `generate_absolute_tracking_observations` accepts
two state histories in that frame. Supply the per-axis uncertainties and a
mask of available epochs. Including velocity adds independent information.
These fixes assume an external source of navigation data. Crosslinks alone
can leave absolute motion ambiguous even when the optimizer converges.

Only available rows at or before the cutoff enter the fit and the
`model_adequacy` screen. Its defaults require normalized residual RMS at
most 3 and maximum absolute residual at most 6 sigma. A circular-model
failure recommends testing ephemeris dynamics. Check the measurements and
weights too, since bad observations can produce the same symptom.

For an absolute claim require eligible fixes, data rank 12, a successful
solver and `qualification_status == "adequate"`. Missing withheld links or
withheld normalized RMS above `holdout_rms_limit` (default 3) prevents a
pass. The score uses measurement sigmas alone. Without an absolute request
or fixes, adequacy only describes crosslink fit and prediction. Inspect
`observability` separately. These synthetic controls assume instantaneous
links and do not qualify tracking hardware, light time or flight accuracy.

Reproduce the public fixture with:

```bash
python examples/tracking_od/cislunar_model_comparison.py
pytest -q sim/tests/test_cislunar_model_comparison.py
```

The example also fits the matched CR3BP control through the first half of the
arc and reports its holdout residual, data rank and ambiguity status.  The
successful fit does not establish absolute observability: the report may
remain prior-dominated for crosslink-only geometry.
